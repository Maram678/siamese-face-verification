"""Evaluate verification on held-out people:
python -m siamese_faces.evaluate --checkpoint outputs/best.pt
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from siamese_faces.data import DIFFERENT, SAME, build_loader, load_splits
from siamese_faces.utils import get_device, load_checkpoint


def compute_distances(model, loader, device):
    """Return (labels, distances) for every pair in a loader."""
    model.eval()
    labels, distances = [], []
    with torch.no_grad():
        for image1, image2, batch_labels in loader:
            embedding1, embedding2 = model(image1.to(device), image2.to(device))
            distances.extend(F.pairwise_distance(embedding1, embedding2).cpu().tolist())
            labels.extend(batch_labels.int().tolist())
    return np.asarray(labels), np.asarray(distances, dtype=float)


def best_threshold(labels, distances):
    """Return (threshold, accuracy) for the cut that classifies the most pairs correctly.

    A pair is called "same" when its distance is below the threshold. Candidates are the
    midpoints between neighbouring distances; on a tie the smallest threshold wins.
    """
    labels, distances = np.asarray(labels), np.asarray(distances, dtype=float)
    values = np.unique(distances)
    candidates = np.concatenate(
        ([values[0]], (values[:-1] + values[1:]) / 2, [np.nextafter(values[-1], np.inf)])
    )
    same = np.sort(distances[labels == SAME])
    different = np.sort(distances[labels == DIFFERENT])
    accepted_same = np.searchsorted(same, candidates, side="left")
    rejected_different = len(different) - np.searchsorted(different, candidates, side="left")
    accuracies = (accepted_same + rejected_different) / len(distances)
    best = int(np.argmax(accuracies))
    return float(candidates[best]), float(accuracies[best])


def equal_error_rate(labels, distances):
    """Return the error rate at which false accepts and false rejects are equally frequent."""
    false_reject, true_reject, _ = roc_curve(
        labels, distances, pos_label=DIFFERENT, drop_intermediate=False
    )
    false_accept = 1 - true_reject
    # The gap rises from -1 to 1 along the curve; the EER is where it crosses zero.
    gap = false_reject - false_accept
    after = int(np.argmax(gap >= 0))
    before = after - 1
    weight = -gap[before] / (gap[after] - gap[before])
    return float(false_reject[before] + weight * (false_reject[after] - false_reject[before]))


def verification_metrics(labels, distances, threshold):
    """Score distances against same/different labels at a fixed threshold."""
    labels, distances = np.asarray(labels), np.asarray(distances, dtype=float)
    predicted_same = distances < threshold
    is_same = labels == SAME
    return {
        "pairs": len(labels),
        "threshold": float(threshold),
        "accuracy": float((predicted_same == is_same).mean()),
        "false_accept_rate": float(predicted_same[~is_same].mean()),
        "false_reject_rate": float((~predicted_same[is_same]).mean()),
        "roc_auc": float(roc_auc_score(labels == DIFFERENT, distances)),
        "equal_error_rate": equal_error_rate(labels, distances),
    }


def evaluate(checkpoint_path, data_root=None, splits_path=None, output_dir=None):
    """Choose a threshold on the validation pairs and score the test pairs with it.

    Writes test_metrics.json and pair_distances.csv to output_dir (the checkpoint folder
    by default) and returns the metrics.
    """
    checkpoint_path = Path(checkpoint_path)
    device = get_device()
    model, config = load_checkpoint(checkpoint_path, device)
    root = Path(data_root or config["data"]["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}. Pass --data-root.")
    splits = load_splits(splits_path or checkpoint_path.parent / "splits.json")

    scored = {}
    for name in ("val", "test"):
        loader = build_loader(root, splits["pairs"][name], config["data"])
        scored[name] = compute_distances(model, loader, device)

    threshold, _ = best_threshold(*scored["val"])
    default_threshold = config["verification"]["threshold"]
    report = {
        "threshold_source": "best accuracy on validation pairs",
        "val": verification_metrics(*scored["val"], threshold),
        "test": verification_metrics(*scored["test"], threshold),
        "test_accuracy_at_default_threshold": {
            "threshold": default_threshold,
            "accuracy": verification_metrics(*scored["test"], default_threshold)["accuracy"],
        },
    }

    output_dir = Path(output_dir or checkpoint_path.parent)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(output_dir / "pair_distances.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "image1", "image2", "label", "distance"])
        for name, (labels, distances) in scored.items():
            for (first, second, _), label, distance in zip(
                splits["pairs"][name], labels, distances
            ):
                writer.writerow([name, first, second, int(label), f"{distance:.6f}"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--data-root", help="Override the dataset folder stored in the checkpoint")
    parser.add_argument(
        "--splits", help="Split file; defaults to splits.json beside the checkpoint"
    )
    parser.add_argument("--output-dir", help="Defaults to the checkpoint folder")
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.data_root, args.splits, args.output_dir)
    test = result["test"]
    print(f"Threshold (chosen on validation pairs): {test['threshold']:.4f}")
    print(f"Test pairs: {test['pairs']}")
    print(f"Test accuracy: {test['accuracy']:.4f}")
    print(f"Test ROC AUC: {test['roc_auc']:.4f}")
    print(f"Test equal error rate: {test['equal_error_rate']:.4f}")
