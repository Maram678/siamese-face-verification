"""Tests run on small synthetic images of made-up people, so no dataset download is needed."""

import csv
import json
from pathlib import Path

import nbformat
import numpy as np
import pytest
import torch
from PIL import Image

from siamese_faces.data import (
    DIFFERENT,
    SAME,
    FacePairDataset,
    build_pairs,
    build_splits,
    build_transform,
    list_identities,
    load_splits,
    split_identities,
)
from siamese_faces.evaluate import (
    best_threshold,
    equal_error_rate,
    evaluate,
    verification_metrics,
)
from siamese_faces.model import ContrastiveLoss, SiameseNetwork
from siamese_faces.predict import Verifier, main
from siamese_faces.train import train

# Images per fake person. "Solo" has one image and must be left out, as in the notebook.
PEOPLE = {f"Person_{index:02d}": 2 + index % 3 for index in range(10)}
DATA_CFG = {
    "image_size": 105,
    "batch_size": 4,
    "num_workers": 0,
    "min_images_per_person": 2,
    "val_fraction": 0.2,
    "test_fraction": 0.2,
}


def person_of(path):
    return path.split("/")[0]


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """A folder laid out like lfw_funneled: one sub-folder per person plus a loose text file."""
    root = tmp_path_factory.mktemp("lfw_funneled")
    rng = np.random.default_rng(0)
    for name, count in {**PEOPLE, "Solo": 1}.items():
        (root / name).mkdir()
        for index in range(1, count + 1):
            pixels = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / name / f"{name}_{index:04d}.jpg")
    # One greyscale file checks that images are converted to RGB when loaded.
    Image.new("L", (40, 40), 128).save(root / "Person_00" / "Person_00_0001.jpg")
    (root / "pairs.txt").write_text("not an identity", encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def trained(data_root, tmp_path_factory):
    """Run one tiny training epoch and return (history, checkpoint path)."""
    output_dir = tmp_path_factory.mktemp("outputs")
    config = {
        "seed": 42,
        "data": {"root": str(data_root), **DATA_CFG},
        "model": {"hidden_dim": 256, "embedding_dim": 128},
        "training": {
            "epochs": 1,
            "learning_rate": 0.001,
            "margin": 1.0,
            "log_every": 2,
            "output_dir": str(output_dir),
        },
        "verification": {"threshold": 0.5},
    }
    return train(config), output_dir / "best.pt"


def test_only_people_with_enough_images_are_listed(data_root):
    identities = list_identities(data_root, min_images=2)
    assert set(identities) == set(PEOPLE)
    assert all(len(images) == PEOPLE[name] for name, images in identities.items())


def test_missing_data_folder_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset folder not found"):
        list_identities(tmp_path / "nowhere")


def test_identity_splits_are_disjoint_and_complete():
    names = [f"p{index}" for index in range(50)]
    splits = split_identities(names, 0.1, 0.1, seed=42)
    assert [len(splits[name]) for name in ("train", "val", "test")] == [40, 5, 5]
    assert sorted(splits["train"] + splits["val"] + splits["test"]) == sorted(names)
    assert splits == split_identities(names, 0.1, 0.1, seed=42)
    assert splits != split_identities(names, 0.1, 0.1, seed=7)


def test_too_few_identities_are_rejected():
    with pytest.raises(ValueError, match="too few"):
        split_identities(["a", "b", "c", "d", "e"], 0.1, 0.1, seed=42)


def test_no_person_or_image_crosses_splits(data_root):
    splits = build_splits(data_root, DATA_CFG, seed=42)
    people, images = {}, {}
    for name, pairs in splits["pairs"].items():
        images[name] = {path for first, second, _ in pairs for path in (first, second)}
        people[name] = {person_of(path) for path in images[name]}
        assert people[name] <= set(splits["identities"][name])
    for one, other in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not people[one] & people[other]
        assert not images[one] & images[other]


def test_pair_labels_are_correct_and_balanced(data_root):
    identities = list_identities(data_root)
    pairs = build_pairs(identities, list(identities), seed=42)
    positives = [pair for pair in pairs if pair[2] == SAME]
    negatives = [pair for pair in pairs if pair[2] == DIFFERENT]
    # Consecutive images give n - 1 positive pairs per person.
    assert len(positives) == sum(count - 1 for count in PEOPLE.values())
    assert len(negatives) == len(positives)
    assert all(person_of(first) == person_of(second) for first, second, _ in positives)
    assert all(first != second for first, second, _ in positives)
    assert all(person_of(first) != person_of(second) for first, second, _ in negatives)


def test_same_seed_gives_same_pairs(data_root):
    identities = list_identities(data_root)
    people = list(identities)
    assert build_pairs(identities, people, seed=42) == build_pairs(identities, people[::-1], 42)
    assert build_pairs(identities, people, seed=42) != build_pairs(identities, people, seed=43)
    assert build_splits(data_root, DATA_CFG, 42) == build_splits(data_root, DATA_CFG, 42)


def test_dataset_returns_rgb_tensors_and_float_labels(data_root):
    pairs = [("Person_00/Person_00_0001.jpg", "Person_01/Person_01_0001.jpg", DIFFERENT)]
    image1, image2, label = FacePairDataset(data_root, pairs, build_transform(105))[0]
    assert image1.shape == image2.shape == (3, 105, 105)
    assert label.dtype == torch.float32 and label.item() == 1.0


def test_embeddings_have_expected_shape_and_unit_norm():
    model = SiameseNetwork()
    assert model.fc[1].in_features == 256 * 10 * 10
    embedding1, embedding2 = model(torch.rand(3, 3, 105, 105), torch.rand(3, 3, 105, 105))
    assert embedding1.shape == embedding2.shape == (3, 128)
    assert torch.allclose(embedding1.norm(dim=1), torch.ones(3), atol=1e-5)


def test_both_images_use_the_same_weights():
    model = SiameseNetwork().eval()
    images = torch.rand(2, 3, 105, 105)
    embedding1, embedding2 = model(images, images)
    assert torch.equal(embedding1, embedding2)


def test_contrastive_loss_same_person_pairs():
    criterion = ContrastiveLoss(margin=1.0)
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[0.0, 1.0]])
    same = torch.tensor([0.0])
    assert criterion(a, a, same).item() == pytest.approx(0.0, abs=1e-6)
    # Distance sqrt(2) between orthogonal unit vectors, squared.
    assert criterion(a, b, same).item() == pytest.approx(2.0, abs=1e-4)


def test_contrastive_loss_margin_for_different_people():
    criterion = ContrastiveLoss(margin=1.0)
    a = torch.tensor([[1.0, 0.0]])
    different = torch.tensor([1.0])
    # Identical embeddings of different people pay the full margin squared.
    assert criterion(a, a, different).item() == pytest.approx(1.0, abs=1e-4)
    # Distance 0.6 is inside the margin: (1 - 0.6) ** 2.
    assert criterion(a, torch.tensor([[0.4, 0.0]]), different).item() == pytest.approx(
        0.16, abs=1e-4
    )
    # Beyond the margin there is nothing left to push.
    assert criterion(a, torch.tensor([[-1.0, 0.0]]), different).item() == 0.0


def test_contrastive_loss_is_averaged_over_the_batch():
    criterion = ContrastiveLoss(margin=1.0)
    a = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    labels = torch.tensor([0.0, 1.0])
    assert criterion(a, a, labels).item() == pytest.approx(0.5, abs=1e-4)


def test_threshold_separates_a_clean_example():
    labels = [SAME, SAME, SAME, DIFFERENT, DIFFERENT, DIFFERENT]
    distances = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    threshold, accuracy = best_threshold(labels, distances)
    assert threshold == pytest.approx(0.5)
    assert accuracy == 1.0
    assert equal_error_rate(labels, distances) == 0.0


def test_threshold_and_equal_error_rate_with_overlap():
    labels = [SAME] * 4 + [DIFFERENT] * 4
    # One same-person pair (0.6) lies beyond one different-person pair (0.4).
    distances = [0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9]
    threshold, accuracy = best_threshold(labels, distances)
    assert accuracy == pytest.approx(7 / 8)
    # Two cuts reach 7/8; the smaller one is kept.
    assert threshold == pytest.approx(0.35)
    assert equal_error_rate(labels, distances) == pytest.approx(0.25)

    metrics = verification_metrics(labels, distances, threshold=0.65)
    assert metrics["accuracy"] == pytest.approx(7 / 8)
    assert metrics["false_accept_rate"] == pytest.approx(0.25)
    assert metrics["false_reject_rate"] == 0.0
    assert metrics["roc_auc"] == pytest.approx(15 / 16)


def test_training_step_writes_checkpoint_history_and_splits(trained):
    history, checkpoint = trained
    assert checkpoint.is_file()
    assert len(history) == 1
    assert all(np.isfinite(history[0][key]) for key in ("train_loss", "val_loss"))
    assert json.loads((checkpoint.parent / "history.json").read_text()) == history
    splits = load_splits(checkpoint.parent / "splits.json")
    assert set(splits["pairs"]) == {"train", "val", "test"}


def test_evaluation_scores_exactly_the_held_out_pairs(trained):
    checkpoint = trained[1]
    report = evaluate(checkpoint)
    splits = load_splits(checkpoint.parent / "splits.json")
    assert report["test"]["pairs"] == len(splits["pairs"]["test"])
    assert report["test"]["threshold"] == report["val"]["threshold"]
    for key in ("accuracy", "roc_auc", "equal_error_rate"):
        assert 0.0 <= report["test"][key] <= 1.0
    assert json.loads((checkpoint.parent / "test_metrics.json").read_text()) == report

    with open(checkpoint.parent / "pair_distances.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(splits["pairs"]["val"]) + len(splits["pairs"]["test"])
    test_rows = [row for row in rows if row["split"] == "test"]
    assert [(row["image1"], row["image2"], int(row["label"])) for row in test_rows] == splits[
        "pairs"
    ]["test"]
    assert all(0.0 <= float(row["distance"]) <= 2.0 for row in rows)


def test_missing_checkpoint_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        evaluate(tmp_path / "missing.pt")


def test_verifier_compares_two_images(trained, data_root):
    image = data_root / "Person_01" / "Person_01_0001.jpg"
    other = data_root / "Person_02" / "Person_02_0001.jpg"
    verifier = Verifier(trained[1])
    identical = verifier.verify(image, image)
    assert identical["distance"] == pytest.approx(0.0, abs=1e-4)
    assert identical["same_person"] is True
    assert identical["threshold"] == 0.5
    result = verifier.verify(image, other)
    assert 0.0 <= result["distance"] <= 2.0
    assert result["same_person"] == (result["distance"] < 0.5)


def test_verify_command_line(trained, data_root, capsys):
    image = str(data_root / "Person_01" / "Person_01_0001.jpg")
    result = main([image, image, "--checkpoint", str(trained[1]), "--threshold", "0.3"])
    assert result["threshold"] == 0.3
    assert "Same person" in capsys.readouterr().out
    # A threshold of zero can never be met, so even identical images are rejected.
    assert (
        main([image, image, "--checkpoint", str(trained[1]), "--threshold", "0"])["same_person"]
        is False
    )


def test_notebook_is_valid_and_clean():
    path = Path(__file__).parents[1] / "notebooks" / "siamese_face_verification.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(not cell.outputs and cell.execution_count is None for cell in code_cells)
    assert "/kaggle" not in path.read_text(encoding="utf-8")
