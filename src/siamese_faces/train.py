"""Train the model: python -m siamese_faces.train --config configs/default.yaml"""

import argparse
import json
from pathlib import Path

import torch

from siamese_faces.data import build_loader, build_splits, save_splits
from siamese_faces.model import ContrastiveLoss
from siamese_faces.utils import build_model, get_device, load_config, save_checkpoint, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None, log_every=0):
    """Run one pass over a loader and return the mean batch loss.

    Trains when an optimizer is given. With log_every > 0 the running mean loss is printed
    every log_every batches.
    """
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for step, (image1, image2, labels) in enumerate(loader, start=1):
            image1, image2, labels = image1.to(device), image2.to(device), labels.to(device)
            loss = criterion(*model(image1, image2), labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            if log_every and step % log_every == 0:
                print(f"  batch {step}/{len(loader)} | mean loss {total_loss / step:.4f}")
    return total_loss / len(loader)


def train(config):
    """Train and keep the checkpoint with the lowest validation loss."""
    set_seed(config["seed"])
    device = get_device()
    data_cfg, settings = config["data"], config["training"]

    splits = build_splits(data_cfg["root"], data_cfg, config["seed"])
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    # Saved so that evaluation scores exactly the pairs held out here.
    save_splits(output_dir / "splits.json", splits)
    for name, pairs in splits["pairs"].items():
        print(f"{name}: {len(splits['identities'][name])} people, {len(pairs)} pairs")

    train_loader = build_loader(data_cfg["root"], splits["pairs"]["train"], data_cfg, shuffle=True)
    val_loader = build_loader(data_cfg["root"], splits["pairs"]["val"], data_cfg)
    model = build_model(config).to(device)
    criterion = ContrastiveLoss(margin=settings["margin"])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])

    history, best_loss = [], float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        train_loss = run_epoch(
            model, train_loader, criterion, device, optimizer, settings["log_every"]
        )
        val_loss = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(
            f"Epoch {epoch}/{settings['epochs']} | train loss {train_loss:.4f}"
            f" | val loss {val_loss:.4f}"
        )
        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(output_dir / "best.pt", model, config)

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", help="Override data.root from the configuration")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    train(cfg)
