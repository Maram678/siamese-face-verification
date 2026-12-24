"""Configuration, seeding and checkpoint helpers."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml

from siamese_faces.model import SiameseNetwork


def load_config(path):
    """Read a YAML configuration file."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """Use a GPU when one is available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(config):
    """Create the model described by a configuration."""
    return SiameseNetwork(image_size=config["data"]["image_size"], **config["model"])


def save_checkpoint(path, model, config):
    """Save weights with the configuration needed to rebuild the model."""
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_checkpoint(path, device):
    """Rebuild a model from a checkpoint. Returns (model, config)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train a model first.")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["config"]
