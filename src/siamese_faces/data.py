"""Identity-disjoint splits, seeded pair generation and the pair dataset."""

import json
import random
from itertools import pairwise
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Label convention of the original notebook: the label is the target "distance class".
SAME = 0
DIFFERENT = 1

SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_identities(root, min_images=2):
    """Map each person folder holding at least min_images images to its sorted image paths.

    Paths are relative to root and use forward slashes, so a saved split can be reused on
    another machine. Loose files in root (LFW ships pairs.txt files) are ignored.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}. See 'Dataset' in README.md.")
    identities = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted(
            f"{folder.name}/{path.name}"
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(images) >= min_images:
            identities[folder.name] = images
    if not identities:
        raise ValueError(f"No person folder with at least {min_images} images found in {root}")
    return identities


def split_identities(names, val_fraction, test_fraction, seed):
    """Shuffle people with a seed and split them into disjoint train, validation and test sets."""
    names = sorted(names)
    random.Random(seed).shuffle(names)
    # Two people is the minimum from which a negative pair can be drawn.
    n_val = max(2, round(len(names) * val_fraction))
    n_test = max(2, round(len(names) * test_fraction))
    n_train = len(names) - n_val - n_test
    if n_train < 2:
        raise ValueError(
            f"{len(names)} identities are too few to split: each split needs at least 2 people"
        )
    return {
        "train": sorted(names[:n_train]),
        "val": sorted(names[n_train : n_train + n_val]),
        "test": sorted(names[n_train + n_val :]),
    }


def build_pairs(identities, people, seed):
    """Build balanced (image1, image2, label) pairs from the given people only.

    Positive pairs join consecutive images of one person, as in the original notebook.
    The same number of negative pairs is drawn with a seeded generator, always from two
    different people.
    """
    people = sorted(people)
    if len(people) < 2:
        raise ValueError("At least two people are needed to build negative pairs")
    pairs = []
    for person in people:
        images = identities[person]
        pairs += [(first, second, SAME) for first, second in pairwise(images)]

    rng = random.Random(seed)
    for _ in range(len(pairs)):
        person1, person2 = rng.sample(people, 2)
        pairs.append((rng.choice(identities[person1]), rng.choice(identities[person2]), DIFFERENT))
    return pairs


def build_splits(root, data_cfg, seed):
    """Split people first, then build pairs inside each split, so no person crosses splits."""
    identities = list_identities(root, data_cfg["min_images_per_person"])
    people = split_identities(identities, data_cfg["val_fraction"], data_cfg["test_fraction"], seed)
    pairs = {
        # A different seed per split keeps the three negative samples independent.
        name: build_pairs(identities, people[name], seed + offset)
        for offset, name in enumerate(SPLITS)
    }
    return {"seed": seed, "identities": people, "pairs": pairs}


def save_splits(path, splits):
    """Write the people and pairs of every split to a JSON file."""
    Path(path).write_text(json.dumps(splits), encoding="utf-8")


def load_splits(path):
    """Read a file written by save_splits."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}. It is written by training.")
    splits = json.loads(path.read_text(encoding="utf-8"))
    splits["pairs"] = {
        name: [(first, second, label) for first, second, label in pairs]
        for name, pairs in splits["pairs"].items()
    }
    return splits


def build_transform(image_size):
    """Resize to a square and scale pixels to [0, 1]; the original used no augmentation."""
    return transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])


def load_image(path):
    """Open an image as RGB, whatever mode it is stored in."""
    with Image.open(path) as image:
        return image.convert("RGB")


class FacePairDataset(Dataset):
    """Pairs of face images with label 0 for the same person and 1 for different people."""

    def __init__(self, root, pairs, transform):
        self.root = Path(root)
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        first, second, label = self.pairs[index]
        image1 = self.transform(load_image(self.root / first))
        image2 = self.transform(load_image(self.root / second))
        return image1, image2, torch.tensor(label, dtype=torch.float32)


def build_loader(root, pairs, data_cfg, shuffle=False):
    """Create a DataLoader over the given pairs."""
    dataset = FacePairDataset(root, pairs, build_transform(data_cfg["image_size"]))
    return DataLoader(
        dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=shuffle,
        num_workers=data_cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )
