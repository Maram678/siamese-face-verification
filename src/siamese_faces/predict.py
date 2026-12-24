"""Decide whether two face images show the same person:
python -m siamese_faces.predict first.jpg second.jpg --checkpoint outputs/best.pt
"""

import argparse

import torch
import torch.nn.functional as F

from siamese_faces.data import build_transform, load_image
from siamese_faces.utils import get_device, load_checkpoint


class Verifier:
    """Load a checkpoint once and compare pairs of images with it."""

    def __init__(self, checkpoint_path, threshold=None):
        self.device = get_device()
        self.model, config = load_checkpoint(checkpoint_path, self.device)
        self.transform = build_transform(config["data"]["image_size"])
        # Falls back to the fixed value stored with the model; evaluate.py reports a tuned one.
        self.threshold = config["verification"]["threshold"] if threshold is None else threshold

    def verify(self, image1_path, image2_path):
        """Return the embedding distance and whether it is below the threshold."""
        images = [
            self.transform(load_image(path)).unsqueeze(0).to(self.device)
            for path in (image1_path, image2_path)
        ]
        with torch.no_grad():
            distance = F.pairwise_distance(*self.model(*images)).item()
        return {
            "distance": distance,
            "threshold": self.threshold,
            "same_person": distance < self.threshold,
        }


def main(argv=None):
    """Command-line entry point; returns the result so it can be reused and tested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image1")
    parser.add_argument("image2")
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument(
        "--threshold",
        type=float,
        help="Distance below which the pair is called the same person "
        "(default: verification.threshold stored in the checkpoint)",
    )
    args = parser.parse_args(argv)
    result = Verifier(args.checkpoint, args.threshold).verify(args.image1, args.image2)
    print(f"Distance: {result['distance']:.4f} (threshold {result['threshold']})")
    print("Same person" if result["same_person"] else "Different people")
    return result


if __name__ == "__main__":
    main()
