"""Siamese encoder and contrastive loss."""

import torch
import torch.nn.functional as F
from torch import nn


class SiameseNetwork(nn.Module):
    """One CNN encoder applied to both images of a pair.

    Three convolution blocks, then two linear layers producing an L2-normalised embedding.
    Both images go through the same weights, so the distance between their embeddings can
    be compared directly.
    """

    def __init__(self, image_size=105, hidden_dim=256, embedding_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # The notebook hardcoded 256 * 10 * 10, which is only right for 105 x 105 inputs.
        with torch.no_grad():
            features = self.encoder(torch.zeros(1, 3, image_size, image_size)).numel()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward_one(self, x):
        """Embed a batch of images as unit-length vectors."""
        return F.normalize(self.fc(self.encoder(x)), p=2, dim=1)

    def forward(self, image1, image2):
        """Embed both images of each pair with the shared encoder."""
        return self.forward_one(image1), self.forward_one(image2)


class ContrastiveLoss(nn.Module):
    """Contrastive loss with label 0 for the same person and 1 for different people.

    Same-person pairs are pulled together (distance squared). Different-person pairs are
    pushed apart only while they are closer than the margin.
    """

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, embedding1, embedding2, label):
        """Return the mean loss over the batch."""
        distance = F.pairwise_distance(embedding1, embedding2)
        same_term = (1 - label) * distance.pow(2)
        different_term = label * torch.clamp(self.margin - distance, min=0.0).pow(2)
        return (same_term + different_term).mean()
