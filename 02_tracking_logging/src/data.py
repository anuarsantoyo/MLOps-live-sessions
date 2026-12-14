"""Load Fashion-MNIST, build a fixed seeded split, and hash the raw data.

Same functions as Class 1, so the data and split hashes match the Class 1 receipt.
"""
import hashlib

import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms


def load_data(root="data"):
    transform = transforms.ToTensor()
    train = datasets.FashionMNIST(root=root, train=True, download=True, transform=transform)
    test = datasets.FashionMNIST(root=root, train=False, download=True, transform=transform)
    return train, test


def data_sha256(dataset) -> str:
    """SHA256 of the exact pixel bytes + labels: identity by content, not name."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(dataset.data.numpy()).tobytes())
    h.update(np.ascontiguousarray(dataset.targets.numpy()).tobytes())
    return h.hexdigest()


def build_split(seed, val_size=10000):
    """A fixed split: the same seed always gives the same train/val indices."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(60000)
    return {
        "val_size": val_size,
        "train": order[val_size:].tolist(),
        "val": order[:val_size].tolist(),
    }


def split_subsets(dataset, split):
    return Subset(dataset, split["train"]), Subset(dataset, split["val"])
