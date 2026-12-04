"""Load Fashion-MNIST and build a fixed, seeded train/val split."""
import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms


def load_data(root="data"):
    transform = transforms.ToTensor()
    train = datasets.FashionMNIST(root=root, train=True, download=True, transform=transform)
    test = datasets.FashionMNIST(root=root, train=False, download=True, transform=transform)
    return train, test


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
