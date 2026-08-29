from pathlib import Path

import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

DATA_ROOT = Path(__file__).resolve().parents[2] / "data_cache"

_TO_TENSOR = transforms.ToTensor()


def load_mnist_train_full():
    """Full 60,000-image MNIST training set, raw (un-split)."""
    return datasets.MNIST(root=str(DATA_ROOT), train=True, download=True, transform=_TO_TENSOR)


def load_mnist_test():
    """Locked 10,000-image MNIST test set. Only for final evaluation (purpose C)."""
    return datasets.MNIST(root=str(DATA_ROOT), train=False, download=True, transform=_TO_TENSOR)


def load_fashion_mnist_test():
    """Locked 10,000-image Fashion-MNIST test set. Only for final OOD evaluation (purpose C)."""
    return datasets.FashionMNIST(root=str(DATA_ROOT), train=False, download=True, transform=_TO_TENSOR)


def load_kmnist_test():
    """Locked 10,000-image KMNIST test set (Japanese cursive characters,
    same 28x28 grayscale format). Second semantic-OOD dataset, added per
    M6 spec's 'additional OOD dataset if reproducibly obtainable' clause.
    Only for final OOD evaluation (purpose C)."""
    return datasets.KMNIST(root=str(DATA_ROOT), train=False, download=True, transform=_TO_TENSOR)


def split_train_val(full_train_dataset, val_size: int, seed: int):
    """Deterministic seeded split of MNIST train into (train, val).
    Train -> purpose A (classifier training) only.
    Val   -> purpose B (classifier selection + uncertainty training) only."""
    n = len(full_train_dataset)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    val_idx = perm[:val_size]
    train_idx = perm[val_size:]
    return Subset(full_train_dataset, train_idx), Subset(full_train_dataset, val_idx)


def dataset_to_tensors(dataset):
    loader = torch.utils.data.DataLoader(dataset, batch_size=1024, shuffle=False)
    images, labels = [], []
    for x, y in loader:
        images.append(x)
        labels.append(y)
    return torch.cat(images), torch.cat(labels)
