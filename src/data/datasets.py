import os
from pathlib import Path

import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

# Prefer M7_DATA_ROOT (kept OUTSIDE the OneDrive-synced tree -- syncing a
# multi-GB torchvision cache stalls file reads). Falls back to the repo's
# data_cache (which may itself be a symlink to the real location).
DATA_ROOT = Path(os.environ.get("M7_DATA_ROOT",
                                Path(__file__).resolve().parents[2] / "data_cache"))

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


def load_emnist_letters_test():
    """Locked EMNIST-Letters test split (handwritten A-Z, 28x28 grayscale).
    Third semantic-OOD dataset for M7 (M7_DESIGN.md Sec 4.1). EMNIST images
    are stored transposed relative to MNIST; torchvision applies the same
    ToTensor, and M7 treats it purely as an OOD distribution so the
    orientation convention does not matter. Only for final OOD evaluation.
    Returns None if the download is not reproducibly available (M7 does
    not block on it)."""
    try:
        return datasets.EMNIST(root=str(DATA_ROOT), split="letters", train=False,
                               download=True, transform=_TO_TENSOR)
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[datasets] EMNIST-Letters unavailable ({exc}); dropping it (recorded in report).")
        return None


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
