"""PneumoniaMNIST (128 px) with the official train / val / test split.

Images are returned as float tensors of shape (N, 1, 128, 128) with values in [0, 1].
Labels: 1 = pneumonia, 0 = normal.
"""

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

SPLITS = ("train", "val", "test")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_arrays(split: str, data_dir: str, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Raw arrays from MedMNIST: images uint8 (N, H, W), labels int64 (N,)."""
    from medmnist import PneumoniaMNIST

    os.makedirs(data_dir, exist_ok=True)
    ds = PneumoniaMNIST(split=split, size=size, download=True, root=data_dir)
    return ds.imgs, ds.labels.reshape(-1).astype(np.int64)


def load_split(split: str, data_dir: str, size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Tensors ready for the model: x float32 (N, 1, H, W) in [0, 1], y float32 (N,)."""
    imgs, labels = load_arrays(split, data_dir, size)
    x = torch.from_numpy(imgs).float().div_(255.0).unsqueeze(1)
    y = torch.from_numpy(labels).float()
    return x, y


def build_augment(aug: dict) -> v2.Compose:
    """Label-preserving augmentation. No horizontal flip: the heart is on the left of a chest X-ray."""
    return v2.Compose([
        v2.RandomAffine(
            degrees=aug["degrees"],
            translate=(aug["translate"], aug["translate"]),
            scale=(1 - aug["scale"], 1 + aug["scale"]),
        ),
        v2.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"]),
    ])


class XRayDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor, augment: dict | None = None):
        self.x, self.y = x, y
        self.tf = build_augment(augment) if augment else None

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.tf is not None:
            x = self.tf(x)
        return x, self.y[i]


def make_loaders(cfg: dict, batch_size: int) -> dict[str, DataLoader]:
    g = torch.Generator().manual_seed(cfg["seed"])
    loaders = {}
    for split in SPLITS:
        x, y = load_split(split, cfg["data_dir"], cfg["img_size"])
        ds = XRayDataset(x, y, augment=cfg["augment"] if split == "train" else None)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), generator=g)
    return loaders
