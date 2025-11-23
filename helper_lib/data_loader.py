"""
Data loading utilities tailored for local training on Mac (MPS-friendly).

- get_cifar10_loaders: quick start on CIFAR-10 (resize to 64x64, [-1,1] norm)
- get_imagefolder_loaders: generic loader for your own dataset
    dataset/
      train/classA/xxx.jpg
      train/classB/yyy.jpg
      val/classA/zzz.jpg
      ...
"""

from typing import Tuple
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T
import torchvision.datasets as D

# Pixels -> [-1, 1]
NORM_MEAN = (0.5, 0.5, 0.5)
NORM_STD  = (0.5, 0.5, 0.5)

# -----------------------------
# Device helper (prefer MPS)
# -----------------------------
def get_device() -> str:
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Transforms
# -----------------------------
def _train_transforms(img_size: int = 64) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

def _eval_transforms(img_size: int = 64) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

# -----------------------------
# Loader kwargs (Mac local)
# -----------------------------
def _likely_interactive_env() -> bool:
    # Heuristic: Jupyter/IPython has no __file__
    try:
        import __main__ as main
        return not hasattr(main, "__file__")
    except Exception:
        return False

def _common_loader_kwargs_for_mac(num_workers: int = 4):
    """
    Performance-oriented defaults for local Mac training.
    - pin_memory: set False for MPS (no real gain, safer)
    - persistent_workers: keep workers alive across epochs for script/VSCode runs
                          (auto-disabled in interactive/Jupyter)
    """
    use_persistent = (num_workers > 0) and (not _likely_interactive_env())
    return dict(
        num_workers=num_workers,
        pin_memory=False,                 # MPS: off; CUDA gains not relevant on Mac
        persistent_workers=use_persistent # scripts/VSCode: True; Jupyter: False
    )

# -----------------------------
# Public APIs
# -----------------------------
def get_cifar10_loaders(
    root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,  # 2~4 is usually good on Mac
    img_size: int = 64,
) -> Tuple[DataLoader, DataLoader]:
    """
    CIFAR-10 loaders (train/val). Images are resized to 64x64 and normalized to [-1,1].
    """
    tfm_tr = _train_transforms(img_size)
    tfm_ev = _eval_transforms(img_size)

    trainset = D.CIFAR10(root=root, train=True,  download=True, transform=tfm_tr)
    testset  = D.CIFAR10(root=root, train=False, download=True, transform=tfm_ev)

    common = _common_loader_kwargs_for_mac(num_workers)
    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True,  drop_last=True,  **common
    )
    val_loader = DataLoader(
        testset,  batch_size=batch_size, shuffle=False, drop_last=False, **common
    )
    return train_loader, val_loader


def get_imagefolder_loaders(
    root: str,
    batch_size: int = 64,
    num_workers: int = 4,
    img_size: int = 64,
) -> Tuple[DataLoader, DataLoader]:
    """
    Generic ImageFolder loaders (expect subfolders 'train' and 'val').
    """
    tfm_tr = _train_transforms(img_size)
    tfm_ev = _eval_transforms(img_size)

    trainset = D.ImageFolder(f"{root}/train", transform=tfm_tr)
    valset   = D.ImageFolder(f"{root}/val",   transform=tfm_ev)

    common = _common_loader_kwargs_for_mac(num_workers)
    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True,  drop_last=True,  **common
    )
    val_loader   = DataLoader(
        valset,   batch_size=batch_size, shuffle=False, drop_last=False, **common
    )
    return train_loader, val_loader
