# helper_lib/model.py
# Models and a simple factory to retrieve them by name.

from __future__ import annotations
from typing import Literal
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================
# 基础：你原来的分类用 CNN
# ==========================
class AssignmentCNN(nn.Module):
    """
    CNN architecture required by the assignment:
    Input: RGB 64x64
    [Conv(3->16, k3,s1,p1) + ReLU + MaxPool(2,2)]
    [Conv(16->32, k3,s1,p1) + ReLU + MaxPool(2,2)]
    Flatten -> FC(8192->100) + ReLU -> FC(100->num_classes)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Block 1
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Block 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Flatten dim: 32 * 16 * 16 = 8192 (for 64x64 input)
        self.fc1 = nn.Linear(32 * 16 * 16, 100)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 3, 64, 64)
        x = self.pool1(F.relu(self.conv1(x)))  # (N, 16, 32, 32)
        x = self.pool2(F.relu(self.conv2(x)))  # (N, 32, 16, 16)
        x = torch.flatten(x, 1)                # (N, 8192)
        x = F.relu(self.fc1(x))                # (N, 100)
        x = self.fc2(x)                        # (N, num_classes)
        return x


# ==========================
# ==========================
# A4: Diffusion UNet (64x64)
# Predict epsilon (noise) for DDPM training
# Default base channels set to 32 (smaller model/checkpoint)
# ==========================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embed_dim: int, max_period: int = 10000):
        super().__init__()
        half = embed_dim // 2
        inv = torch.exp(
            -torch.log(torch.tensor(float(max_period))) *
            torch.arange(0, half).float() / half
        )
        self.register_buffer("_inv_freq", inv, persistent=False)
        self.embed_dim = embed_dim

    def forward(self, t: torch.Tensor):
        inv = self._inv_freq.to(t.device)
        x = torch.outer(t.float(), inv)
        emb = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        if emb.shape[-1] < self.embed_dim:
            emb = F.pad(emb, (0, self.embed_dim - emb.shape[-1]))
        return emb



class _ResBlock(nn.Module):
    def __init__(self, c_in, c_out, tdim):
        super().__init__()
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(tdim, c_out))
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.n1 = nn.GroupNorm(8, c_out)
        self.n2 = nn.GroupNorm(8, c_out)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        

    def forward(self, x, te):
        h = self.act(self.n1(self.c1(x)))
        h = h + self.time(te)[:, :, None, None]
        h = self.n2(self.c2(h))
        return self.act(h + self.skip(x))


class _Down(nn.Module):
    def __init__(self, c_in, c_out, tdim):
        super().__init__()
        self.b1 = _ResBlock(c_in, c_out, tdim)
        self.b2 = _ResBlock(c_out, c_out, tdim)
        self.pool = nn.Conv2d(c_out, c_out, 4, stride=2, padding=1)  # downsample x2

    def forward(self, x, t):
        x = self.b1(x, t)
        x = self.b2(x, t)
        skip = x
        x = self.pool(x)
        return x, skip


class _Up(nn.Module):
    """Up block that knows the skip's channel size."""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, tdim: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.b1 = _ResBlock(out_ch + skip_ch, out_ch, tdim)
        self.b2 = _ResBlock(out_ch, out_ch, tdim)

    def forward(self, x, skip, t):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.b1(x, t)
        x = self.b2(x, t)
        return x

class UNet64(nn.Module):
    """
    DDPM-style UNet for 3x64x64; predicts epsilon (noise).
    Down: 64->32->16->8; Up: 8->16->32->64
    Default base channels = 32 (smaller model).
    """
    def __init__(self, in_ch=3, base=32, time_dim=256):
        super().__init__()
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim), nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)

        # Down path
        self.d1 = _Down(base,     base * 2, time_dim)  # skip s1: base*2
        self.d2 = _Down(base * 2, base * 4, time_dim)  # skip s2: base*4
        self.d3 = _Down(base * 4, base * 8, time_dim)  # skip s3: base*8

        # Middle
        self.m1 = _ResBlock(base * 8, base * 8, time_dim)
        self.m2 = _ResBlock(base * 8, base * 8, time_dim)

        # Up path (explicit skip sizes)
        self.u3 = _Up(in_ch=base * 8, skip_ch=base * 8, out_ch=base * 4, tdim=time_dim)  # 8->16
        self.u2 = _Up(in_ch=base * 4, skip_ch=base * 4, out_ch=base * 2, tdim=time_dim)  # 16->32
        self.u1 = _Up(in_ch=base * 2, skip_ch=base * 2, out_ch=base,      tdim=time_dim)  # 32->64

        self.out_n = nn.GroupNorm(8, base)
        self.out_c = nn.Conv2d(base, in_ch, 3, padding=1)

    def forward(self, x, t):
        te = self.time(t)
        x0 = self.in_conv(x)
        d1, s1 = self.d1(x0, te)     # s1: base*2
        d2, s2 = self.d2(d1, te)     # s2: base*4
        d3, s3 = self.d3(d2, te)     # s3: base*8
        m = self.m2(self.m1(d3, te), te)
        u3 = self.u3(m,  s3, te)     # out: base*4
        u2 = self.u2(u3, s2, te)     # out: base*2
        u1 = self.u1(u2, s1, te)     # out: base
        return self.out_c(F.silu(self.out_n(u1)))  # predict ε



# ==========================
# A4: Energy-Based Model
# 标量能量 E(x)（用于 Langevin 输入梯度采样）
# ==========================
class EnergyCNN(nn.Module):
    """Scalar energy E(x) for 3x64x64 inputs."""
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1), nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),          # 64 -> 32
            nn.Conv2d(base, base * 2, 3, padding=1), nn.SiLU(),
            nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),          # 32 -> 16
            nn.Conv2d(base * 2, base * 4, 3, padding=1), nn.SiLU(),
            nn.Conv2d(base * 4, base * 4, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),          # 16 -> 8
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(base * 4, 1)

    def forward(self, x):
        h = self.backbone(x).view(x.size(0), -1)
        return self.head(h).squeeze(1)  # (B,)


# ==========================
# 统一工厂：新增对 DiffusionUNet 的 base_ch 透传
# ==========================
from typing import Literal

def get_model(
    name: Literal[
        "CNN",
        "AssignmentCNN",
        "VAE",
        "EnhancedCNN",
        "DiffusionUNet",
        "EnergyCNN",
    ] = "CNN",
    num_classes: int = 10,
    **kwargs,  # <— allow extra args like base_ch/base
) -> nn.Module:
    """
    Simple factory to construct models by name.

    Parameters
    ----------
    name : str
        "CNN" / "AssignmentCNN" -> AssignmentCNN (classification)
        "DiffusionUNet"         -> UNet64 for DDPM epsilon-prediction
        "EnergyCNN"             -> Energy-based model (scalar energy)
        "VAE" / "EnhancedCNN"   -> placeholders (raise for now)
    num_classes : int
        Number of output classes (default 10)

    Returns
    -------
    torch.nn.Module
    """
    key = name.lower()

    if key in ("cnn", "assignmentcnn"):
        return AssignmentCNN(num_classes=num_classes)

    # A4: Diffusion UNet — allow width override via base_ch/base (default 32)
    if key in ("diffusionunet", "diffusion", "unet64"):
        base_ch = int(kwargs.pop("base_ch", 32))   # prefer base_ch
        base = int(kwargs.pop("base", base_ch))    # or base
        return UNet64(in_ch=3, base=base, **kwargs)

    if key in ("energycnn", "ebm"):
        return EnergyCNN()

    if key == "vae":
        raise NotImplementedError("VAE will be added in Module 5.")
    if key == "enhancedcnn":
        raise NotImplementedError("EnhancedCNN not implemented yet.")

    raise ValueError(f"Unknown model name: {name}")
