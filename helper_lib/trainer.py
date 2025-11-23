from __future__ import annotations
from typing import Optional, Dict, Any
import time
import torch
import torch.nn as nn
from torch.optim import Optimizer

from .evaluator import evaluate
from .utils import save_checkpoint


def train_model(
    model: nn.Module,
    train_loader,
    val_loader=None,
    criterion: Optional[nn.Module] = None,
    optimizer: Optional[Optimizer] = None,
    device: str | torch.device = "cpu",
    epochs: int = 5,
    log_interval: int = 50,
    save_path: Optional[str] = "models/cnn.pt",
) -> Dict[str, Any]:
    """
    Generic classification training loop.

    Returns a dict with best metrics:
      {
        "best_acc": float,
        "best_epoch": int,
        "last_train_loss": float,
        "last_val_acc": float,
      }
    """
    device = torch.device(device)
    model.to(device)
    model.train()

    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_acc = -1.0
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        seen = 0

        for i, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            running_loss += loss.item() * bs
            seen += bs

            if i % log_interval == 0:
                print(f"[Epoch {epoch:03d} | {i:04d}/{len(train_loader)}] "
                      f"loss={running_loss/seen:.4f}")

        train_loss = running_loss / max(seen, 1)
        msg = f"Epoch {epoch:03d} finished: train_loss={train_loss:.4f}"

        val_acc = None
        if val_loader is not None:
            eval_res = evaluate(model, val_loader, criterion, device=device)
            val_acc = eval_res["accuracy"]
            msg += f"  val_acc={val_acc:.4f}"

            # Save best
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                if save_path:
                    save_checkpoint(model, save_path)
        else:
            if save_path:
                save_checkpoint(model, save_path)

        dt = time.time() - t0
        print(msg + f"  ({dt:.1f}s)")

    return {
        "best_acc": float(best_acc),
        "best_epoch": int(best_epoch),
        "last_train_loss": float(train_loss),
        "last_val_acc": float(val_acc) if val_loader is not None else None,
        "saved_to": save_path,
    }

# ==============================
# A4 additions: Diffusion & EBM
# ==============================
from typing import Optional
import torch
import torch.nn.functional as F
from torch import nn

class DDPMHelper:
    """
    Minimal DDPM scheduler helper.
    - timesteps: number of diffusion steps T
    - beta schedule: linear from beta_start to beta_end
    """
    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32, device=self.device)
        alphas = 1.0 - betas
        self.alphas_cum = torch.cumprod(alphas, dim=0)   # \bar{alpha}_t
        self.betas = betas

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward diffusion: x_t = sqrt(\bar{alpha}_t) x_0 + sqrt(1-\bar{alpha}_t) eps
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ac = torch.sqrt(self.alphas_cum[t])[:, None, None, None]
        sqrt_om = torch.sqrt(1 - self.alphas_cum[t])[:, None, None, None]
        return sqrt_ac * x0 + sqrt_om * noise


def train_diffusion(
    model: nn.Module,
    train_loader,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str | torch.device = "cpu",
    epochs: int = 10,
    timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    log_interval: int = 100,
) -> dict:
    """
    Train a DDPM-style noise-prediction UNet.
    The model should accept (x_t, t) and predict epsilon (noise).
    """
    device = torch.device(device)
    model = model.to(device).train()
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

    ddpm = DDPMHelper(timesteps=timesteps, beta_start=beta_start, beta_end=beta_end, device=device)

    step = 0
    for ep in range(1, epochs + 1):
        running_loss, seen = 0.0, 0
        for i, (x, _) in enumerate(train_loader, start=1):
            x = x.to(device)
            b = x.size(0)
            t = torch.randint(0, timesteps, (b,), device=device).long()
            noise = torch.randn_like(x)
            x_t = ddpm.q_sample(x, t, noise)
            eps_pred = model(x_t, t)             # predict noise
            loss = F.mse_loss(eps_pred, noise)   # ε-pred MSE

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item() * b
            seen += b
            if step % log_interval == 0:
                print(f"[Diffusion] epoch={ep:03d} step={step:06d} loss={running_loss/max(seen,1):.4f}")
            step += 1

        print(f"[Diffusion] epoch {ep:03d} done: train_loss={running_loss/max(seen,1):.4f}")

    return {"epochs": epochs, "timesteps": timesteps}


def _langevin(
    x: torch.Tensor,
    ebm: nn.Module,
    *,
    k: int = 60,
    step_size: float = 0.01,
    noise_scale: float = 0.005,
) -> torch.Tensor:
    """
    Langevin dynamics on the INPUT (not parameters):
    x_{k+1} = x_k - 0.5 * step_size * ∂E/∂x + noise_scale * N(0,I)
    """
    x.requires_grad_(True)
    for _ in range(k):
        energy = ebm(x).sum()
        grad = torch.autograd.grad(energy, x, create_graph=False)[0]
        x = x - 0.5 * step_size * grad + noise_scale * torch.randn_like(x)
        x = x.detach().clamp(-1, 1).requires_grad_(True)
    return x.detach()


def train_ebm(
    model: nn.Module,
    train_loader,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str | torch.device = "cpu",
    epochs: int = 10,
    k: int = 60,
    step_size: float = 0.01,
    noise_scale: float = 0.005,
    buffer_size: int = 5000,
    log_interval: int = 100,
) -> dict:
    """
    Train an Energy-Based Model with contrastive divergence.
    - Positive samples: x_pos ~ data
    - Negative samples: x_neg refined by Langevin dynamics from replay buffer
    Loss: mean(E(x_pos)) - mean(E(x_neg))
    """
    device = torch.device(device)
    ebm = model.to(device).train()
    if optimizer is None:
        optimizer = torch.optim.Adam(ebm.parameters(), lr=1e-4, weight_decay=1e-4)

    # Persistent replay buffer for negatives (init ~ N(0,1) clipped to [-1,1])
    buffer = torch.clamp(torch.randn(buffer_size, 3, 64, 64, device=device), -1, 1)

    step = 0
    for ep in range(1, epochs + 1):
        running_loss, seen = 0.0, 0
        for i, (x_pos, _) in enumerate(train_loader, start=1):
            x_pos = x_pos.to(device)
            b = x_pos.size(0)

            # Sample negatives from buffer; mix a small portion of data-init for stability
            idx = torch.randint(0, buffer_size, (b,), device=device)
            x_neg = buffer[idx].clone()
            m = max(1, int(0.1 * b))
            x_neg[:m] = (x_pos[:m] + 0.1 * torch.randn_like(x_pos[:m])).clamp(-1, 1)

            # Langevin refine negatives
            x_neg = _langevin(x_neg, ebm, k=k, step_size=step_size, noise_scale=noise_scale)

            # Contrastive divergence loss
            e_pos = ebm(x_pos)
            e_neg = ebm(x_neg)
            loss = e_pos.mean() - e_neg.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            # Update buffer with new negatives
            buffer[idx] = x_neg.detach().clamp(-1, 1)

            running_loss += loss.item() * b
            seen += b
            if step % log_interval == 0:
                print(f"[EBM] epoch={ep:03d} step={step:06d} loss={running_loss/max(seen,1):.4f} "
                      f"Epos={e_pos.mean().item():.3f} Eneg={e_neg.mean().item():.3f}")
            step += 1

        print(f"[EBM] epoch {ep:03d} done: train_loss={running_loss/max(seen,1):.4f}")

    return {"epochs": epochs, "k": k, "step_size": step_size, "noise_scale": noise_scale}
