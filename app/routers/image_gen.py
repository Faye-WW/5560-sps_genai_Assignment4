# app/routers/image_gen.py
import os, math, torch
from fastapi import APIRouter
from torchvision.utils import save_image, make_grid

from helper_lib.model import get_model
from helper_lib.data_loader import get_device
from helper_lib.trainer import DDPMHelper, _langevin

router = APIRouter()



DEVICE = get_device()
os.makedirs("artifacts/samples", exist_ok=True)

# 预加载模型；若有已训练的权重就加载
UNET = get_model("DiffusionUNet", base_ch=32).to(DEVICE).eval()  # ← 32通道
diff_ckpt = "artifacts/checkpoints/diffusion.pt"               # ← 同名路径不变
if os.path.exists(diff_ckpt):
    UNET.load_state_dict(torch.load(diff_ckpt, map_location="cpu"))
    print("[A4] loaded diffusion checkpoint (base_ch=32):", diff_ckpt)
else:
    print("[A4] WARNING: diffusion.pt not found; using random init.")




EBM = get_model("EnergyCNN").to(DEVICE).eval()
ebm_ckpt = "artifacts/checkpoints/ebm.pt"
if os.path.exists(ebm_ckpt):
    EBM.load_state_dict(torch.load(ebm_ckpt, map_location=DEVICE))

@router.post("/image/generate/diffusion")
def generate_diffusion(n: int = 4, steps: int = 60):
    ddpm = DDPMHelper(timesteps=steps, device=DEVICE)
    x = torch.randn(n, 3, 64, 64, device=DEVICE)
    for s in reversed(range(steps)):
        t = torch.full((n,), s, device=DEVICE, dtype=torch.long)
        betas   = ddpm.betas[t][:, None, None, None]
        alphas  = 1.0 - betas
        sqrt_1m = torch.sqrt(1 - ddpm.alphas_cum[t])[:, None, None, None]
        eps = UNET(x, t)
        mean = (1/torch.sqrt(alphas)) * (x - betas/sqrt_1m * eps)
        noise = torch.randn_like(x) if s > 0 else torch.zeros_like(x)
        x = mean + torch.sqrt(betas) * noise
    grid = make_grid((x.clamp(-1,1)+1)/2, nrow=int(math.sqrt(n)))
    out = "artifacts/samples/diffusion_grid.png"
    save_image(grid, out)
    return {"ok": True, "path": out}

@router.post("/image/generate/ebm")
def generate_ebm(n: int = 16, k: int = 30, step_size: float = 0.01, noise_scale: float = 0.005):
    x = torch.randn(n, 3, 64, 64, device=DEVICE).clamp(-1,1)
    x = _langevin(x, EBM, k=k, step_size=step_size, noise_scale=noise_scale)
    grid = make_grid((x.clamp(-1,1)+1)/2, nrow=int(math.sqrt(n)))
    out = "artifacts/samples/ebm_grid.png"
    save_image(grid, out)
    return {"ok": True, "path": out}


diff_ckpt = "artifacts/checkpoints/diffusion.pt"
if os.path.exists(diff_ckpt):
    UNET.load_state_dict(torch.load(diff_ckpt, map_location=DEVICE))
    print(f"[A4] loaded diffusion checkpoint: {diff_ckpt}")

ebm_ckpt = "artifacts/checkpoints/ebm.pt"
if os.path.exists(ebm_ckpt):
    EBM.load_state_dict(torch.load(ebm_ckpt, map_location=DEVICE))
    print(f"[A4] loaded EBM checkpoint: {ebm_ckpt}")




