# app/a4_train.py  —— 轻强度 + 心跳日志版
import os, time, torch
from helper_lib.data_loader import get_cifar10_loaders, get_device
from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion, train_ebm

def _sync(device: str):
    # 避免 MPS/CUDA 异步导致“看起来卡住”，周期性同步
    try:
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
    except Exception:
        pass

def main():
    # 确保输出目录
    os.makedirs("artifacts/checkpoints", exist_ok=True)
    os.makedirs("artifacts/samples", exist_ok=True)

    device = get_device()  # Mac 上通常为 "mps"
    print(f"[SETUP] device={device}")

    # 1) 数据（更轻：batch_size=32, num_workers=2；64x64 & [-1,1]）
    dl_train, _ = get_cifar10_loaders(batch_size=32, num_workers=2, img_size=64)

    # 2) 训练 Diffusion（UNet，base_ch=32）—— 轻强度
    print("[Diffusion] START  epochs=2  timesteps=250  batch=32  base_ch=32")
    t0 = time.time()
    unet = get_model("DiffusionUNet", base_ch=32)  # 关键：改成 32 通道
    train_diffusion(
        unet,
        dl_train,
        device=device,
        epochs=2,          # 轻训练
        timesteps=250,     # 轻训练
        log_interval=20,   # 心跳更频繁
    )
    _sync(device)
    torch.save(unet.state_dict(), "artifacts/checkpoints/diffusion.pt")
    print(f"[Diffusion] DONE in {time.time()-t0:.1f}s  -> artifacts/checkpoints/diffusion.pt")

    # 3) 训练 EBM（EnergyCNN）—— 轻强度
    print("[EBM] START  epochs=2  k=30  batch=64")
    t1 = time.time()
    ebm = get_model("EnergyCNN")
    train_ebm(
        ebm,
        dl_train,
        device=device,
        epochs=2,          # ↓ from 5
        k=30,              # ↓ from 60
        step_size=0.01,
        noise_scale=0.005,
        log_interval=20,   # 心跳更频繁
    )
    _sync(device)
    torch.save(ebm.state_dict(), "artifacts/checkpoints/ebm.pt")
    print(f"[EBM] DONE in {time.time()-t1:.1f}s  -> artifacts/checkpoints/ebm.pt")

    print("[ALL DONE] Weights saved under artifacts/checkpoints/")

if __name__ == "__main__":
    main()
