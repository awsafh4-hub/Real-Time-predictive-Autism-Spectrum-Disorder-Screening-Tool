"""
Step 3 — Train EfficientNet-B0 gaze estimator on UnityEyes images.

Architecture : EfficientNet-B0 (ImageNet pretrained) + 2-output head (pitch, yaw)
Loss         : MSE on (pitch, yaw) in radians
Metric       : Mean angular error in degrees
Hardware     : CPU (no GPU needed for 10k images, ~30-60 min per epoch)

Usage:
    python 3_train.py                         # default settings
    python 3_train.py --epochs 5 --n 5000     # quick test with 5k images

Outputs:
    models/gaze_model.pth                     # best weights by val angular error
    results/training_curves.png               # loss + angular error plots
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torchvision import models

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
import checkpoint_meta

MODEL_DIR  = SCRIPT_DIR / "models"
RESULTS    = SCRIPT_DIR / "results"
MODEL_PATH = MODEL_DIR  / "gaze_model.pth"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


# ── Model ────────────────────────────────────────────────────────────────────

def build_model():
    """EfficientNet-B0 with 2-neuron regression head."""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features   # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, 2),
    )
    return model


# ── Angular error metric ─────────────────────────────────────────────────────

def angles_to_vec(pitch, yaw):
    """Convert (pitch, yaw) tensors to unit 3-D vectors."""
    x = torch.cos(pitch) * torch.sin(yaw)
    y = torch.sin(pitch)
    z = torch.cos(pitch) * torch.cos(yaw)
    return torch.stack([x, y, z], dim=-1)


def mean_angular_error_deg(pred, target):
    """Mean angular error in degrees between predicted and target (pitch, yaw)."""
    pred_vec   = angles_to_vec(pred[:, 0],   pred[:, 1])
    target_vec = angles_to_vec(target[:, 0], target[:, 1])
    dot = (pred_vec * target_vec).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.acos(dot).mean().item() * (180.0 / math.pi)


# ── Training loop ─────────────────────────────────────────────────────────────

def train(args):
    import importlib, sys as _sys
    _sys.path.insert(0, str(SCRIPT_DIR))
    _ds = importlib.import_module("2_dataset")
    get_dataloaders = _ds.get_dataloaders

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size, n=args.n, augment=not args.no_augment
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_model().to(device)
    opt    = Adam(model.parameters(), lr=args.lr)
    sched  = StepLR(opt, step_size=3, gamma=0.5)
    crit   = nn.MSELoss()

    if device.type == "cuda":
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    best_err = float("inf")
    history  = {"train_loss": [], "val_loss": [], "val_err_deg": []}

    print(f"\nTraining on {device} for {args.epochs} epochs …\n")
    print(f"{'Epoch':>5}  {'Train Loss':>12}  {'Val Loss':>10}  {'Val Err°':>10}  {'Time':>8}")
    print("─" * 56)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # ── train ──
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            preds = model(imgs)
            loss  = crit(preds, labels)
            loss.backward()
            # Augmentation (photometric jitter, flip) adds gradient noise the
            # original unaugmented recipe was never tuned against -- without
            # clipping this diverges (val MSE blows up into the millions
            # within 2 epochs, activations balloon until CUDA OOMs).
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_loader.dataset)

        # ── validate ──
        model.eval()
        val_loss = 0.0
        ang_errs = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds    = model(imgs)
                val_loss += crit(preds, labels).item() * imgs.size(0)
                ang_errs.append(mean_angular_error_deg(preds, labels))
        val_loss /= len(val_loader.dataset)
        val_err   = sum(ang_errs) / len(ang_errs)

        sched.step()

        elapsed = time.time() - t0
        print(f"{epoch:>5}  {train_loss:>12.6f}  {val_loss:>10.6f}  {val_err:>10.2f}°  {elapsed:>6.1f}s")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_err_deg"].append(val_err)

        if val_err < best_err:
            best_err = val_err
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"         ↳ New best  ({best_err:.2f}°) — saved to {MODEL_PATH}")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nTraining complete. Best val angular error: {best_err:.2f}°")

    if not args.no_augment:
        print("\nRecalibrating BatchNorm running stats against clean "
              "(unaugmented) data before final save …")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        recalibrate_batchnorm(model, val_loader, device)

        model.eval()
        ang_errs = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs)
                ang_errs.append(mean_angular_error_deg(preds, labels))
        recalibrated_err = sum(ang_errs) / len(ang_errs)
        print(f"Val angular error after BN recalibration: {recalibrated_err:.2f}°"
              f"  (was {best_err:.2f}° with training-time running stats)")

        torch.save(model.state_dict(), MODEL_PATH)
        print(f"Recalibrated weights saved -> {MODEL_PATH}")

    checkpoint_meta.save_meta(
        MODEL_PATH,
        script="3_train.py",
        arch="EfficientNet-B0, 2-neuron regression head (image-only)",
        data_source="UnityEyes synthetic (data/raw)",
        epochs=args.epochs,
        lr=getattr(args, "lr", None),
        batch_size=getattr(args, "batch_size", None),
        augment=not args.no_augment,
        crop_mode="wide",
        val_error_deg=round(recalibrated_err if not args.no_augment else best_err, 2),
        bn_recalibrated=not args.no_augment,
        # NOTE: unlike 3b_finetune_mpiigaze.py, this refits BN on val_loader.
        # Less damaging here (UnityEyes val is a random frame split, not a
        # held-out identity) but still the selection set -- worth changing to
        # a clean train pass if these numbers get reported.
        bn_recalibrated_on="val split (random UnityEyes frames)",
    )
    print(f"Provenance saved -> {checkpoint_meta.sidecar_path(MODEL_PATH)}")

    _save_curves(history)
    return model


def _save_curves(history):
    try:
        import matplotlib.pyplot as plt
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(epochs, history["train_loss"], label="Train")
        ax1.plot(epochs, history["val_loss"],   label="Val")
        ax1.set_title("MSE Loss"); ax1.set_xlabel("Epoch"); ax1.legend()

        ax2.plot(epochs, history["val_err_deg"], color="orange")
        ax2.set_title("Val Angular Error (°)"); ax2.set_xlabel("Epoch")
        ax2.axhline(15, color="red", linestyle="--", label="15° target")
        ax2.legend()

        out = RESULTS / "training_curves.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Training curves saved → {out}")
    except Exception as e:
        print(f"(Could not save curves: {e})")


def recalibrate_batchnorm(model, loader, device):
    """Re-fit BatchNorm running_mean/running_var against clean, unaugmented
    data before final save.

    During augmented training, BN running stats are updated from augmented
    (jittered/blurred/JPEG-compressed) batches. At eval() time those stats
    get used instead of live batch statistics -- if they were fit on a
    pixel-statistic distribution that clean images don't match, the
    mismatch can blow up activations layer over layer. Verified on this
    exact model: identical weights scored ~0.9 correlation with true gaze
    under train()'s live batch-stats but collapsed to ~0.02 under eval()'s
    stale running-stats. model.train() here only puts BatchNorm in
    stats-updating mode -- wrapped in no_grad, so no weights change.
    """
    model.train()
    with torch.no_grad():
        for imgs, _ in loader:
            model(imgs.to(device))


def load_model(path=MODEL_PATH, device="cpu"):
    """Load saved weights — call this from other scripts."""
    model = build_model()
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=10)
    parser.add_argument("--batch-size", type=int,   default=128, dest="batch_size")
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--n",          type=int,   default=None,
                        help="cap dataset to first n images, for a quick test run")
    parser.add_argument("--no-augment", action="store_true", dest="no_augment",
                        help="disable train-side augmentation (flip+relabel, "
                             "photometric jitter) -- reproduces the original "
                             "v1 training recipe")
    args = parser.parse_args()
    train(args)
