"""
Step 3b — Fine-tune the UnityEyes-trained gaze model on real MPIIGaze images.

Starts from models/gaze_model.pth (trained purely on synthetic UnityEyes
renders, diagnosed via compare_modes.py AUC as having a sim-to-real domain
gap -- see project notes) and continues training on MPIIGaze's Normalized
eye images (see mpiigaze_preprocess.py / mpiigaze_dataset.py), which are
real webcam-captured eyes with real lighting/skin/noise variation.

Deliberately NEVER overwrites models/gaze_model.pth -- saves to a new path
so the original UnityEyes-only checkpoint stays available for comparison
(compare_modes.py --model-path already supports A/B testing checkpoints).

Low learning rate + few epochs: this is fine-tuning an already-converged
model, not training from scratch.

Usage:
    python 3b_finetune_mpiigaze.py                    # default settings
    python 3b_finetune_mpiigaze.py --epochs 6 --lr 3e-5

Outputs:
    models/gaze_model_v3_mpiigaze.pth
    results/mpiigaze_finetune_curves.png
"""

import argparse
import importlib
import math
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

SCRIPT_DIR = Path(__file__).parent
MODEL_DIR  = SCRIPT_DIR / "models"
RESULTS    = SCRIPT_DIR / "results"
BASE_MODEL_PATH = MODEL_DIR / "gaze_model.pth"
OUT_MODEL_PATH  = MODEL_DIR / "gaze_model_v3_mpiigaze.pth"

sys.path.insert(0, str(SCRIPT_DIR))
_train_mod = importlib.import_module("3_train")
build_model = _train_mod.build_model
mean_angular_error_deg = _train_mod.mean_angular_error_deg
recalibrate_batchnorm = _train_mod.recalibrate_batchnorm

from mpiigaze_dataset import get_dataloaders, VAL_PARTICIPANTS
import checkpoint_meta


def finetune(args):
    if not BASE_MODEL_PATH.exists():
        raise FileNotFoundError(f"No base model at {BASE_MODEL_PATH}. Run 3_train.py first.")

    train_loader, val_loader = get_dataloaders(
        batch_size=args.batch_size, augment=not args.no_augment
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model.load_state_dict(torch.load(BASE_MODEL_PATH, map_location=device))
    model = model.to(device)

    opt = Adam(model.parameters(), lr=args.lr)
    sched = StepLR(opt, step_size=3, gamma=0.5)
    crit = nn.MSELoss()

    if device.type == "cuda":
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")

    best_err = float("inf")
    history = {"train_loss": [], "val_loss": [], "val_err_deg": []}

    print(f"\nFine-tuning {BASE_MODEL_PATH.name} on MPIIGaze for {args.epochs} epochs "
          f"(lr={args.lr}) …\n")
    print(f"{'Epoch':>5}  {'Train Loss':>12}  {'Val Loss':>10}  {'Val Err°':>10}  {'Time':>8}")
    print("─" * 56)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            preds = model(imgs)
            loss = crit(preds, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        ang_errs = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs)
                val_loss += crit(preds, labels).item() * imgs.size(0)
                ang_errs.append(mean_angular_error_deg(preds, labels))
        val_loss /= len(val_loader.dataset)
        val_err = sum(ang_errs) / len(ang_errs)

        sched.step()

        elapsed = time.time() - t0
        print(f"{epoch:>5}  {train_loss:>12.6f}  {val_loss:>10.6f}  {val_err:>10.2f}°  {elapsed:>6.1f}s")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_err_deg"].append(val_err)

        if val_err < best_err:
            best_err = val_err
            torch.save(model.state_dict(), OUT_MODEL_PATH)
            print(f"         ↳ New best  ({best_err:.2f}°) — saved to {OUT_MODEL_PATH}")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nFine-tuning complete. Best val angular error on MPIIGaze (p13/p14 held out): "
          f"{best_err:.2f}°")

    recalibrated_err = None
    if not args.no_augment:
        # This block is why gaze_model_v3_mpiigaze.pth shipped broken on
        # 2026-07-27: the run was interrupted before reaching it, leaving the
        # per-epoch checkpoint above with BN running stats from AUGMENTED
        # batches (83.11° in eval() vs 8.60° with live batch stats). Two
        # changes since:
        #   - recalibrate on TRAIN data, not val_loader. Refitting on val
        #     contaminated the same split used for model selection above.
        #   - if this stage does not run, the checkpoint is NOT publishable;
        #     the warning below and the sidecar's `bn_recalibrated` flag make
        #     that visible instead of silent.
        print("\nRecalibrating BatchNorm running stats against clean (unaugmented) "
              "MPIIGaze TRAINING data before final save …")
        clean_train_loader, _ = get_dataloaders(batch_size=args.batch_size,
                                                augment=False)
        model.load_state_dict(torch.load(OUT_MODEL_PATH, map_location=device))
        recalibrate_batchnorm(model, clean_train_loader, device)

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

        torch.save(model.state_dict(), OUT_MODEL_PATH)
        print(f"Recalibrated weights saved -> {OUT_MODEL_PATH}")

    checkpoint_meta.save_meta(
        OUT_MODEL_PATH,
        script="3b_finetune_mpiigaze.py",
        arch="EfficientNet-B0, 2-neuron regression head (image-only)",
        data_source="MPIIGaze Normalized (eval subset), fine-tuned from gaze_model.pth",
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        augment=not args.no_augment,
        crop_mode="tight",
        val_participants=VAL_PARTICIPANTS,
        val_error_deg=round(recalibrated_err if recalibrated_err is not None else best_err, 2),
        bn_recalibrated=not args.no_augment,
        bn_recalibrated_on="TRAIN participants, unaugmented" if not args.no_augment else None,
    )
    print(f"Provenance   saved -> {checkpoint_meta.sidecar_path(OUT_MODEL_PATH)}")

    _save_curves(history)

    print("\nIMPORTANT: a good MPIIGaze val angular error here does NOT by itself prove "
          "the sim-to-real gap is closed -- that was exactly the trap with the original "
          "5.31° UnityEyes val error coexisting with ~0.55-0.76 real-webcam AUC. The real "
          "test is re-running compare_modes.py with --model-path models/gaze_model_v3_mpiigaze.pth "
          "--crop tight and checking whether trained-mode AUC actually moves up from the "
          "0.55-0.76 baseline band (see comparison_20260725_130917.csv, AUC 0.755, as the "
          "cleanest reference session).")
    return model


def _save_curves(history):
    try:
        import matplotlib.pyplot as plt
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(epochs, history["train_loss"], label="Train")
        ax1.plot(epochs, history["val_loss"], label="Val")
        ax1.set_title("MSE Loss (MPIIGaze fine-tune)"); ax1.set_xlabel("Epoch"); ax1.legend()

        ax2.plot(epochs, history["val_err_deg"], color="orange", label="Val err")
        ax2.set_title("Val Angular Error (°) — MPIIGaze p13/p14"); ax2.set_xlabel("Epoch")
        ax2.legend()

        out = RESULTS / "mpiigaze_finetune_curves.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Training curves saved → {out}")
    except Exception as e:
        print(f"(Could not save curves: {e})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128, dest="batch_size")
    parser.add_argument("--lr", type=float, default=3e-5,
                        help="low LR since this is fine-tuning an already-converged model")
    parser.add_argument("--no-augment", action="store_true", dest="no_augment")
    args = parser.parse_args()
    finetune(args)
