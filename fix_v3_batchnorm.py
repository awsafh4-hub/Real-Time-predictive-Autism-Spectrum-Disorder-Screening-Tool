"""
Completes the interrupted MPIIGaze fine-tune run that produced
models/gaze_model_v3_mpiigaze.pth.

Diagnosis (2026-07-27):
  3b_finetune_mpiigaze.py saves a per-epoch "new best" checkpoint at line 123,
  then AFTER the epoch loop recalibrates BatchNorm running statistics against
  clean data (lines 132-151) and re-saves. That run never reached the second
  stage -- results/mpiigaze_finetune_log.txt is 0 bytes and
  results/mpiigaze_finetune_curves.png was never written.

  So v3 shipped with BN running stats accumulated over AUGMENTED batches --
  the identical failure that produced gaze_model_v2_aug_broken.pth. Measured
  on 1500 held-out MPIIGaze samples:

      eval()  (running stats) : 82.61 deg   <- what inference actually used
      train() (live batch)    :  8.84 deg   <- what the weights can really do

  The weights were fine. The statistics were destroyed. Every real-webcam
  result attributed to "the fine-tune made it worse" was measured against a
  model emitting near-noise.

Two deliberate differences from 3b_finetune_mpiigaze.py's own recalibration:

  1. Refits on the TRAIN participants, not val. The original passes val_loader
     (3b_finetune_mpiigaze.py:137) -- the same split used for model selection
     at line 121. Refitting BN on it contaminates the only clean number in the
     experiment.
  2. Refits on UNAUGMENTED data explicitly. The point is to measure the
     statistics of images as they arrive at inference, not as augmentation
     distorted them.

Usage:
    python fix_v3_batchnorm.py                    # writes v3_bnfixed + sidecar
    python fix_v3_batchnorm.py --dry-run          # report only, save nothing
"""

import argparse
import importlib
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import torch
from torch.utils.data import ConcatDataset, DataLoader

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

_train_mod = importlib.import_module("3_train")
build_model = _train_mod.build_model
mean_angular_error_deg = _train_mod.mean_angular_error_deg
recalibrate_batchnorm = _train_mod.recalibrate_batchnorm

import mpiigaze_dataset as md
import checkpoint_meta

IN_PATH = SCRIPT_DIR / "models" / "gaze_model_v3_mpiigaze.pth"
OUT_PATH = SCRIPT_DIR / "models" / "gaze_model_v3_bnfixed.pth"


def evaluate(model, loader, device, train_mode=False):
    model.train() if train_mode else model.eval()
    errs = []
    with torch.no_grad():
        for imgs, labels in loader:
            errs.append(mean_angular_error_deg(model(imgs.to(device)),
                                               labels.to(device)))
    return sum(errs) / len(errs)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Clean, unaugmented TRAIN data -- what BN statistics should reflect.
    calib_ds = ConcatDataset([md.MPIIGazeDataset(p, augment=False)
                              for p in md.TRAIN_PARTICIPANTS])
    calib_loader = DataLoader(calib_ds, batch_size=128, shuffle=True,
                              num_workers=0, pin_memory=True)

    # Held-out participants, untouched by the recalibration above.
    val_ds = ConcatDataset([md.MPIIGazeDataset(p, augment=False)
                            for p in md.VAL_PARTICIPANTS])
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    print(f"Calibration set : {len(calib_ds)} samples ({len(md.TRAIN_PARTICIPANTS)} train participants, unaugmented)")
    print(f"Validation set  : {len(val_ds)} samples ({md.VAL_PARTICIPANTS}, never used for calibration)\n")

    model = build_model()
    model.load_state_dict(torch.load(IN_PATH, map_location=device))
    model.to(device)

    before_eval = evaluate(model, val_loader, device, train_mode=False)
    before_live = evaluate(model, val_loader, device, train_mode=True)
    print(f"BEFORE  eval() running-stats : {before_eval:7.2f} deg")
    print(f"BEFORE  train() live-batch   : {before_live:7.2f} deg")
    print(f"        gap                  : {before_eval - before_live:7.2f} deg "
          f"({'BN COLLAPSED' if before_eval > before_live * 1.5 else 'BN healthy'})\n")

    print("Refitting BatchNorm running statistics on clean training data …")
    model.load_state_dict(torch.load(IN_PATH, map_location=device))
    model.to(device)
    recalibrate_batchnorm(model, calib_loader, device)

    after_eval = evaluate(model, val_loader, device, train_mode=False)
    print(f"\nAFTER   eval() running-stats : {after_eval:7.2f} deg")
    print(f"        improvement          : {before_eval - after_eval:7.2f} deg\n")

    if args.dry_run:
        print("--dry-run: nothing saved.")
        return

    torch.save(model.state_dict(), OUT_PATH)
    checkpoint_meta.save_meta(
        OUT_PATH,
        script="fix_v3_batchnorm.py",
        arch="EfficientNet-B0, 2-neuron regression head (image-only)",
        data_source="MPIIGaze Normalized (eval subset), fine-tuned from gaze_model.pth",
        parent_checkpoint="gaze_model_v3_mpiigaze.pth",
        val_error_deg=round(after_eval, 2),
        val_participants=md.VAL_PARTICIPANTS,
        crop_mode="tight",
        bn_recalibrated_on="TRAIN participants, unaugmented",
        notes=(f"Completes the interrupted 3b_finetune run. v3 shipped with BN running "
               f"stats from augmented batches: {before_eval:.2f} deg in eval() vs "
               f"{before_live:.2f} deg with live batch stats. After refit: {after_eval:.2f} deg. "
               f"CAUTION: a good MPIIGaze val error does NOT establish real-webcam "
               f"performance -- labels are in MPIIGaze normalized-camera space, which "
               f"the inference pipeline does not reconstruct. Must be validated with "
               f"compare_modes.py --crop tight."),
    )
    print(f"Saved -> {OUT_PATH}")
    print(f"Saved -> {checkpoint_meta.sidecar_path(OUT_PATH)}")
    print("\nNext: python compare_modes.py --model-path models/gaze_model_v3_bnfixed.pth --crop tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", dest="dry_run")
    main(ap.parse_args())
