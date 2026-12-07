"""
One-shot backfill of provenance sidecars for checkpoints that predate
checkpoint_meta.py.

Records only what is actually inferable from file timestamps and logs, and
marks everything uncertain as uncertain. An honest "unknown" is worth more
here than a plausible guess -- guessing is what made comparison_20260725_120421
unusable in the first place.

Run once:
    python backfill_checkpoint_meta.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
import checkpoint_meta

MODELS = SCRIPT_DIR / "models"

ARCH = "EfficientNet-B0, 2-neuron regression head (image-only, no head-pose stream)"

RECORDS = {
    "gaze_model_v1_noaug.pth": dict(
        script="3_train.py",
        arch=ARCH,
        data_source="UnityEyes synthetic (data/raw, ~20k images)",
        augment=False,
        crop_mode="wide",
        val_error_deg=None,
        confidence="LOW -- reconstructed from file mtime 2026-07-25 11:11, no log survives",
        notes="First run, no photometric augmentation. Val error not recorded anywhere.",
    ),
    "gaze_model_v2_aug_broken.pth": dict(
        script="3_train.py",
        arch=ARCH,
        data_source="UnityEyes synthetic (data/raw, ~20k images)",
        augment=True,
        crop_mode="wide",
        val_error_deg=None,
        status="BROKEN -- DO NOT USE",
        confidence="MEDIUM -- filename and mtime 2026-07-25 12:54 are self-describing",
        notes="BatchNorm running stats fit on augmented batches; correlation with true "
              "gaze collapsed to ~0.02 under eval(). Superseded by v2_recalibrated. "
              "Kept only as the before-case for the BN write-up.",
    ),
    "gaze_model_v2_recalibrated.pth": dict(
        script="3_train.py + recalibrate_batchnorm()",
        arch=ARCH,
        data_source="UnityEyes synthetic (data/raw, ~20k images)",
        augment=True,
        crop_mode="wide",
        bn_recalibrated_on="clean unaugmented UnityEyes data",
        val_error_deg=None,
        confidence="LOW for val_error -- see notes",
        notes="Byte-identical (md5) to gaze_model.pth. The often-quoted 5.31 deg figure "
              "comes from results/train_full_log.txt, whose mtime is 2026-07-22 23:52 -- "
              "three days BEFORE this checkpoint (2026-07-25 12:56). That log describes a "
              "DIFFERENT run and must not be attributed to this file. This checkpoint's "
              "own val error was never recorded.",
    ),
    "gaze_model.pth": dict(
        script="3_train.py + recalibrate_batchnorm()",
        arch=ARCH,
        data_source="UnityEyes synthetic (data/raw, ~20k images)",
        augment=True,
        crop_mode="wide",
        alias_of="gaze_model_v2_recalibrated.pth",
        confidence="HIGH for identity (md5-verified), LOW for metrics",
        notes="Active default checkpoint. Byte-identical to v2_recalibrated -- see that "
              "sidecar. Real-webcam ROC-AUC 0.55-0.76 across comparison_20260725_*.csv.",
    ),
    "gaze_model_v3_mpiigaze.pth": dict(
        script="3b_finetune_mpiigaze.py (RUN DID NOT COMPLETE)",
        arch=ARCH,
        data_source="MPIIGaze Normalized eval subset, fine-tuned from gaze_model.pth",
        augment=True,
        crop_mode="tight",
        val_participants=["p13", "p14"],
        val_error_deg=83.11,
        status="BROKEN -- superseded by gaze_model_v3_bnfixed.pth",
        confidence="HIGH -- measured directly 2026-07-27",
        notes="Per-epoch checkpoint from 3b_finetune_mpiigaze.py:123. The run never "
              "reached the post-loop BatchNorm recalibration at lines 132-151: "
              "results/mpiigaze_finetune_log.txt is 0 bytes and "
              "results/mpiigaze_finetune_curves.png was never written. So this shipped "
              "with BN running stats from augmented batches -- the same failure as "
              "v2_aug_broken. Measured on 6000 held-out MPIIGaze samples: 83.11 deg in "
              "eval() vs 8.60 deg with live batch stats. Every real-webcam result "
              "attributed to 'the MPIIGaze fine-tune made things worse' was measured "
              "against this near-noise state. Fixed by fix_v3_batchnorm.py -> 8.16 deg.",
    ),
    "nitec_rs18_e20.pth": dict(
        script="third-party -- not trained in this project",
        arch="ResNet-18 binary eye-contact classifier",
        data_source="NITEC dataset (Hempel et al., WACV 2024)",
        source_url="https://github.com/thohemp/nitec",
        confidence="HIGH -- published pretrained release, mtime 2023-11-20",
        notes="Baseline, not a project artefact. Best real-webcam ROC-AUC measured so far "
              "(0.67-0.93). Fine-tune target for the direct-classification track.",
    ),
}


def main():
    written = skipped = 0
    for name, fields in RECORDS.items():
        path = MODELS / name
        if not path.exists():
            print(f"skip   {name}  (not present)")
            skipped += 1
            continue
        if checkpoint_meta.load_meta(path) is not None:
            print(f"skip   {name}  (sidecar already exists)")
            skipped += 1
            continue
        checkpoint_meta.save_meta(path, backfilled=True, **fields)
        print(f"wrote  {checkpoint_meta.sidecar_path(path).name}")
        written += 1

    print(f"\n{written} written, {skipped} skipped.\n")
    checkpoint_meta.main()


if __name__ == "__main__":
    main()
