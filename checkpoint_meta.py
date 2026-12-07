"""
Provenance sidecars for model checkpoints.

Every .pth in models/ gets a matching .json recording what produced it. Without
this the results table is undefendable: session comparison_20260725_120421 was
scored at 12:04 on 2026-07-25, between gaze_model_v1_noaug.pth (11:11) and
gaze_model_v2_aug_broken.pth (12:54), and there is now no way to determine which
checkpoint it actually used -- so 398 frames of ground-truth data had to be
discarded rather than explained.

Written by 3_train.py and 3b_finetune_mpiigaze.py at save time; read by
compare_modes.py so every comparison CSV records which checkpoint it scored.

Usage:
    python checkpoint_meta.py            # print a provenance table for models/
"""

import json
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
MODEL_DIR = SCRIPT_DIR / "models"


def sidecar_path(model_path) -> Path:
    return Path(model_path).with_suffix(".json")


def save_meta(model_path, **fields):
    """Write <model>.json next to <model>.pth.

    Conventional fields (all optional, none enforced -- an incomplete record
    beats no record): script, data_source, n_samples, epochs, lr, batch_size,
    augment, val_error_deg, crop_mode, arch, notes.
    """
    meta = {"saved_at": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": Path(model_path).name}
    meta.update(fields)

    path = sidecar_path(model_path)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_meta(model_path):
    """Return the sidecar dict, or None if this checkpoint has no provenance."""
    path = sidecar_path(model_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def describe(model_path) -> str:
    """One-line provenance summary for logging into a results CSV/console."""
    meta = load_meta(model_path)
    name = Path(model_path).name
    if meta is None:
        return f"{name} (NO PROVENANCE RECORD)"
    bits = [name]
    for key in ("data_source", "epochs", "lr", "crop_mode", "val_error_deg"):
        if meta.get(key) is not None:
            bits.append(f"{key}={meta[key]}")
    return "  ".join(bits)


def main():
    rows = sorted(MODEL_DIR.glob("*.pth"))
    if not rows:
        print(f"No checkpoints in {MODEL_DIR}")
        return
    print(f"{'checkpoint':<34} {'data_source':<22} {'val_err':>8}  notes")
    print("-" * 100)
    for pth in rows:
        meta = load_meta(pth) or {}
        val = meta.get("val_error_deg")
        print(f"{pth.name:<34} {str(meta.get('data_source', '?')):<22} "
              f"{(f'{val}' if val is not None else '?'):>8}  "
              f"{meta.get('notes', '')}")


if __name__ == "__main__":
    main()
