"""
Re-run a trained checkpoint over a saved capture session, offline.

This is the payoff of storing frames (see compare_modes.py): any checkpoint can
now be evaluated against any recorded session with no webcam and no re-capture,
so checkpoints are compared on IDENTICAL frames rather than on separate sessions
that differ in lighting, distance and mood. Every number in the project's
comparison table before 2026-07-27 came from a different session per checkpoint
and was confounded accordingly.

Calibration, and why the numbers here can differ slightly from compare_modes.py
------------------------------------------------------------------------------
compare_modes.py calibrates live, before capture, via 4_inference.calibrate():
the "look at camera" phase mean becomes the empirical zero point (pitch/yaw
offset) and the threshold is the midpoint between the two phases' mean
deviations. Those offsets were not recorded in older manifests, so this script
re-derives them from a CALIBRATION PREFIX -- the first --calib-frames frames of
each class -- and then scores only the REMAINING frames. The prefix is excluded
from scoring, so the reported metrics are not fit on the frames they describe.

ROC-AUC is the headline number: it is threshold-free, so it is unaffected by
where the threshold landed and is the fair comparison between checkpoints.

Usage:
    python rescore_frames.py results/frames_20260727_111012 \
        --model models/gaze_model_v3_bnfixed.pth --crop tight

    # unsupervised test-time BatchNorm adaptation on this session's own crops
    python rescore_frames.py results/frames_20260727_111012 \
        --model models/gaze_model_v3_bnfixed.pth --crop tight --adabn

    # strict version: adapt BN on one session, score on another
    python rescore_frames.py results/frames_20260727_111012 \
        --model models/gaze_model_v3_bnfixed.pth --crop tight \
        --adabn-from results/frames_20260727_120000
"""

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
inf = importlib.import_module("4_inference")
import checkpoint_meta
from gaze_common import TRANSFORM, is_plausible_gaze

RESULTS = SCRIPT_DIR / "results"


def session_paths(frames_dir: Path):
    """Resolve the CSV and manifest that accompany a frames_<ts>/ directory."""
    ts = frames_dir.name.replace("frames_", "")
    csv = RESULTS / f"comparison_{ts}.csv"
    manifest = RESULTS / f"comparison_{ts}.json"
    if not csv.exists():
        raise FileNotFoundError(f"No CSV for this session: {csv}")
    return csv, (manifest if manifest.exists() else None)


def extract_crops(frames_dir: Path, df: pd.DataFrame, landmarker):
    """Run MediaPipe over every saved frame and return the model-ready eye crops.

    Mirrors compare_modes.py's capture path exactly: frames were stored already
    mirrored (as displayed), and the model expects an un-mirrored eye, so each
    crop is flipped back -- same cv2.flip(crop, 1) the live path applies.
    """
    crops, keep = [], []
    for i, row in df.iterrows():
        fname = row.get("frame_file")
        if not isinstance(fname, str) or not fname:
            continue
        path = frames_dir / fname
        if not path.exists():
            continue
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        h, w = frame.shape[:2]

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = landmarker.detect(mp_img)
        if not res.face_landmarks:
            continue
        crop, _ = inf.CROP_FN(frame, res.face_landmarks[0], h, w)
        if crop is None:
            continue

        crops.append(cv2.flip(crop, 1))
        keep.append(i)

    return crops, keep


@torch.no_grad()
def predict(model, crops, device, batch_size=64):
    """Batched forward pass over BGR crops -> (N, 2) degrees."""
    out = []
    for start in range(0, len(crops), batch_size):
        batch = torch.stack([
            TRANSFORM(_to_pil(c)) for c in crops[start:start + batch_size]
        ]).to(device)
        out.append(model(batch).cpu())
    return torch.cat(out).numpy() * (180.0 / math.pi)


def _to_pil(crop_bgr):
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))


def adabn(model, crops, device, batch_size=64):
    """Unsupervised test-time BatchNorm adaptation (AdaBN).

    Refits BN running statistics on target-domain images. Uses NO labels, so it
    is legitimate transductive test-time adaptation rather than training on the
    test set -- but the honest, stricter form is --adabn-from, which adapts on a
    different session entirely. Reported separately for that reason.
    """
    model.train()
    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            batch = torch.stack([
                TRANSFORM(_to_pil(c)) for c in crops[start:start + batch_size]
            ]).to(device)
            model(batch)
    model.eval()
    return model


def calibrate_offline(pitch, yaw, y_true, n_calib):
    """Re-derive 4_inference.calibrate()'s offset + threshold from a prefix.

    Returns (offset_pitch, offset_yaw, threshold, calib_mask). The offset is the
    mean of the first n_calib CONTACT frames -- the same "look at camera is the
    empirical zero" rule the live calibration uses. The threshold is the
    midpoint of the two classes' mean corrected deviations, as live.
    """
    contact_idx = np.flatnonzero(y_true == 1)[:n_calib]
    away_idx = np.flatnonzero(y_true == 0)[:n_calib]
    if len(contact_idx) == 0 or len(away_idx) == 0:
        raise ValueError("Not enough frames of each class to calibrate.")

    off_p = float(pitch[contact_idx].mean())
    off_y = float(yaw[contact_idx].mean())

    dev = np.sqrt((pitch - off_p) ** 2 + (yaw - off_y) ** 2)
    threshold = float((dev[contact_idx].mean() + dev[away_idx].mean()) / 2)

    calib_mask = np.zeros(len(y_true), dtype=bool)
    calib_mask[contact_idx] = True
    calib_mask[away_idx] = True
    return off_p, off_y, threshold, calib_mask


def main(args):
    frames_dir = Path(args.frames_dir)
    csv_path, manifest_path = session_paths(frames_dir)
    df = pd.read_csv(csv_path)

    inf.set_crop_mode(args.crop)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Session   : {frames_dir.name}  ({len(df)} rows)")
    print(f"Checkpoint: {checkpoint_meta.describe(args.model)}")
    print(f"Crop mode : {args.crop}\n")

    landmarker = inf.build_face_landmarker()
    print("Extracting crops from saved frames …")
    crops, keep = extract_crops(frames_dir, df, landmarker)
    print(f"  {len(crops)}/{len(df)} frames yielded a usable eye crop\n")
    if not crops:
        print("Nothing to score.")
        return

    model = inf.build_trained(Path(args.model))
    model.to(device).eval()

    if args.adabn_from:
        src = Path(args.adabn_from)
        src_csv, _ = session_paths(src)
        print(f"AdaBN: refitting BatchNorm on {src.name} (different session, no labels used) …")
        src_crops, _ = extract_crops(src, pd.read_csv(src_csv), landmarker)
        print(f"  {len(src_crops)} crops")
        adabn(model, src_crops, device)
    elif args.adabn:
        print("AdaBN: refitting BatchNorm on this session's own crops "
              "(transductive, no labels used) …")
        adabn(model, crops, device)

    landmarker.close()

    preds = predict(model, crops, device)
    sub = df.iloc[keep].reset_index(drop=True)
    y_true = sub["ground_truth"].to_numpy()
    pitch, yaw = preds[:, 0], preds[:, 1]

    valid = np.array([is_plausible_gaze(p, y) for p, y in zip(pitch, yaw)])
    n_bad = int((~valid).sum())
    if n_bad:
        print(f"⚠  {n_bad}/{len(valid)} frames had an implausible prediction — excluded.\n")

    off_p, off_y, threshold, calib_mask = calibrate_offline(
        pitch, yaw, y_true, args.calib_frames)
    dev = np.sqrt((pitch - off_p) ** 2 + (yaw - off_y) ** 2)
    contact = (dev <= threshold).astype(int)

    score_mask = valid & ~calib_mask
    n = int(score_mask.sum())
    print(f"Calibration prefix: {int(calib_mask.sum())} frames "
          f"(offset {off_p:+.2f}, {off_y:+.2f}; threshold {threshold:.2f})")
    print(f"Scored on         : {n} held-out frames\n")

    if n == 0 or len(np.unique(y_true[score_mask])) < 2:
        print("Not enough held-out frames of both classes to score.")
        return

    acc = accuracy_score(y_true[score_mask], contact[score_mask])
    kappa = cohen_kappa_score(y_true[score_mask], contact[score_mask])
    auc = roc_auc_score(y_true[score_mask], -dev[score_mask])

    print(f"{'Accuracy':>10}  {'Cohen κ':>10}  {'ROC-AUC':>10}  {'n':>6}")
    print("-" * 42)
    print(f"{acc:>10.3f}  {kappa:>10.3f}  {auc:>10.3f}  {n:>6}\n")

    # Prediction spread vs class separation -- the mean-regression check. If the
    # gap between the classes is small relative to the frame-to-frame spread,
    # the model is emitting near-constant output and the AUC is riding on noise.
    m = score_mask
    sep = abs(yaw[m & (y_true == 1)].mean() - yaw[m & (y_true == 0)].mean())
    spread = yaw[m].std()
    print(f"yaw spread (std)      : {spread:6.2f}°")
    print(f"between-class gap     : {sep:6.2f}°")
    print(f"effect size (gap/std) : {sep / spread:6.2f}"
          f"   {'← below ~0.5 means the signal is buried in noise' if sep / spread < 0.5 else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", help="results/frames_<timestamp>")
    ap.add_argument("--model", default="models/gaze_model.pth")
    ap.add_argument("--crop", default="wide", choices=["wide", "tight"])
    ap.add_argument("--calib-frames", type=int, default=40, dest="calib_frames",
                    help="frames per class used to re-derive offset/threshold, "
                         "then excluded from scoring")
    ap.add_argument("--adabn", action="store_true",
                    help="refit BatchNorm on this session's crops before scoring")
    ap.add_argument("--adabn-from", default=None, dest="adabn_from",
                    help="refit BatchNorm on a DIFFERENT session's crops (stricter)")
    main(ap.parse_args())
