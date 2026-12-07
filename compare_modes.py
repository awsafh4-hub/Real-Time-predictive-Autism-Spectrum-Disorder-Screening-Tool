"""
Controlled ground-truth comparison: geometric vs trained vs nitec.

Runs all three estimators on the SAME live frames through a scripted
look-at / look-away protocol (same idea as 4_inference.py's --calibrate
routine), so every frame has a KNOWN ground-truth eye-contact label -- not
manual annotation, but a scripted schedule the user follows on screen.

Before scoring, each method is calibrated with 4_inference.calibrate()'s own
logic (run once per method, same look-at-camera / look-away routine) instead
of trusting hardcoded thresholds -- geometric and trained get a per-session
angular threshold (trained also gets calibrate()'s pitch/yaw re-centering
offset for its sim-to-real bias), and NITEC gets a per-session probability
threshold rather than its built-in 0.5 cutoff, which calibrate()'s docstring
notes is calibrated for closer-range ego-vision footage and rarely clears at
laptop-webcam distance even though the probability itself is real,
directionally-correct signal.

Each method's threshold-based contact decision is scored against ground
truth with accuracy + Cohen's kappa (same metric 5_metrics.py uses for
manual-label validation). ROC-AUC is also reported on each method's
continuous, threshold-free score (geometric/trained angular deviation,
nitec probability) -- this shows whether the underlying signal separates
the classes at all, independent of where the threshold was set.

The first ~0.7s of each phase is discarded as a guard band: frames recorded
while the subject is still moving their eyes toward the new phase would
otherwise get labelled with the destination phase's ground truth.

Usage:
    python compare_modes.py --cycles 4 --phase-seconds 5
"""

import argparse
import importlib
import json
import math
import sys
import time
from datetime import datetime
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
from gaze_common import RollingSmoother

RESULTS = SCRIPT_DIR / "results"
RESULTS.mkdir(exist_ok=True)

# Rolling-mean window (frames) applied to each method's decision score before
# thresholding -- see RollingSmoother in gaze_common.py and 4_inference.py's
# SMOOTH_WINDOW. Reduces single-frame flips near the threshold, which is
# exactly what Cohen's kappa penalizes.
SMOOTH_WINDOW = 5


def run_comparison(cycles: int, phase_seconds: float, source: str, model_path=None,
                   save_frames: bool = True, include_nitec_finetune: bool = True):
    landmarker     = inf.build_face_landmarker()
    resolved_model = Path(model_path or inf.MODEL_PATH)
    trained_model  = inf.build_trained(resolved_model)
    nitec_pipeline = inf.build_nitec()
    nitec_ft_pipeline = inf.build_nitec(finetune=True) if include_nitec_finetune else None

    print(f"\ntrained-mode checkpoint: {checkpoint_meta.describe(resolved_model)}")

    cap = cv2.VideoCapture(int(source) if source == "0" else source)
    if not cap.isOpened():
        raise IOError(f"Cannot open: {source}")

    n_methods = 4 if include_nitec_finetune else 3
    print("\n=== Calibrating per-method thresholds ===")
    print("Same look-at-camera / look-away routine as 4_inference.py "
          "--calibrate, run once per method.\n")

    print(f"[1/{n_methods}] geometric")
    geo_threshold, geo_pitch_offset, geo_yaw_offset, _ = inf.calibrate(
        landmarker, cap, "geometric")

    print(f"[2/{n_methods}] trained")
    trained_threshold, pitch_offset, yaw_offset, _ = inf.calibrate(
        landmarker, cap, "trained", trained_model=trained_model)

    print(f"[3/{n_methods}] nitec (zero-shot)")
    _, _, _, nitec_threshold = inf.calibrate(
        landmarker, cap, "nitec", nitec_pipeline=nitec_pipeline)

    nitec_ft_threshold = 0.5
    if include_nitec_finetune:
        print(f"[4/{n_methods}] nitec (fine-tuned, Track A)")
        _, _, _, nitec_ft_threshold = inf.calibrate(
            landmarker, cap, "nitec", nitec_pipeline=nitec_ft_pipeline)

    print("Calibrated thresholds:")
    print(f"  geometric      = {geo_threshold:.2f} deg "
          f"(offset {geo_pitch_offset:+.2f}, {geo_yaw_offset:+.2f})")
    print(f"  trained        = {trained_threshold:.2f} deg "
          f"(offset {pitch_offset:+.2f}, {yaw_offset:+.2f})")
    print(f"  nitec          = {nitec_threshold:.3f}")
    if include_nitec_finetune:
        print(f"  nitec_finetune = {nitec_ft_threshold:.3f}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows, row_idx = [], 0
    GUARD_S = 0.7  # discard frames right after a phase change -- subject is
                   # still moving their eyes toward the new phase

    # One smoother per method's decision score, running continuously across
    # the whole session (not reset per phase) -- matches how this would
    # behave in real deployment, where there are no phase boundaries to
    # reset on. The GUARD_S discard above already handles the transition-blur
    # problem at phase boundaries; this only needs to damp single-frame noise.
    geo_pitch_smoother = RollingSmoother(SMOOTH_WINDOW)
    geo_yaw_smoother   = RollingSmoother(SMOOTH_WINDOW)
    tr_pitch_smoother  = RollingSmoother(SMOOTH_WINDOW)
    tr_yaw_smoother    = RollingSmoother(SMOOTH_WINDOW)
    nitec_smoother     = RollingSmoother(SMOOTH_WINDOW)
    nitec_ft_smoother  = RollingSmoother(SMOOTH_WINDOW)

    # Session id is fixed up front so the frame directory and the CSV that
    # indexes it always agree, even if the run is aborted with Q.
    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    frames_dir = RESULTS / f"frames_{session_ts}"
    if save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving frames -> {frames_dir}")

    print(f"\n=== Controlled comparison: {cycles} cycles x 2 phases x "
          f"{phase_seconds}s each ===")
    print("Follow the on-screen instructions. Press Q at any time to stop "
          "early (whatever was collected so far still gets scored).\n")

    aborted = False
    for cycle in range(cycles):
        for phase_name, ground_truth in [
            ("LOOK AT THE CAMERA", 1),
            ("LOOK AWAY",          0),
        ]:
            phase_start = time.time()
            deadline    = phase_start + phase_seconds

            while time.time() < deadline:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                # Clean copy taken BEFORE any overlay is drawn. The whole
                # session's imagery used to be discarded -- only derived
                # numbers survived -- so no captured frame could ever be
                # reused to train a model, re-score a new checkpoint, or
                # re-crop differently, and every experiment needed a fresh
                # live capture. Saved mirrored, exactly as every estimator
                # below sees it (see frames_mirrored in the manifest).
                clean_frame = frame.copy()

                # ── geometric + trained (share the same face detection) ──
                geo_pitch = geo_yaw = geo_dev = 0.0
                geo_contact = False
                trained_pitch = trained_yaw = trained_dev = 0.0
                trained_contact = False
                trained_valid = False   # stays False when no face/crop is found

                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                lm_result = landmarker.detect(mp_img)
                lm = lm_result.face_landmarks[0] if lm_result.face_landmarks else None
                if lm is not None:
                    geo_pitch, geo_yaw = inf.geometric_gaze(lm, h, w)
                    # calibrate() derives geo_threshold from offset-corrected
                    # deviations (it does this for every mode, not just
                    # trained -- see its docstring), so the comparison here
                    # must use the same corrected deviation or the threshold
                    # is systematically wrong. Correct in place, same
                    # convention the trained branch below uses.
                    geo_pitch -= geo_pitch_offset
                    geo_yaw   -= geo_yaw_offset
                    geo_pitch = geo_pitch_smoother.update(geo_pitch)
                    geo_yaw   = geo_yaw_smoother.update(geo_yaw)
                    geo_dev = math.sqrt(geo_pitch ** 2 + geo_yaw ** 2)
                    geo_contact = geo_dev <= geo_threshold

                    crop, _ = inf.CROP_FN(frame, lm, h, w)
                    if crop is not None:
                        # frame was mirrored above for display; the model
                        # was trained on un-mirrored UnityEyes renders
                        crop_for_model = cv2.flip(crop, 1)
                        raw_tp, raw_ty = inf.trained_gaze(trained_model, crop_for_model)
                        raw_tp -= pitch_offset
                        raw_ty -= yaw_offset
                        # Validity is checked on the RAW reading before it
                        # ever reaches the smoother -- a genuinely degenerate
                        # prediction (|angle| > 90 deg or non-finite) must not
                        # be averaged in, or it corrupts several subsequent
                        # frames' smoothed value instead of just this one.
                        trained_valid = inf.is_plausible_gaze(raw_tp, raw_ty)
                        if trained_valid:
                            trained_pitch = tr_pitch_smoother.update(raw_tp)
                            trained_yaw   = tr_yaw_smoother.update(raw_ty)
                        else:
                            trained_pitch = tr_pitch_smoother.update(None)
                            trained_yaw   = tr_yaw_smoother.update(None)
                        if trained_pitch is not None and trained_yaw is not None:
                            trained_dev = math.sqrt(trained_pitch ** 2 + trained_yaw ** 2)
                            trained_contact = trained_valid and trained_dev <= trained_threshold

                # ── nitec (needs a clean, undrawn frame) ──
                nitec_prob = 0.0
                nitec_contact = False
                with torch.no_grad():
                    nitec_results = nitec_pipeline.predict(frame)
                if nitec_results.results.shape[0] > 0:
                    nitec_prob = nitec_smoother.update(float(nitec_results.results[0]))
                    nitec_contact = nitec_prob >= nitec_threshold

                # ── nitec fine-tuned (same clean frame, second checkpoint) ──
                nitec_ft_prob = 0.0
                nitec_ft_contact = False
                if include_nitec_finetune:
                    with torch.no_grad():
                        nitec_ft_results = nitec_ft_pipeline.predict(frame, lm, h, w)
                    if nitec_ft_results.results.shape[0] > 0:
                        nitec_ft_prob = nitec_ft_smoother.update(float(nitec_ft_results.results[0]))
                        nitec_ft_contact = nitec_ft_prob >= nitec_ft_threshold

                # ── overlay (drawn after all predictions) ──
                remaining = deadline - time.time()
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (30, 30, 30), -1)
                cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
                cv2.putText(frame, phase_name, (w // 2 - 220, h // 2 - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 255), 2)
                cv2.putText(frame, f"{max(0, remaining):.1f}s   cycle {cycle + 1}/{cycles}",
                            (w // 2 - 170, h // 2 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.putText(frame,
                            f"geometric: {'CONTACT' if geo_contact else 'away'} (dev={geo_dev:.1f})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0) if geo_contact else (0, 0, 255), 1)
                cv2.putText(frame,
                            f"trained:   {'CONTACT' if trained_contact else 'away'} (dev={trained_dev:.1f})",
                            (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0) if trained_contact else (0, 0, 255), 1)
                cv2.putText(frame,
                            f"nitec:     {'CONTACT' if nitec_contact else 'away'} (p={nitec_prob:.2f})",
                            (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0) if nitec_contact else (0, 0, 255), 1)
                if include_nitec_finetune:
                    cv2.putText(frame,
                                f"nitec-ft:  {'CONTACT' if nitec_ft_contact else 'away'} (p={nitec_ft_prob:.2f})",
                                (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 0) if nitec_ft_contact else (0, 0, 255), 1)
                cv2.putText(frame, "Q = stop early", (w - 150, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)

                cv2.imshow("Comparison - press Q to stop", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    aborted = True
                    break

                if time.time() - phase_start >= GUARD_S:
                    frame_file = ""
                    if save_frames:
                        frame_file = f"{row_idx:05d}.jpg"
                        cv2.imwrite(str(frames_dir / frame_file), clean_frame,
                                    [cv2.IMWRITE_JPEG_QUALITY, 95])
                    rows.append({
                        "frame":               row_idx,
                        "frame_file":          frame_file,
                        "timestamp_s":         round(row_idx / fps, 3),
                        "ground_truth":        ground_truth,
                        "geometric_pitch_deg": round(geo_pitch, 2),
                        "geometric_yaw_deg":   round(geo_yaw, 2),
                        "geometric_dev":       round(geo_dev, 2),
                        "geometric_contact":   int(geo_contact),
                        "trained_pitch_deg":   round(trained_pitch, 2),
                        "trained_yaw_deg":     round(trained_yaw, 2),
                        "trained_dev":         round(trained_dev, 2),
                        "trained_contact":     int(trained_contact),
                        "trained_valid":       int(trained_valid),
                        "nitec_prob":          round(nitec_prob, 3),
                        "nitec_contact":       int(nitec_contact),
                        "nitec_finetune_prob":    round(nitec_ft_prob, 3) if include_nitec_finetune else None,
                        "nitec_finetune_contact": int(nitec_ft_contact) if include_nitec_finetune else None,
                    })
                    row_idx += 1

            if aborted:
                break
        if aborted:
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

    if not rows:
        print("No frames collected -- nothing to score.")
        return None

    df = pd.DataFrame(rows)
    csv_path = RESULTS / f"comparison_{session_ts}.csv"
    df.to_csv(csv_path, index=False)

    # Manifest ties the CSV, the frame directory and the exact checkpoint
    # together. Without it a results file is uninterpretable six weeks later.
    manifest = {
        "session":           session_ts,
        "csv":               csv_path.name,
        "frames_dir":        frames_dir.name if save_frames else None,
        "frames_mirrored":   True,
        "n_frames":          len(df),
        "n_contact":         int(df["ground_truth"].sum()),
        "n_away":            int((df["ground_truth"] == 0).sum()),
        "aborted_early":     aborted,
        "crop_mode":         inf.CROP_MODE if hasattr(inf, "CROP_MODE") else None,
        "trained_checkpoint": resolved_model.name,
        "trained_provenance": checkpoint_meta.load_meta(resolved_model),
        "thresholds": {
            "geometric": round(geo_threshold, 3),
            "trained":   round(trained_threshold, 3),
            "nitec":     round(nitec_threshold, 3),
            "nitec_finetune": round(nitec_ft_threshold, 3) if include_nitec_finetune else None,
        },
        # Recorded so rescore_frames.py can reuse the LIVE calibration instead
        # of re-deriving it from a prefix. Sessions captured before 2026-07-27
        # lack these, which is why that script has a fallback at all.
        "offsets": {
            "geometric": [round(geo_pitch_offset, 3), round(geo_yaw_offset, 3)],
            "trained":   [round(pitch_offset, 3), round(yaw_offset, 3)],
        },
    }
    manifest_path = RESULTS / f"comparison_{session_ts}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nSaved -> {csv_path}")
    print(f"Saved -> {manifest_path}")
    if save_frames:
        print(f"Saved -> {frames_dir}{chr(92)}  ({len(df)} frames)")
    print(f"Frames collected: {len(df)}  "
          f"(ground truth: {df['ground_truth'].sum()} contact / "
          f"{(df['ground_truth'] == 0).sum()} away)")

    n_invalid = int((df["trained_valid"] == 0).sum())
    if n_invalid:
        print(f"\n⚠  {n_invalid}/{len(df)} frames ({n_invalid / len(df):.0%}) had an "
              f"implausible trained-mode prediction (|angle| > "
              f"{inf.MAX_PLAUSIBLE_ANGLE_DEG:.0f}° or non-finite).")
        print("   Those frames are excluded from the trained row below. A high rate "
              "here means a broken checkpoint,")
        print("   not a hard session -- check BatchNorm running stats before trusting "
              "anything else about it.")
    print()

    score_dataframe(df)
    return df


def score_dataframe(df):
    """Print accuracy / Cohen κ / ROC-AUC per method for a comparison frame.

    Split out of run_comparison() so it can be re-run on an existing
    comparison_*.csv without spending another live capture session -- and so
    it can be tested without a webcam at all.
    """
    # Score oriented so higher = more likely "contact" (class 1), matching
    # what roc_auc_score expects -- geometric/trained deviation is inverted
    # since lower deviation means more likely contact. Each method carries
    # the row subset it may legitimately be scored on: trained-mode frames
    # with an implausible prediction are excluded rather than allowed to
    # drag the metric toward a number nobody can interpret. Older CSVs have
    # no trained_valid column, so derive it from the angles when absent.
    legacy = "trained_valid" not in df.columns
    if legacy:
        valid = df.apply(
            lambda r: inf.is_plausible_gaze(r["trained_pitch_deg"], r["trained_yaw_deg"]),
            axis=1,
        )
        print("⚠  Legacy CSV: no trained_valid column, so validity is derived from the\n"
              "   recorded angles -- but accuracy and κ still come from contact decisions\n"
              "   made against that session's capture-time thresholds. AUC (threshold-free)\n"
              "   is the only directly comparable column here. On a session where most\n"
              "   frames are invalid, a high accuracy over the handful that survive is an\n"
              "   artefact, not a result -- read the n column before quoting anything.\n")
    else:
        valid = df["trained_valid"] == 1

    methods = {
        "geometric": ("geometric_contact", -df["geometric_dev"], df.index),
        "trained":   ("trained_contact",   -df["trained_dev"], df.index[valid]),
        "nitec":     ("nitec_contact",      df["nitec_prob"], df.index),
    }
    if "nitec_finetune_contact" in df.columns and df["nitec_finetune_contact"].notna().any():
        methods["nitec_finetune"] = (
            "nitec_finetune_contact", df["nitec_finetune_prob"], df.index)

    print(f"{'Method':<15}  {'Accuracy':>10}  {'Cohen κ':>10}  {'ROC-AUC':>10}  {'n':>6}")
    print("-" * 59)
    for method, (col, score, idx) in methods.items():
        if col not in df.columns:
            continue
        if len(idx) == 0:
            print(f"{method:<15}  {'--':>10}  {'--':>10}  {'--':>10}  {0:>6}"
                  f"   (no valid frames)")
            continue
        y_true = df.loc[idx, "ground_truth"]
        acc   = accuracy_score(y_true, df.loc[idx, col])
        kappa = cohen_kappa_score(y_true, df.loc[idx, col])
        auc   = (roc_auc_score(y_true, score.loc[idx])
                 if y_true.nunique() > 1 else float("nan"))
        print(f"{method:<15}  {acc:>10.3f}  {kappa:>10.3f}  {auc:>10.3f}  {len(idx):>6}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--cycles", type=int, default=4,
                        help="number of look-at/look-away cycles")
    parser.add_argument("--phase-seconds", type=float, default=5.0,
                        dest="phase_seconds",
                        help="seconds per phase (each cycle = 2x this)")
    parser.add_argument("--model-path", type=Path, default=None,
                        dest="model_path",
                        help="trained-mode checkpoint to load (default: "
                             "models/gaze_model.pth) -- lets you compare "
                             "checkpoints, e.g. models/gaze_model_v1_noaug.pth")
    parser.add_argument("--crop", default="wide", choices=["wide", "tight"],
                        help="eye-crop composition for the trained method: "
                             "wide=UnityEyes framing (default, use with "
                             "gaze_model.pth), tight=MPIIGaze framing (use "
                             "with gaze_model_v3_bnfixed.pth)")
    parser.add_argument("--no-save-frames", action="store_true", dest="no_save_frames",
                        help="do not write results/frames_<ts>/ -- saves disk but "
                             "makes the session unusable as training data or for "
                             "re-scoring a future checkpoint offline")
    parser.add_argument("--rescore", type=Path, default=None,
                        help="re-score an existing comparison_*.csv and exit "
                             "(no webcam, no capture) -- applies the current "
                             "validity filtering to old sessions")
    parser.add_argument("--no-nitec-finetune", action="store_true",
                        dest="no_nitec_finetune",
                        help="skip the fine-tuned NITEC checkpoint (Track A) "
                             "-- 3-way comparison instead of 4-way")
    args = parser.parse_args()

    if args.rescore:
        print(f"Re-scoring {args.rescore}\n")
        score_dataframe(pd.read_csv(args.rescore))
        sys.exit(0)

    inf.set_crop_mode(args.crop)
    run_comparison(cycles=args.cycles, phase_seconds=args.phase_seconds,
                   source=args.source, model_path=args.model_path,
                   save_frames=not args.no_save_frames,
                   include_nitec_finetune=not args.no_nitec_finetune)
