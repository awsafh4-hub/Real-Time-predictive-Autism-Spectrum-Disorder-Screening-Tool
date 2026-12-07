"""
Test the Columbia-trained classifier on the student's OWN webcam captures.

The captures are fully unseen: the model never trained on them, and Columbia
has no overlap with them (different people, camera, room, distance). So this
measures the studio-to-webcam gap, and -- via the head_pose column -- whether
the +30 deg head-turn weakness seen on Columbia val shows up as a real
right-turn failure (HANDOFF section 6 says that log was never made).

Crops are rebuilt with gaze_common.tight_crop_eye. results/_nitec_face_cache
holds FACE crops for the NITEC models and must not be reused here.

Scores the LEFT eye only (a per-eye check). Live mode averages both eyes:
columbia_eval_eye2.py scores it that way, and its numbers are the ones to report.

Usage:
    python columbia_eval_captures.py
    python columbia_eval_captures.py --ckpt models/columbia_classifier_loose_noblur.pth
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from columbia_train import Crops, build_model
from finetune_nitec import DEFAULT_SESSIONS
from gaze_common import tight_crop_eye

CACHE = SCRIPT_DIR / "results" / "_columbia_eye_cache"


def build_eye_cache(session_dir: Path, landmarker) -> pd.DataFrame:
    """One tight left-eye crop per labelled frame, cached to disk.

    capture_eyecontact.py stores frames mirrored (session.json
    "frames_mirrored": true) because it shows the subject a mirror view while
    recording. Columbia photos are not mirrored and this model trained without
    flip augmentation, so a mirrored eye reads its horizontal gaze backwards --
    exactly what gaze_common.trained_gaze's docstring warns about. Un-mirror
    BEFORE landmark detection, so the landmarks match the pixels.
    """
    mirrored = json.loads((session_dir / "session.json").read_text()).get("frames_mirrored", False)
    df = pd.read_csv(session_dir / "labels.csv")
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)   # -1 = ambiguous
    out_dir = CACHE / session_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, missed = [], 0
    for r in df.itertuples():
        cache_path = out_dir / r.frame_file
        if not cache_path.exists():
            frame = cv2.imread(str(session_dir / "frames" / r.frame_file))
            if frame is None:
                missed += 1; continue
            if mirrored:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if not res.face_landmarks:
                missed += 1; continue
            crop = tight_crop_eye(frame, res.face_landmarks[0], h, w)[0]
            if crop is None:
                missed += 1; continue
            cv2.imwrite(str(cache_path), crop)
        rows.append({"path": str(cache_path), "label_loose": int(r.label),
                     "session": session_dir.name, "head_pose": r.head_pose,
                     "angle": r.angle_from_camera_deg, "frame_file": r.frame_file})
    print(f"  {session_dir.name}: {len(rows)} frames, {missed} with no face"
          f"{' (un-mirrored)' if mirrored else ''}")
    return pd.DataFrame(rows)


def scores(y, p, cut):
    pred = (p >= cut).astype(int)
    return {"n": int(len(y)), "contact": int(y.sum()),
            "auc": round(float(roc_auc_score(y, p)), 4) if 0 < y.sum() < len(y) else None,
            "bal_acc": round(float(balanced_accuracy_score(y, pred)), 4),
            "kappa": round(float(cohen_kappa_score(y, pred)), 4)}


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def main(a):
    meta = json.loads(Path(str(a.ckpt).replace(".pth", ".json")).read_text())
    print(f"checkpoint: {a.ckpt}\n  input={meta['input']}  val_auc={meta['val_auc']:.4f} "
          f"val_cutoff={meta['cutoff']:.4f}\n")

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(SCRIPT_DIR / "models" / "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.5))
    df = pd.concat([build_eye_cache(SCRIPT_DIR / s, landmarker) for s in DEFAULT_SESSIONS],
                   ignore_index=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device))
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in DataLoader(Crops(df, "label_loose", False), batch_size=64):
            probs.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu())
    df["prob"] = torch.cat(probs).numpy()

    y, p = df.label_loose.values, df.prob.values
    res = {"checkpoint": str(a.ckpt), "val_auc": meta["val_auc"],
           "cutoffs": {"val_youden": round(meta["cutoff"], 4), "plain": 0.5,
                       "refit_pooled": round(youden(y, p), 4)},
           "pooled": {k: scores(y, p, c) for k, c in
                      [("at_val_cutoff", meta["cutoff"]), ("at_0.5", 0.5), ("refit_here", youden(y, p))]},
           "per_session": {}, "by_head_pose_refit": {}}

    for s, g in df.groupby("session"):
        res["per_session"][s] = {"at_val_cutoff": scores(g.label_loose.values, g.prob.values, meta["cutoff"]),
                                 "refit_here": scores(g.label_loose.values, g.prob.values,
                                                      youden(g.label_loose.values, g.prob.values))}
    cut = youden(y, p)
    for hp, g in df.groupby("head_pose"):
        res["by_head_pose_refit"][hp] = scores(g.label_loose.values, g.prob.values, cut)

    out = SCRIPT_DIR / "results" / "columbia_on_captures"
    Path(f"{out}_metrics.json").write_text(json.dumps(res, indent=1))
    df.to_csv(f"{out}_predictions.csv", index=False)
    print(json.dumps(res, indent=1))
    print(f"\nper-frame probabilities -> {out}_predictions.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path,
                    default=SCRIPT_DIR / "models" / "columbia_classifier_loose_noblur_eye2.pth")
    main(ap.parse_args())
