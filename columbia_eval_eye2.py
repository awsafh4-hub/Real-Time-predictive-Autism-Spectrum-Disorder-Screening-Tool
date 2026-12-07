"""
Score the both-eye Columbia classifier (the one 4_inference.py --mode columbia
loads) exactly the way live mode uses it: two eye crops per image, the two
probabilities averaged.

  1. Columbia held-out TEST people (6, never trained on). Cutoff fixed on the
     6 VAL people, then applied to test unchanged -- an honest score.
  2. The student's own 3 webcam captures (unseen). Scored at the Columbia val
     cutoff, and at a cutoff refitted on the captures (optimistic, but the
     same policy compare_on_captures.py used for every method).

Usage:  python columbia_eval_eye2.py
Output: results/columbia_eye2_eval.json, results/columbia_eye2_*_predictions.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from columbia_finetune_captures import DEV, build_cache, predict_frames
from columbia_eval_captures import scores, youden
from columbia_train import build_model
from finetune_nitec import DEFAULT_SESSIONS


def columbia_split(df, split):
    """Columbia rows reshaped so predict_frames averages each photo's two eyes."""
    d = df[df.split == split]
    return d.assign(session=d.person.astype(str),
                    frame_file=d.path.str.replace("_Rm.jpg", ".jpg", regex=False))


def main(a):
    model = build_model().to(DEV)
    model.load_state_dict(torch.load(a.ckpt, map_location=DEV))

    man = pd.read_csv(SCRIPT_DIR / "data" / "columbia" / "manifest_eye2.csv")
    va = predict_frames(model, columbia_split(man, "val"))
    te = predict_frames(model, columbia_split(man, "test"))
    cut = youden(va.label.values, va.prob.values)

    res = {"checkpoint": str(a.ckpt), "val_cutoff_both_eyes": round(cut, 4),
           "columbia_val": scores(va.label.values, va.prob.values, cut),
           "columbia_test": scores(te.label.values, te.prob.values, cut),
           "columbia_test_by_head_pose": {str(k): scores(g.label.values, g.prob.values, cut)
                                          for k, g in te.groupby("head_pose")}}
    print(json.dumps(res, indent=1), flush=True)

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(SCRIPT_DIR / "models" / "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.5))
    cap = predict_frames(model, pd.concat(
        [build_cache(SCRIPT_DIR / s, landmarker) for s in DEFAULT_SESSIONS], ignore_index=True))
    y, p = cap.label.values, cap.prob.values
    refit = youden(y, p)
    res["captures"] = {
        "cutoff_refit_pooled": round(refit, 4),
        "pooled_at_val_cutoff": scores(y, p, cut),
        "pooled_refit": scores(y, p, refit),
        "per_session_refit": {s: scores(g.label.values, g.prob.values, youden(g.label.values, g.prob.values))
                              for s, g in cap.groupby("session")},
        "by_head_pose_refit": {hp: scores(g.label.values, g.prob.values, refit)
                               for hp, g in cap.groupby("head_pose")}}

    out = SCRIPT_DIR / "results"
    (out / "columbia_eye2_eval.json").write_text(json.dumps(res, indent=1))
    te.to_csv(out / "columbia_eye2_test_predictions.csv", index=False)
    cap.to_csv(out / "columbia_eye2_captures_predictions.csv", index=False)
    print(json.dumps(res["captures"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path,
                    default=SCRIPT_DIR / "models" / "columbia_classifier_loose_noblur_eye2.pth")
    main(ap.parse_args())
