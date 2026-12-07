"""
Fair side-by-side of three eye-contact methods on the SAME recorded frames.

compare_modes.py only runs live, so it cannot score the saved capture_*
sessions. This does one pass per frame: un-mirror, detect landmarks once,
then feed the same face to all three methods.

  columbia  the student's own classifier (Columbia Gaze, split by person):
            the live both-eye model, its two eye probabilities averaged
            (the right eye = left-eye crop of the mirrored frame, as trained)
  nitec0    NITEC zero-shot (published weights, trained by its authors)
  geometric MediaPipe iris ratio, no model

Fine-tuned NITEC is deliberately excluded: it trained on these very sessions
(finetune_nitec.py DEFAULT_SESSIONS), so it is not a fair rival here.

Every method is scored the same way: AUC, then balanced accuracy and Cohen's
kappa at a cutoff refitted per session (Youden's J) -- the optimistic policy
the existing report tables already use for every row.

Usage:  python compare_on_captures.py
"""
import importlib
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

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from columbia_train import EVAL_T as COLUMBIA_T
from columbia_train import build_model as build_columbia
from finetune_nitec import EVAL_TRANSFORM as NITEC_T
from finetune_nitec import DEFAULT_SESSIONS, face_crop
from gaze_common import tight_crop_eye
from score_nitec import build_model as build_nitec

inf = importlib.import_module("4_inference")
OUT = SCRIPT_DIR / "results" / "compare_on_captures"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collect(session_dir: Path, landmarker, columbia, nitec):
    """One pass: un-mirror, detect once, score all three methods."""
    mirrored = json.loads((session_dir / "session.json").read_text()).get("frames_mirrored", False)
    df = pd.read_csv(session_dir / "labels.csv")
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    rows, missed = [], 0
    for i, r in enumerate(df.itertuples()):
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
        lm = res.face_landmarks[0]

        flipped = cv2.flip(frame, 1)
        res_m = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)))
        eyes = [tight_crop_eye(frame, lm, h, w)[0],
                tight_crop_eye(flipped, res_m.face_landmarks[0], h, w)[0] if res_m.face_landmarks else None]
        face = face_crop(frame, lm, h, w)
        if any(e is None for e in eyes) or face is None:
            missed += 1; continue

        with torch.no_grad():
            x = torch.stack([COLUMBIA_T(cv2.cvtColor(e, cv2.COLOR_BGR2RGB)) for e in eyes]).to(DEV)
            pc = torch.softmax(columbia(x), 1)[:, 1].mean().item()
            pn = torch.softmax(nitec(NITEC_T(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
                                     .unsqueeze(0).to(DEV)), 1)[0, 1].item()
        pitch, yaw = inf.geometric_gaze(lm, h, w)

        rows.append({"session": session_dir.name, "frame_file": r.frame_file,
                     "label": int(r.label), "head_pose": r.head_pose,
                     "columbia": pc, "nitec0": pn,
                     "geometric": -float(np.hypot(pitch, yaw))})   # higher = more contact
        if (i + 1) % 1000 == 0:
            print(f"    {i + 1}/{len(df)}", flush=True)
    print(f"  {session_dir.name}: {len(rows)} frames, {missed} skipped")
    return pd.DataFrame(rows)


def score(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    cut = thr[np.argmax(tpr - fpr)]
    pred = (s >= cut).astype(int)
    return {"auc": round(float(roc_auc_score(y, s)), 3),
            "bal_acc": round(float(balanced_accuracy_score(y, pred)), 3),
            "kappa": round(float(cohen_kappa_score(y, pred)), 3)}


def table(title, groups, methods):
    print(f"\n{title}")
    print(f"  {'':26s}" + "".join(f"{m:>22s}" for m in methods))
    print(f"  {'':26s}" + "".join(f"{'AUC   bal   kappa':>22s}" for _ in methods))
    for name, g in groups:
        line = f"  {name:26s}"
        for m in methods:
            s = score(g.label.values, g[m].values)
            line += f"{s['auc']:>10.3f}{s['bal_acc']:>6.3f}{s['kappa']:>6.3f}"
        print(line)


def main():
    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(SCRIPT_DIR / "models" / "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.5))

    columbia = build_columbia().to(DEV)
    columbia.load_state_dict(torch.load(
        SCRIPT_DIR / "models" / "columbia_classifier_loose_noblur_eye2.pth", map_location=DEV))
    columbia.eval()
    nitec = build_nitec(SCRIPT_DIR / "models" / "nitec_rs18_e20.pth").to(DEV).eval()

    df = pd.concat([collect(SCRIPT_DIR / s, landmarker, columbia, nitec)
                    for s in DEFAULT_SESSIONS], ignore_index=True)
    df.to_csv(f"{OUT}_predictions.csv", index=False)

    methods = ["columbia", "nitec0", "geometric"]
    print(f"\n{'=' * 92}\n{len(df)} frames, {int(df.label.sum())} eye-contact"
          "   (cutoff refitted per row -- optimistic, same policy for every method)")
    table("PER SESSION", list(df.groupby("session")) + [("POOLED", df)], methods)
    table("BY HEAD POSE (pooled)", list(df.groupby("head_pose")), methods)

    res = {"n": len(df), "contact": int(df.label.sum()),
           "note": "cutoff refitted per row (Youden's J); fine-tuned NITEC excluded "
                   "(it trained on these sessions)",
           "pooled": {m: score(df.label.values, df[m].values) for m in methods},
           "per_session": {s: {m: score(g.label.values, g[m].values) for m in methods}
                           for s, g in df.groupby("session")},
           "by_head_pose": {hp: {m: score(g.label.values, g[m].values) for m in methods}
                            for hp, g in df.groupby("head_pose")}}
    Path(f"{OUT}_metrics.json").write_text(json.dumps(res, indent=1))
    print(f"\n-> {OUT}_metrics.json  and  {OUT}_predictions.csv")


if __name__ == "__main__":
    main()
