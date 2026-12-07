"""
Fine-tune the Columbia classifier on the student's OWN webcam captures,
leave-one-session-out.

Why: the Columbia model is trained on studio photos (chin rest, 2 m, DSLR,
black background) and drops from 0.871 AUC on held-out Columbia people to
0.752 on real webcam frames -- unusable live. Fine-tuning on real frames is
the standard fix, and it is what finetune_nitec.py already did for NITEC.

Honesty: there is only ONE person in these captures, so this cannot measure
transfer to new people -- that claim rests on the 6 held-out Columbia people.
What it does measure is transfer to an unseen SESSION (different day, light,
distance). Each fold trains on two sessions and tests on the third, and the
test session is never trained on.

Both eyes are used: the second crop comes from the mirrored frame, matching
columbia_prepare.py --crop eye2. Per frame the two eyes' probabilities are
averaged, which is what makes the decision symmetric.

Usage:
    python columbia_finetune_captures.py
    python columbia_finetune_captures.py --epochs 2 --limit 400   # quick check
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
import torch.nn as nn
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from columbia_train import Crops, build_model
from finetune_nitec import DEFAULT_SESSIONS
from gaze_common import tight_crop_eye

CACHE = SCRIPT_DIR / "results" / "_columbia_eye2_cache"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_cache(session_dir: Path, landmarker) -> pd.DataFrame:
    """Two tight eye crops per labelled frame (left, and mirrored right)."""
    mirrored = json.loads((session_dir / "session.json").read_text()).get("frames_mirrored", False)
    df = pd.read_csv(session_dir / "labels.csv")
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)
    out_dir = CACHE / session_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, missed = [], 0
    for i, r in enumerate(df.itertuples()):
        paths = {t: out_dir / f"{Path(r.frame_file).stem}_{t}.jpg" for t in ("L", "Rm")}
        if not all(p.exists() for p in paths.values()):
            frame = cv2.imread(str(session_dir / "frames" / r.frame_file))
            if frame is None:
                missed += 1; continue
            if mirrored:
                frame = cv2.flip(frame, 1)      # back to true camera orientation
            made = {}
            for tag, src in (("L", frame), ("Rm", cv2.flip(frame, 1))):
                h, w = src.shape[:2]
                res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                 data=cv2.cvtColor(src, cv2.COLOR_BGR2RGB)))
                made[tag] = tight_crop_eye(src, res.face_landmarks[0], h, w)[0] \
                    if res.face_landmarks else None
            if any(v is None for v in made.values()):
                missed += 1; continue
            for tag, p in paths.items():
                cv2.imwrite(str(p), made[tag])
        for tag, p in paths.items():
            rows.append({"path": str(p), "label_loose": int(r.label), "eye": tag,
                         "session": session_dir.name, "frame_file": r.frame_file,
                         "head_pose": r.head_pose})
        if (i + 1) % 1000 == 0:
            print(f"    {i + 1}/{len(df)}", flush=True)
    print(f"  {session_dir.name}: {len(rows)//2} frames, {missed} skipped")
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_frames(model, df):
    """Per-crop probabilities, averaged over the two eyes of each frame."""
    model.eval()
    ps = []
    for x, _ in DataLoader(Crops(df, "label_loose", False), batch_size=64):
        ps.append(torch.softmax(model(x.to(DEV)), 1)[:, 1].cpu())
    d = df.assign(prob=torch.cat(ps).numpy())
    return d.groupby(["session", "frame_file"], as_index=False).agg(
        prob=("prob", "mean"), label=("label_loose", "first"), head_pose=("head_pose", "first"))


def score(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    cut = float(thr[np.argmax(tpr - fpr)])
    pred = (p >= cut).astype(int)
    return {"auc": round(float(roc_auc_score(y, p)), 3),
            "bal_acc": round(float(balanced_accuracy_score(y, pred)), 3),
            "kappa": round(float(cohen_kappa_score(y, pred)), 3), "cutoff": round(cut, 4)}


def main(a):
    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(SCRIPT_DIR / "models" / "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.5))
    df = pd.concat([build_cache(SCRIPT_DIR / s, landmarker) for s in DEFAULT_SESSIONS],
                   ignore_index=True)
    if a.limit:
        keep = df.groupby("session").frame_file.unique().apply(lambda f: set(f[:a.limit]))
        df = df[[ff in keep[s] for s, ff in zip(df.session, df.frame_file)]]

    res = {"base": str(a.base), "note": "leave-one-session-out; one person only, so this "
           "measures session transfer, not transfer to new people", "folds": {}}
    for held in sorted(df.session.unique()):
        tr, te = df[df.session != held], df[df.session == held]
        model = build_model().to(DEV)
        model.load_state_dict(torch.load(a.base, map_location=DEV))

        before = predict_frames(model, te)
        # Only layer4 + fc, like finetune_nitec.py: ~6k frames of one person
        # will overfit a fully unfrozen ResNet.
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(("layer4", "fc"))
        n_pos = tr.label_loose.sum()
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(
            [1.0, (len(tr) - n_pos) / max(n_pos, 1)], dtype=torch.float32).to(DEV))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=a.lr, weight_decay=1e-4)
        loader = DataLoader(Crops(tr, "label_loose", True, blur=False, flip=False),
                            batch_size=a.batch, shuffle=True, num_workers=4,
                            persistent_workers=True, drop_last=True)
        for ep in range(1, a.epochs + 1):
            model.train()
            tot = 0.0
            for x, y in loader:
                opt.zero_grad()
                loss = loss_fn(model(x.to(DEV)), y.to(DEV))
                loss.backward()
                opt.step()
                tot += loss.item()
            print(f"  [{held}] epoch {ep}/{a.epochs} loss {tot / len(loader):.4f}", flush=True)

        after = predict_frames(model, te)
        res["folds"][held] = {"n_frames": int(len(after)), "train_frames": int(len(tr) // 2),
                              "before": score(before.label.values, before.prob.values),
                              "after": score(after.label.values, after.prob.values),
                              "after_by_head_pose": {hp: score(g.label.values, g.prob.values)
                                                     for hp, g in after.groupby("head_pose")}}
        print(f"  [{held}] before {res['folds'][held]['before']}\n"
              f"  [{held}] after  {res['folds'][held]['after']}", flush=True)
        torch.save(model.state_dict(), SCRIPT_DIR / "models" / f"columbia_ft_hold_{held}.pth")

    for k in ("before", "after"):
        res[f"mean_{k}"] = {m: round(float(np.mean([f[k][m] for f in res["folds"].values()])), 3)
                            for m in ("auc", "bal_acc", "kappa")}
    (SCRIPT_DIR / "results" / "columbia_finetune_loso.json").write_text(json.dumps(res, indent=1))
    print("\n" + json.dumps({k: res[k] for k in ("mean_before", "mean_after")}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path,
                   default=SCRIPT_DIR / "models" / "columbia_classifier_loose_noblur_eye2.pth")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--limit", type=int, default=0, help="frames per session, for a quick check")
    main(p.parse_args())
