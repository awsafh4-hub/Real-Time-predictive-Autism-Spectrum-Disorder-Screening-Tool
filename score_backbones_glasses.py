"""
score_backbones_glasses.py - the five Columbia backbones (compare_backbones.py) and the live ResNet-18, scored on the
glasses participants against the hand labels. Lecturer's question: which backbone works best on the real task?

    python score_backbones_glasses.py              # every participant with results/labels_<P>_glasses.csv
    python score_backbones_glasses.py P05 P06

Each model sees exactly what 4_inference.py --mode columbia gives the live model: every frame in order, MediaPipe on
the un-mirrored frame, the left-eye tight crop plus the mirrored right-eye crop, the two probabilities averaged,
smoothed over the last 5 face frames, no face = no contact. Cutoffs are the both-eye ones fitted on the 6 Columbia
validation people (comparison.csv), so nothing is tuned on the glasses data.

Output, in results/backbone_comparison/glasses/:
  <P>.csv           per-frame smoothed probability for every model (reused if present; --redo reruns)
  glasses_table.md  kappa, accuracy, sensitivity, specificity, F1 and AUC per model, per person and pooled
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from columbia_train import build_model
from gaze_common import RollingSmoother, tight_crop_eye

inf = importlib.import_module("4_inference")
HERE = Path(__file__).parent
BB = HERE / "results" / "backbone_comparison"
OUT = BB / "glasses"
ARCHS = {"vgg16_bn": "VGG16 (BN)", "resnet18": "ResNet-18", "resnet50": "ResNet-50",
         "mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNet-B0"}
LIVE = "ResNet-18 (live model, epoch 9)"
BATCH = 32          # frames per GPU call
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models():
    cut = pd.read_csv(BB / "comparison.csv").set_index("model")["cutoff"]
    models = {}
    for arch, name in ARCHS.items():
        m = build_model(arch)
        m.load_state_dict(torch.load(BB / f"columbia_classifier_loose_noblur_eye2_{arch}.pth", map_location="cpu"))
        models[name] = (m.to(DEV).eval(), float(cut[name]))
    live, live_cut = inf.build_columbia()
    models[LIVE] = (live, live_cut)
    return models


def run_video(video, models):
    landmarker = inf.build_face_landmarker()
    cap = cv2.VideoCapture(str(video))
    smooth = {n: RollingSmoother(inf.SMOOTH_WINDOW) for n in models}
    rows, pending = [], []          # pending: (frame, [crops]) waiting for a GPU batch

    def flush():
        crops = [c for _, cs in pending for c in cs]
        if crops:
            x = torch.stack([inf.COLUMBIA_T(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]).to(DEV)
            with torch.no_grad():
                probs = {n: torch.softmax(m(x), 1)[:, 1].cpu().numpy() for n, (m, _) in models.items()}
        i = 0
        for f, cs in pending:
            row = {"frame": f}
            for n in models:
                row[n] = smooth[n].update(float(probs[n][i:i + len(cs)].mean())) if cs else np.nan
            i += len(cs)
            rows.append(row)
        pending.clear()

    f = 0
    while True:
        ok, frame = cap.read()      # every frame, in order: numbers match label_frames.py
        if not ok:
            break
        h, w = frame.shape[:2]      # glasses video is not mirrored: this is 4_inference.py's "clean" frame
        r = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cs = []
        if r.face_landmarks:
            lm = r.face_landmarks[0]
            left, right = tight_crop_eye(frame, lm, h, w)[0], tight_crop_eye(frame, lm, h, w, eye="R")[0]
            cs = [c for c in (left, None if right is None else cv2.flip(right, 1)) if c is not None]
        pending.append((f, cs))
        if len(pending) == BATCH:
            flush()
        f += 1
    flush()
    landmarker.close()
    return pd.DataFrame(rows)


def scores(y, p, cut):
    pred = (np.nan_to_num(p, nan=0.0) >= cut).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    return dict(kappa=cohen_kappa_score(y, pred), accuracy=(tp + tn) / len(y),
                sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1), auc=roc_auc_score(y, np.nan_to_num(p, nan=0.0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="*")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    pids = a.pids or sorted(p.name.split("_")[1] for p in (HERE / "results").glob("labels_P*_glasses.csv"))
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_models()
    per, pooled = [], []
    for p in pids:
        out = OUT / f"{p}.csv"
        if a.redo or not out.exists():
            print(f"{p} ...", flush=True)
            run_video(HERE / "videos" / f"{p}_glasses.mp4", models).to_csv(out, index=False)
        probs = pd.read_csv(out).set_index("frame")
        lab = pd.read_csv(HERE / "results" / f"labels_{p}_glasses.csv")
        d = probs.loc[lab.frame].assign(y=lab.eye_contact.values, pid=p)
        pooled.append(d)
        for n, (_, cut) in models.items():
            per.append(dict(participant=p, model=n, **scores(d.y.values, d[n].values, cut)))
    per = pd.DataFrame(per)
    allp = pd.concat(pooled)
    pool = pd.DataFrame([dict(model=n, **scores(allp.y.values, allp[n].values, cut)) for n, (_, cut) in models.items()])
    kap = per.pivot(index="model", columns="participant", values="kappa").loc[list(models)]
    kap["mean"] = kap.mean(axis=1)
    md = (f"# Columbia backbones on the glasses videos ({', '.join(pids)})\n\n"
          f"Hand-labelled frames: {len(allp)} ({allp.y.mean():.0%} eye contact). Cutoffs fitted on the Columbia "
          "validation people, not on these videos.\n\n## Cohen's kappa per participant\n\n"
          + kap.round(2).to_markdown() + "\n\n## All participants pooled\n\n"
          + pool.set_index("model").round(3).to_markdown() + "\n")
    (OUT / "glasses_table.md").write_text(md, encoding="utf-8")
    per.round(4).to_csv(OUT / "per_participant.csv", index=False)
    print(md)


if __name__ == "__main__":
    main()
