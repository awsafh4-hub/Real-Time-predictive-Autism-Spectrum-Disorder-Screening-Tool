"""
columbia_glasses_loso.py - fine-tune the Columbia classifier on the hand-labelled glasses frames,
leave one person out. Question: can the student's own model work on the glasses if it sees glasses footage?

    python columbia_glasses_loso.py

For each of the 11 people in turn (the "test person"):
  - the other 10 are split into 8 training people and 2 validation people (the next two codes, wrapping round);
  - the live Columbia model is fine-tuned on the 8 (layer4 + fc only, the columbia_finetune_captures.py recipe);
  - the 2 validation people pick the epoch (best AUC) and the cutoff (Youden's J);
  - the test person is then scored once. Nothing about the test person is used before that.

Crops are exactly score_backbones_glasses.py's: MediaPipe on the un-mirrored frame, left-eye tight crop plus the
mirrored right-eye crop, the two probabilities averaged. A labelled frame with no face counts as "no contact".
Only the labelled frames are cropped, so there is NO 5-frame smoothing here (the live mode has it); the
"before" column is the live model scored the same unsmoothed way, so before/after is like for like.

One run, seed 0. Output in results/columbia_glasses_loso/ (crops/, predictions.csv, table.md);
models in models/columbia_glasses_hold_<P>.pth. No existing model or result file is touched.
"""
import copy
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from columbia_train import Crops, build_model
from gaze_common import tight_crop_eye
from score_backbones_glasses import inf, scores

HERE = Path(__file__).parent
OUT = HERE / "results" / "columbia_glasses_loso"
BASE = HERE / "models" / "columbia_classifier_loose_noblur_eye2.pth"
BASE_CUT = json.loads(BASE.with_suffix(".json").read_text())["cutoff_both_eyes"]
EPOCHS, BATCH, LR, SEED = 8, 64, 1e-4, 0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_crops(pid):
    """One row per eye crop of each labelled frame (or one path-less row if no face was found)."""
    man = OUT / "crops" / f"{pid}.csv"
    if man.exists():
        return pd.read_csv(man)
    lab = pd.read_csv(HERE / "results" / f"labels_{pid}_glasses.csv")
    assert lab.frame.is_unique
    want = dict(zip(lab.frame, lab.eye_contact))
    (OUT / "crops" / pid).mkdir(parents=True, exist_ok=True)
    landmarker = inf.build_face_landmarker()
    cap = cv2.VideoCapture(str(HERE / "videos" / f"{pid}_glasses.mp4"))
    rows, f = [], 0
    while f <= max(want):               # every frame in order, never seeking: numbers match label_frames.py
        if f not in want:
            if not cap.grab():
                break
            f += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        r = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        made = {}
        if r.face_landmarks:
            lm = r.face_landmarks[0]
            left, right = tight_crop_eye(frame, lm, h, w)[0], tight_crop_eye(frame, lm, h, w, eye="R")[0]
            made = {k: v for k, v in (("L", left), ("Rm", None if right is None else cv2.flip(right, 1)))
                    if v is not None}
        for tag, crop in made.items():
            p = OUT / "crops" / pid / f"{f:06d}_{tag}.png"
            cv2.imwrite(str(p), crop)
            rows.append(dict(pid=pid, frame=f, y=want[f], eye=tag, path=str(p)))
        if not made:
            rows.append(dict(pid=pid, frame=f, y=want[f], eye="none", path=None))
        f += 1
    landmarker.close()
    df = pd.DataFrame(rows)
    assert df.frame.nunique() == len(want), f"{pid}: video ended before the last labelled frame"
    df.to_csv(man, index=False)
    print(f"{pid}: {df.frame.nunique()} frames, {(df.eye == 'none').sum()} with no face", flush=True)
    return df


@torch.no_grad()
def frame_probs(model, df):
    """One probability per labelled frame: mean over its eye crops; no face = 0."""
    model.eval()
    c = df[df.path.notna()]
    ps = [torch.softmax(model(x.to(DEV)), 1)[:, 1].cpu() for x, _ in DataLoader(Crops(c, "y", False), batch_size=128)]
    c = c.assign(prob=torch.cat(ps).numpy())
    out = df.groupby(["pid", "frame"], as_index=False).y.first()
    return out.merge(c.groupby(["pid", "frame"], as_index=False).prob.mean(), how="left").fillna({"prob": 0.0})


def load_base():
    m = build_model().to(DEV)
    m.load_state_dict(torch.load(BASE, map_location=DEV))
    return m


def main():
    pids = sorted(p.name.split("_")[1] for p in (HERE / "results").glob("labels_P*_glasses.csv"))
    df = pd.concat([build_crops(p) for p in pids], ignore_index=True)
    before = frame_probs(load_base(), df).rename(columns={"prob": "prob_before"})

    preds, folds = [], {}
    for i, held in enumerate(pids):
        val = [pids[(i + 1) % len(pids)], pids[(i + 2) % len(pids)]]
        train = [p for p in pids if p != held and p not in val]
        assert held not in train + val and not set(train) & set(val)
        tr = df[df.pid.isin(train) & df.path.notna()]
        va, te = df[df.pid.isin(val)], df[df.pid == held]

        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = load_base()
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(("layer4", "fc"))
        n_pos = tr.y.sum()
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, (len(tr) - n_pos) / n_pos], dtype=torch.float32).to(DEV))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
        loader = DataLoader(Crops(tr, "y", True, blur=False, flip=False), batch_size=BATCH, shuffle=True, drop_last=True)
        best = (-1, 0, None)
        for ep in range(1, EPOCHS + 1):
            model.train()
            for x, y in loader:
                opt.zero_grad()
                loss_fn(model(x.to(DEV)), y.to(DEV)).backward()
                opt.step()
            v = frame_probs(model, va)
            auc = roc_auc_score(v.y, v.prob)
            if auc > best[0]:
                best = (auc, ep, copy.deepcopy(model.state_dict()))
        model.load_state_dict(best[2])
        v = frame_probs(model, va)
        fpr, tpr, thr = roc_curve(v.y, v.prob)
        cut = float(thr[np.argmax(tpr - fpr)])          # from the 2 validation people only
        t = frame_probs(model, te).assign(cutoff=cut)   # the test person, scored once
        preds.append(t)
        folds[held] = dict(train=train, val=val, best_epoch=best[1], val_auc=round(best[0], 3), cutoff=round(cut, 4))
        torch.save(model.state_dict(), HERE / "models" / f"columbia_glasses_hold_{held}.pth")
        print(f"[{held}] {folds[held]}  test kappa {scores(t.y.values, t.prob.values, cut)['kappa']:.2f}", flush=True)

    d = pd.concat(preds).merge(before)
    d.to_csv(OUT / "predictions.csv", index=False)
    (OUT / "folds.json").write_text(json.dumps(folds, indent=1))

    def table(g):
        b = scores(g.y.values, g.prob_before.values, BASE_CUT)
        a = scores(g.y.values, g.prob.values, g.cutoff.values)
        h = scores(g.y.values, g.prob.values, 0.5)
        return {"n": len(g), "kappa before": b["kappa"], "kappa after": a["kappa"], "kappa after (cutoff 0.5)": h["kappa"],
                "accuracy": a["accuracy"], "sensitivity": a["sensitivity"], "specificity": a["specificity"],
                "f1": a["f1"], "AUC before": b["auc"], "AUC after": a["auc"]}

    per = pd.DataFrame({p: table(g) for p, g in d.groupby("pid")}).T
    per.loc["mean of people"] = per.mean()
    per.loc["all frames pooled"] = table(d)     # each frame judged with its own fold's cutoff
    per["n"] = per["n"].astype(int)
    md = ("# Columbia classifier fine-tuned on the glasses frames, leave one person out\n\n"
          "Each person is scored by a model that never saw them; epoch and cutoff come from 2 other people. "
          "No 5-frame smoothing (labelled frames only). \"before\" = the live Columbia model, cutoff "
          f"{BASE_CUT}, scored the same way.\n\n" + per.round(3).to_markdown() + "\n")
    (OUT / "table.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
