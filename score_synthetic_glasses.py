"""
score_synthetic_glasses.py - the synthetic-only gaze model (models/gaze_model.pth) on the glasses pilot videos,
scored against the hand labels (Research Question 1 on point-of-view footage).

    python score_synthetic_glasses.py              # P01-P04; reuses saved per-frame CSVs
    python score_synthetic_glasses.py P05 P06      # other participants

Runs `4_inference.py --mode trained` (wide crop, the fixed 15 deg rule, no calibration, no tuning) on
videos/<P>_glasses.mp4 and scores it at the frames in results/labels_<P>_glasses.csv: kappa, accuracy, and
ROC-AUC with the model's angle from straight ahead as the score (no cutoff). Report only: it does not feed
run_participant.py's rule or any choice. Output in results/synthetic_glasses/: <P>.csv (per frame) and
metrics.json / metrics.md.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

SCRIPT_DIR = Path(__file__).parent
OUT = SCRIPT_DIR / "results" / "synthetic_glasses"


def per_frame(pid):
    out = OUT / f"{pid}.csv"
    if not out.exists():
        print(f"  trained mode on {pid}_glasses.mp4 ...", flush=True)
        p = subprocess.run([sys.executable, str(SCRIPT_DIR / "4_inference.py"), "--source",
                            str(SCRIPT_DIR / "videos" / f"{pid}_glasses.mp4"), "--mode", "trained",
                            "--model-path", str(SCRIPT_DIR / "models" / "gaze_model.pth"), "--crop", "wide",
                            "--threshold", "15", "--no-window"],
                           cwd=SCRIPT_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        saved = re.search(r"saved -> (.+\.csv)", p.stdout)
        if p.returncode != 0 or not saved:
            sys.exit(f"4_inference.py failed on {pid}:\n{(p.stdout + p.stderr)[-2000:]}")
        os.replace(saved.group(1).strip(), out)
    return pd.read_csv(out)


def score(pid):
    df = per_frame(pid).set_index("frame")
    lab = pd.read_csv(SCRIPT_DIR / "results" / f"labels_{pid}_glasses.csv")
    y, pred = lab.eye_contact.values, df.eye_contact.loc[lab.frame].values
    d = df.loc[lab.frame]
    # 4_inference writes 0/0/0 for a frame with no eye crop; rank it as "away", not as a perfect 0 deg
    no_crop = (d.pitch_deg == 0) & (d.yaw_deg == 0) & (d.deviation_deg == 0)
    s = np.where(no_crop, -1e9, -d.deviation_deg.values)
    return dict(participant=pid, labelled=len(y), labelled_contact=int(y.sum()),
                kappa=round(float(cohen_kappa_score(y, pred)), 2), accuracy=round(float((pred == y).mean()), 2),
                auc=round(float(roc_auc_score(y, s)), 2),
                says_contact_all_frames=round(float(df.eye_contact.mean()), 2),
                median_angle_deg=round(float(df.deviation_deg[df.deviation_deg > 0].median()), 1),
                frames_without_eye_crop=int(no_crop.sum()))


def main(pids):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [score(p) for p in pids]
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    (OUT / "metrics.json").write_text(json.dumps(dict(
        model="models/gaze_model.pth (synthetic UnityEyes only)", rule="eye contact if angle <= 15 deg, no calibration",
        note="report only; not used by the method-choice rule", participants=rows), indent=1), encoding="utf-8")
    (OUT / "metrics.md").write_text(t.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["P01", "P02", "P03", "P04"])
