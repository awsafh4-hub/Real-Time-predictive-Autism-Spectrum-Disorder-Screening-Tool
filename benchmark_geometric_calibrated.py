"""
Calibrated geometric (the testiris ASD-demo method, ported into 4_inference.py
--mode geometric --calibrate) scored on the same capture frames as
compare_on_captures.py, next to uncalibrated geometric and NITEC zero-shot.

The captures had no dot-calibration step, so one is rebuilt from each session's
first third of rounds -- the screen-grid targets stand in for the dots:
  CENTER  screen_4 (screen centre, like the live centre dot)  -- or camera
  LEFT / RIGHT / UP / DOWN  screen_3 / screen_5 / screen_1 / screen_7
  HEAD    camera frames in every head pose (eyes on the lens, head moving)
and the method is scored on the remaining two thirds. One person only.

Needs results/compare_on_captures_predictions.csv (run compare_on_captures.py).
Usage:  python benchmark_geometric_calibrated.py
"""
import importlib
import json
import math
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from compare_on_captures import score
from finetune_nitec import DEFAULT_SESSIONS

inf = importlib.import_module("4_inference")
CACHE = SCRIPT_DIR / "results" / "_geometric_cal_features.csv"
OUT = SCRIPT_DIR / "results" / "geometric_calibrated_metrics.json"
CAL_TARGETS = {"LEFT": "screen_3", "RIGHT": "screen_5", "UP": "screen_1", "DOWN": "screen_7"}


def features(session_dir: Path, landmarker):
    """(ex, ey, hy, hp) for every frame, ambiguous ones included (calibration may use them)."""
    mirrored = json.loads((session_dir / "session.json").read_text()).get("frames_mirrored", False)
    df = pd.read_csv(session_dir / "labels.csv")
    rows = []
    for r in df.itertuples():
        frame = cv2.imread(str(session_dir / "frames" / r.frame_file))
        if mirrored:
            frame = cv2.flip(frame, 1)    # same orientation as compare_on_captures
        h, w = frame.shape[:2]
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        rows.append(inf.geometric_features(res.face_landmarks[0], h, w, res.facial_transformation_matrixes)
                    if res.face_landmarks else (np.nan,) * 4)
    df[["ex", "ey", "hy", "hp"]] = rows
    df["session"] = session_dir.name
    print(f"  {session_dir.name}: {len(df)} frames", flush=True)
    return df


def pick(frames, target, neutral_first=True):
    g = frames[frames.target == target].dropna(subset=["ex"])
    n = g[g.head_pose == "neutral"]
    return (n if neutral_first and len(n) >= 25 else g)[["ex", "ey", "hy", "hp"]].values


def calibrated_dist(df, centre):
    """Calibrate on the first third of rounds, return the held-out frames with `dist`
    (1.0 = on a calibrated LEFT/RIGHT/UP/DOWN target; inf = no face or head too far)."""
    out = []
    for sess, s in df.groupby("session"):
        cal_part, test = s[s["round"] <= s["round"].max() / 3], s[s["round"] > s["round"].max() / 3].copy()
        samples = {"CENTER": pick(cal_part, centre), **{k: pick(cal_part, t) for k, t in CAL_TARGETS.items()}}
        if len(samples["CENTER"]) < 10:
            print(f"  {sess}: no {centre} frames to calibrate on - skipped")
            continue
        cal = inf.fit_geometric_calibration(samples, pick(cal_part, "camera", neutral_first=False))
        print(f"  {sess} (centre={centre}): " + ("; ".join(cal["warnings"]) or "no warnings"))
        dist = []
        for r in test.itertuples():
            if math.isnan(r.ex):
                dist.append(np.inf); continue
            nx, ny = inf.geometric_gaze_scores(cal, r.ex, r.ey, r.hy, r.hp)
            far = abs(r.hy - cal["c_hy"]) > inf.HEAD_MAX_YAW or abs(r.hp - cal["c_hp"]) > inf.HEAD_MAX_PITCH
            dist.append(np.inf if far else math.hypot(nx, ny))
        test["dist"] = dist
        out.append(test)
    return pd.concat(out)


def main():
    if CACHE.exists():
        df = pd.read_csv(CACHE)
    else:
        landmarker = inf.build_face_landmarker()
        df = pd.concat([features(SCRIPT_DIR / s, landmarker) for s in DEFAULT_SESSIONS], ignore_index=True)
        df.to_csv(CACHE, index=False)
    preds = pd.read_csv(SCRIPT_DIR / "results" / "compare_on_captures_predictions.csv")

    res = {"note": "calibration rebuilt from each session's first third of rounds, scored on the rest; "
                   "AUC + Youden-cutoff kappa like compare_on_captures; one person only"}
    for key, centre in [("screen_centre", "screen_4"), ("camera", "camera")]:
        t = calibrated_dist(df, centre)
        m = t[t.label.isin([0, 1])].merge(preds[["session", "frame_file", "nitec0", "geometric"]],
                                         on=["session", "frame_file"])
        y = m.label.values
        cal_score = -np.where(np.isinf(m.dist), 1e3, m.dist)   # higher = more contact
        fixed = (m.dist <= inf.GEOMETRIC_TOLERANCE_DEFAULT).astype(int)
        res[key] = {
            "n": len(m), "sessions": sorted(m.session.unique()),
            "geometric_uncalibrated": score(y, m.geometric.values),
            "geometric_calibrated": score(y, cal_score),
            "geometric_calibrated_tol0.6": score(y, fixed.values),
            "nitec0": score(y, m.nitec0.values),
            "contact_rate_by_target": (fixed.groupby(m.target.values).mean().round(2)).to_dict(),
        }
        print(f"\nCENTER = {centre}: {len(m)} held-out frames")
        for k in ("geometric_uncalibrated", "geometric_calibrated", "geometric_calibrated_tol0.6", "nitec0"):
            print(f"  {k:30s} AUC {res[key][k]['auc']:.3f}  bal {res[key][k]['bal_acc']:.3f}  kappa {res[key][k]['kappa']:.3f}")
    OUT.write_text(json.dumps(res, indent=1))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
