"""
Audit a capture session for shortcuts before anything is trained on it.

Motivation -- a real failure this catches
-----------------------------------------
The first validation capture (results/capture_20260727_113204) looked perfect by
every structural check: interleaved conditions, randomised target order, balanced
classes, a face in all 656 frames, and visibly correct gaze in the eye crops.
It was still unusable. Head yaw averaged -0.266 during "look at the camera"
trials and ~0.00 during every away target, because a subject naturally re-orients
toward whatever they are told to look at. Head pose alone separated the classes,
so a classifier would have learned "head turned = eye contact" -- scoring highly
in-session and failing on any other person.

Nothing in the capture script could have caught that; it needs the recorded
frames. Hence this script. Run it after EVERY session, before training.

Checks
------
1. HEAD-POSE CONFOUND. Mutual separation between the label and head yaw/pitch.
   If head pose predicts the label on its own, the session is contaminated.
2. FACE DETECTION RATE. Frames with no detectable face are unusable.
3. CLASS BALANCE, per session and per head-pose cell.
4. GAZE SANITY. Whether the iris actually moves with the target -- catches a
   subject who stopped following the protocol.

Usage:
    python validate_capture.py results/capture_20260727_113204
    python validate_capture.py results/capture_*            # audit several
"""

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

# Head-pose proxies from face landmarks. Deliberately simple and unitless --
# absolute accuracy does not matter, only whether the value differs between
# classes, which is a comparison within one session and one camera.
L_TRAGION, R_TRAGION, NOSE_TIP, BROW, CHIN = 234, 454, 1, 10, 152

# Absolute floor: below this, head pose carries too little class information to
# be worth exploiting. Set at 0.5 ("medium" effect) rather than the conventional
# 0.8 ("large") because a shortcut does not need to be a strong predictor to be
# preferred -- gradient descent will take a weak-but-easy cue over a
# strong-but-hard one, and head pose is far easier to read than iris offset.
CONFOUND_D = 0.5

# The criterion that actually matters. An absolute threshold alone is the wrong
# test: what makes head pose dangerous is being predictive *relative to the
# real signal*. On results/capture_20260727_113204 head pose scored d = -0.57
# (yaw) and -0.71 (pitch) while the genuine gaze signal scored d = -0.69 -- so
# the nuisance variable was as informative as the thing being measured, and a
# 0.8 absolute threshold passed the session as clean. If head pose reaches this
# fraction of the gaze effect, the label is learnable without looking at the
# eyes at all.
CONFOUND_RATIO = 0.6

# Largest acceptable contact:away ratio within a single head-pose cell. The
# design assigns poses stratified by class, so cells should approach 1:1; 2x
# allows for trials lost to the guard band and early stops without tolerating
# the 6:1 skew that a non-stratified draw produced.
CELL_RATIO = 2.0


def head_proxies(lm):
    left, right, nose = lm[L_TRAGION].x, lm[R_TRAGION].x, lm[NOSE_TIP].x
    yaw = (nose - (left + right) / 2) / max(1e-6, right - left)
    pitch = (lm[NOSE_TIP].y - lm[BROW].y) / max(1e-6, lm[CHIN].y - lm[BROW].y)
    return yaw, pitch


def stratified_d(df, col, stratum="head_pose", min_cell=15):
    """Cohen's d for `col` between classes, computed within each head-pose
    stratum and pooled by cell size.

    Controls for head pose, which the raw iris proxy is sensitive to. Falls back
    to the pooled estimate when the session has no head_pose column (sessions
    captured before the crossing was introduced).
    """
    if stratum not in df.columns:
        return cohens_d(df.loc[df["label"] == 1, col],
                        df.loc[df["label"] == 0, col])
    ds, ws = [], []
    for _, cell in df.groupby(stratum):
        a = cell.loc[cell["label"] == 1, col]
        b = cell.loc[cell["label"] == 0, col]
        if len(a) < min_cell or len(b) < min_cell:
            continue
        d = cohens_d(a, b)
        if not np.isnan(d):
            ds.append(d)
            ws.append(len(a) + len(b))
    if not ds:
        return float("nan")
    return float(np.average(ds, weights=ws))


def cohens_d(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    return float("nan") if pooled == 0 else (a.mean() - b.mean()) / pooled


def analyse(session_dir: Path, landmarker):
    labels_csv = session_dir / "labels.csv"
    if not labels_csv.exists():
        print(f"  ✗ no labels.csv in {session_dir}")
        return None
    df = pd.read_csv(labels_csv)
    frames_dir = session_dir / "frames"

    rows = []
    for _, r in df.iterrows():
        path = frames_dir / r["frame_file"]
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        res = landmarker.detect(mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if not res.face_landmarks:
            rows.append({**r, "face": 0})
            continue
        lm = res.face_landmarks[0]
        yaw, pitch = head_proxies(lm)
        import importlib
        inf = importlib.import_module("4_inference")
        iris_p, iris_y = inf.geometric_gaze(lm, h, w)
        rows.append({**r, "face": 1, "head_yaw": yaw, "head_pitch": pitch,
                     "iris_yaw": iris_y, "iris_pitch": iris_p})

    return pd.DataFrame(rows)


def report(session_dir: Path, g: pd.DataFrame):
    print(f"\n=== {session_dir.name} ===")
    n = len(g)
    face_rate = g["face"].mean()
    print(f"frames {n}   face detected {face_rate:.1%}")
    if face_rate < 0.95:
        print(f"  ⚠  {1 - face_rate:.1%} of frames have no detectable face — "
              f"check framing/lighting.")

    ok = g[g["face"] == 1]
    binary = ok[ok["label"].isin([0, 1])]
    if binary.empty:
        print("  ✗ no binary-labelled frames.")
        return False

    n1 = int((binary["label"] == 1).sum())
    n0 = int((binary["label"] == 0).sum())
    print(f"contact {n1}   away {n0}   ambiguous {int((ok['label'] == -1).sum())}"
          f"   balance {n1 / max(n0, 1):.2f}:1")

    passed = True

    # The gaze signal, measured WITHIN head-pose strata and pooled.
    #
    # A pooled estimate across all poses is invalid once head pose is
    # deliberately varied: the raw iris offset used here is head-pose dependent,
    # so turning the head shifts the iris in the socket for an unchanged gaze
    # target. On results/capture_20260727_124648 that dragged the apparent gaze
    # signal down to d = 0.13 and triggered a spurious "subject not following
    # the targets" warning -- the instrument had been invalidated by the very
    # variation the protocol introduced. Stratifying holds head pose fixed
    # within each cell, which is the condition the proxy is valid under.
    # Both axes. Measuring yaw alone silently under-read
    # results/capture_20260727_125539 as d = 0.27 and nearly flagged a clean
    # session as suspect: its away targets were mostly VERTICAL (ceiling,
    # keyboard, bottom screen row), so the horizontal component barely moved
    # while the vertical one moved enormously -- visible at a glance in the eye
    # crops. Off-screen targets skew vertical by construction, so a
    # yaw-only check is structurally blind to a large part of this protocol.
    d_yaw = stratified_d(binary, "iris_yaw")
    d_pitch = stratified_d(binary, "iris_pitch")
    d_iris = max([abs(d) for d in (d_yaw, d_pitch) if not np.isnan(d)], default=float("nan"))
    budget = d_iris * CONFOUND_RATIO if not np.isnan(d_iris) else CONFOUND_D

    print(f"\nhead-pose confound  (gaze signal is |d| = {abs(d_iris):.2f}, so a "
          f"nuisance variable above")
    print(f"|d| = {max(CONFOUND_D, budget):.2f} is competitive with it and will be "
          f"learned instead):")
    for col in ("head_yaw", "head_pitch"):
        a = binary.loc[binary["label"] == 1, col]
        b = binary.loc[binary["label"] == 0, col]
        d = cohens_d(a, b)
        flag = ""
        if not np.isnan(d) and abs(d) > max(CONFOUND_D, budget):
            flag = f"   ✗ CONFOUNDED ({abs(d) / max(abs(d_iris), 1e-6):.0%} of gaze signal)"
            passed = False
        print(f"  {col:11s} contact {a.mean():+.3f}   away {b.mean():+.3f}   "
              f"Cohen's d {d:+.2f}{flag}")

    if "head_pose" in binary.columns:
        # Cell balance is the design's actual guarantee. If a pose is 6:1 toward
        # one class, head pose is predictive again regardless of what the
        # aggregate means look like -- this is what failed on
        # results/capture_20260727_124648 (tilt_up 402:63, tilt_down 133:266)
        # while the pooled head-yaw means looked almost identical.
        print("\nhead-pose cells (each pose must appear in BOTH classes, "
              f"within {CELL_RATIO:.0f}x):")
        ct = pd.crosstab(binary["head_pose"], binary["label"])
        for lab in (0, 1):
            if lab not in ct.columns:
                ct[lab] = 0
        worst = 1.0
        for pose in ct.index:
            n1, n0 = int(ct.loc[pose, 1]), int(ct.loc[pose, 0])
            ratio = (max(n1, n0) / max(min(n1, n0), 1)) if min(n1, n0) else float("inf")
            worst = max(worst, ratio)
            flag = "   ✗" if ratio > CELL_RATIO else ""
            shown = "inf" if ratio == float("inf") else f"{ratio:.1f}x"
            print(f"  {pose:11s} contact {n1:5d}   away {n0:5d}   {shown:>6}{flag}")
        if worst > CELL_RATIO:
            passed = False
            print(f"  ✗ worst cell imbalance {worst:.1f}x — head pose is "
                  f"predictive again. Run more rounds")
            print(f"    (the assignment is stratified, so this evens out with "
                  f"length) or drop a pose.")

    print("\ngaze sanity, within head-pose strata (iris should move with the target):")
    for col, d in (("iris_yaw", d_yaw), ("iris_pitch", d_pitch)):
        print(f"  {col:11s} contact {binary.loc[binary['label'] == 1, col].mean():+.2f}°  "
              f"away {binary.loc[binary['label'] == 0, col].mean():+.2f}°   "
              f"Cohen's d {d:+.2f}")
    print(f"  strongest axis |d| = {d_iris:.2f}")

    # Weak gaze signal downgrades to MARGINAL rather than failing. iris_yaw is a
    # crude scalar proxy -- an iris-offset ratio from four landmarks -- and once
    # head pose is controlled it under-reads badly, because a CNN over the eye
    # crop can use eyelid shape, corneal reflection and iris ellipticity that
    # this single number throws away. A low value is a reason to check the
    # footage, not proof the session is unlearnable. Confounds and cell
    # imbalance, which ARE measured reliably, remain hard failures.
    weak = not np.isnan(d_iris) and abs(d_iris) < 0.5
    if weak:
        print("  ⚠  weak separation on this proxy. It under-reads once head pose "
              "varies, so this is not")
        print("     disqualifying — but skim a few frames to confirm the targets "
              "were actually followed.")

    if not passed:
        verdict = "❌ FAIL — do not train on this session"
    elif weak:
        verdict = ("⚠️  MARGINAL — no confounds, but verify the subject followed "
                   "the targets before relying on it")
    else:
        verdict = "✅ PASS — usable for training"
    print(f"\n{verdict}")
    return passed


def main(args):
    import importlib
    inf = importlib.import_module("4_inference")
    landmarker = inf.build_face_landmarker()

    results = {}
    for d in args.session_dirs:
        p = Path(d)
        if not p.is_dir():
            print(f"skip {p} (not a directory)")
            continue
        g = analyse(p, landmarker)
        if g is not None and len(g):
            results[p.name] = report(p, g)
    landmarker.close()

    if len(results) > 1:
        print("\n=== summary ===")
        for k, v in results.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dirs", nargs="+", help="results/capture_<ts> directories")
    main(ap.parse_args())
