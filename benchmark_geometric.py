"""
Benchmark the geometric gaze estimator against the labelled capture sessions.

Measures how well 4_inference.py's geometric_gaze() separates eye-contact from
non-contact frames on the ground-truth data in results/capture_*/, and compares
it against the legacy eyelid-normalised formula it replaced.

Why this exists
---------------
The original geometric_gaze() normalised the vertical axis by the eyelid gap:

    norm_y = (iris_y - upper_lid_y) / eye_height
    pitch  = -(norm_y - 0.5) * 25.0

Raising the brows lifts the upper lid, adding the same quantity to numerator
and denominator, so the ratio drifts toward 0.5 as the eye opens. pitch
therefore tracked *how open the eye was*, not where it pointed -- and since
calibrate() bakes in the offset from a 4-second window, eye contact only
registered when the subject reproduced that brow posture. The same eye_height
denominator sent pitch past 1000 degrees during blinks.

The current version normalises both axes by eye WIDTH (the inter-corner
distance), which is stable under blinks and brow movement, and averages the
two eyes.

Method
------
  * Every Nth frame of every results/capture_*/ session (default N=4; at 30fps
    consecutive frames are near-duplicates, so this costs nothing).
  * label == -1 ("looking at the screen") is ambiguous and is excluded; only
    labels 0 and 1 are scored.
  * The per-session (pitch, yaw) offset is fitted on the FIRST FIT_N cached
    contact frames of that session and scored on everything else -- the same
    ~4-second look-at-camera window calibrate() gets, held out so the offset
    never sees the frames it is judged on.
  * Score = sqrt((pitch-po)^2 + (yaw-yo)^2); metric = ROC-AUC, which is
    threshold-free and therefore independent of the *25.0 / *40.0 scale
    constants. Accuracy is reported at the best swept threshold.

Usage
-----
    python benchmark_geometric.py                 # cached landmarks if present
    python benchmark_geometric.py --refresh       # re-run MediaPipe
    python benchmark_geometric.py --step 2        # denser subsample
"""

import argparse
import glob
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")

PIPE_DIR = Path(__file__).parent
sys.path.insert(0, str(PIPE_DIR))

RESULTS = PIPE_DIR / "results"
CACHE = RESULTS / "_geometric_landmark_cache.csv"
REPORT = RESULTS / "GEOMETRIC_BENCHMARK.md"

# Offset is fitted on the first FIT_N cached contact frames per session. The
# cache is subsampled, so at --step 4 this is ~120 original frames, i.e. ~4s at
# 30fps -- matching calibrate()'s look-at-camera phase.
FIT_N = 30

IRIS_L = [468, 469, 470, 471, 472]
IRIS_R = [473, 474, 475, 476, 477]
L_IN, L_OUT, L_UP, L_LO = 133, 33, 159, 145
R_IN, R_OUT = 362, 263


# -- Landmark extraction (slow; cached) ---------------------------------------

def extract(step):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(PIPE_DIR / "models" / "face_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1)
    landmarker = vision.FaceLandmarker.create_from_options(opts)

    caps = sorted(glob.glob(str(RESULTS / "capture_*" / "labels.csv")))
    if not caps:
        sys.exit("No labelled captures under results/capture_*/labels.csv")

    rows = []
    for i, lf in enumerate(caps, 1):
        d = Path(lf).parent
        df = pd.read_csv(lf).iloc[::step]
        kept = 0
        for r in df.itertuples():
            fp = d / "frames" / str(r.frame_file)
            img = cv2.imread(str(fp)) if fp.exists() else None
            if img is None:
                continue
            h, w = img.shape[:2]
            res = landmarker.detect(mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            if not res.face_landmarks:
                continue
            lm = res.face_landmarks[0]
            rec = {"session": d.name, "frame_file": r.frame_file,
                   "label": int(r.label), "h": h, "w": w,
                   "head_pose": getattr(r, "head_pose", None)}
            # eyelid landmarks are only needed to reproduce the legacy formula
            for tag, iris, inn, out, up, lo in (
                    ("l", IRIS_L, L_IN, L_OUT, L_UP, L_LO),
                    ("r", IRIS_R, R_IN, R_OUT, None, None)):
                rec[tag + "_iris_x"] = float(np.mean([lm[j].x for j in iris]))
                rec[tag + "_iris_y"] = float(np.mean([lm[j].y for j in iris]))
                rec[tag + "_in_x"], rec[tag + "_in_y"] = lm[inn].x, lm[inn].y
                rec[tag + "_out_x"], rec[tag + "_out_y"] = lm[out].x, lm[out].y
                if up is not None:
                    rec[tag + "_up_y"] = lm[up].y
                    rec[tag + "_lo_y"] = lm[lo].y
            rows.append(rec)
            kept += 1
        print("  [%d/%d] %s: %d frames" % (i, len(caps), d.name, kept), flush=True)

    out = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(CACHE, index=False)
    print("Cached %d frames -> %s\n" % (len(out), CACHE))
    return out


# -- The two formulas ---------------------------------------------------------

def _safe(s, eps=1e-9):
    return s.where(s.abs() > eps, np.nan)


def legacy(d):
    """geometric_gaze() as it was before the eye-width fix (left eye only)."""
    eye_w = (d.l_out_x - d.l_in_x).abs()
    eye_h = (d.l_lo_y - d.l_up_y).abs()
    nx = (d.l_iris_x - d[["l_in_x", "l_out_x"]].min(axis=1)) / _safe(eye_w)
    ny = (d.l_iris_y - d.l_up_y) / _safe(eye_h)
    return -(ny - 0.5) * 25.0, (nx - 0.5) * 40.0


class _P:
    """Stand-in for a MediaPipe NormalizedLandmark: geometric_gaze() only ever
    reads .x / .y, so the cached scalars can be replayed through the real
    function instead of a copy of it that could drift out of sync."""
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x, self.y = x, y


def shipped(d):
    """The real geometric_gaze() imported from 4_inference.py."""
    inf = importlib.import_module("4_inference")
    pitches, yaws = [], []
    for r in d.itertuples():
        lm = [_P(0.0, 0.0) for _ in range(478)]
        for j in IRIS_L:
            lm[j] = _P(r.l_iris_x, r.l_iris_y)
        for j in IRIS_R:
            lm[j] = _P(r.r_iris_x, r.r_iris_y)
        lm[L_IN] = _P(r.l_in_x, r.l_in_y)
        lm[L_OUT] = _P(r.l_out_x, r.l_out_y)
        lm[R_IN] = _P(r.r_in_x, r.r_in_y)
        lm[R_OUT] = _P(r.r_out_x, r.r_out_y)
        p, y = inf.geometric_gaze(lm, r.h, r.w)
        pitches.append(p)
        yaws.append(y)
    return pd.Series(pitches, index=d.index), pd.Series(yaws, index=d.index)


# -- Scoring ------------------------------------------------------------------

def held_out_dev(d, p, y):
    """Offset fitted on the first FIT_N contact frames per session and scored on
    the rest -- mirrors calibrate() without letting it see the test frames."""
    p = pd.Series(np.asarray(p, float), index=d.index)
    y = pd.Series(np.asarray(y, float), index=d.index)
    devs, labs = [], []
    for _, g in d.groupby("session"):
        contact = g.index[g.label == 1]
        if len(contact) < FIT_N + 10:
            continue
        fit = contact[:FIT_N]
        rest = g.index.difference(fit)
        po, yo = np.nanmedian(p[fit]), np.nanmedian(y[fit])
        devs.append(np.sqrt((p[rest].values - po) ** 2 + (y[rest].values - yo) ** 2))
        labs.append(d.label[rest].values)
    if not devs:
        return np.empty(0), np.empty(0)
    return np.concatenate(devs), np.concatenate(labs)


def score(d, p, y):
    dev, lab = held_out_dev(d, p, y)
    m = np.isfinite(dev)
    dev, lab = dev[m], lab[m]
    if len(dev) < 50 or len(np.unique(lab)) < 2:
        return dict(auc=float("nan"), acc=float("nan"),
                    thresh=float("nan"), n=len(lab))
    ths = np.linspace(0.1, 15, 300)
    accs = [accuracy_score(lab, (dev <= t).astype(int)) for t in ths]
    b = int(np.argmax(accs))
    return dict(auc=roc_auc_score(lab, -dev), acc=accs[b],
                thresh=ths[b], n=len(lab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true",
                    help="re-run MediaPipe instead of using cached landmarks")
    ap.add_argument("--step", type=int, default=4,
                    help="use every Nth frame of each capture (default 4)")
    args = ap.parse_args()

    if args.refresh or not CACHE.exists():
        print("Extracting landmarks (takes a few minutes) ...")
        df = extract(args.step)
    else:
        df = pd.read_csv(CACHE)
        print("Using cached landmarks: %s  (%d frames)\n" % (CACHE, len(df)))

    n_all = len(df)
    df = df[df.label.isin([0, 1])].copy()
    df = df.sort_values(["session", "frame_file"]).reset_index(drop=True)
    print("%d scored frames (%d ambiguous label=-1 excluded)  |  "
          "contact=%d away=%d\n"
          % (len(df), n_all - len(df),
             int((df.label == 1).sum()), int((df.label == 0).sum())))

    variants = [("legacy (eyelid-normalised pitch, left eye)", legacy(df)),
                ("shipped (eye-width pitch, both eyes)", shipped(df))]

    lines = ["# Geometric estimator benchmark", "",
             "%d labelled frames from %d capture sessions (every %dth frame; "
             "ambiguous `label=-1` excluded)."
             % (len(df), df.session.nunique(), args.step),
             "",
             "Offset fitted on a held-out ~4s look-at-camera window per session, "
             "the way `calibrate()` does, then scored on the remaining frames.",
             "", "## Overall", "",
             "| formula | ROC-AUC | accuracy | best threshold |",
             "|---|---|---|---|"]

    print("%-44s %7s %7s %8s" % ("formula", "AUC", "acc", "thresh"))
    print("-" * 70)
    for name, (p, y) in variants:
        s = score(df, p, y)
        print("%-44s %7.3f %7.3f %7.2f" % (name, s["auc"], s["acc"], s["thresh"]))
        lines.append("| %s | %.3f | %.3f | %.2f deg |"
                     % (name, s["auc"], s["acc"], s["thresh"]))

    poses = [hp for hp in ("neutral", "tilt_up", "tilt_down",
                           "turn_left", "turn_right")
             if (df.head_pose == hp).sum() > 100]
    if poses:
        lines += ["", "## By head pose (ROC-AUC)", "",
                  "Each row fits its offset within that head pose, which removes "
                  "the pose-induced bias the overall row still carries -- so these "
                  "are higher than the overall figure and are only comparable "
                  "left-to-right, not against the table above.", "",
                  "| head pose | n | legacy | shipped |", "|---|---|---|---|"]
        print("\n%-16s %6s %9s %9s" % ("head pose", "n", "legacy", "shipped"))
        print("-" * 45)
        for hp in poses:
            sub = df[df.head_pose == hp]
            a = score(sub, *legacy(sub))
            b = score(sub, *shipped(sub))
            print("%-16s %6d %9.3f %9.3f" % (hp, len(sub), a["auc"], b["auc"]))
            lines.append("| %s | %d | %.3f | %.3f |"
                         % (hp, len(sub), a["auc"], b["auc"]))

    lines += ["", "## Peak |pitch| (blink robustness)", "",
              "| formula | max \\|pitch\\| |", "|---|---|"]
    print()
    for name, (p, y) in variants:
        mx = np.nanmax(np.abs(np.asarray(p, float)))
        lines.append("| %s | %.1f deg |" % (name, mx))
        print("max |pitch|  %-44s %9.1f" % (name, mx))

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nReport -> %s" % REPORT)


if __name__ == "__main__":
    main()
