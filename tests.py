"""
tests.py - automatic checks for the pipeline (the V-Model unit and data tests). Plain asserts, no test framework.

    python tests.py

Each check prints PASS or FAIL with what it found; the exit code is the number of failures.
Test IDs (TCxx) are the ones in the report's test plan (Chapter 6.3.1).

  Unit           look-vector -> angles, angular error, deviation, step parsing, the rule's threshold, kappa table
  TC06 (FR6)     session metrics against a hand count, in 5_metrics.py AND the dashboard's own copy; gaze spread and concentration
  TC05 (FR5/10)  session CSVs: the documented columns, one row per frame, plain comma-separated text
  Integration    every hand-labelled frame exists in its participant's session CSV
  TC11 (NFR1)    data handling: videos named by code only, nothing outside the laptop
"""
import ast
import importlib
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
RESULTS, VIDEOS = SCRIPT_DIR / "results", SCRIPT_DIR / "videos"
PARTICIPANTS = sorted(p.name for p in (RESULTS / "participants").iterdir() if re.fullmatch(r"P\d{2,3}", p.name))
CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


def near(a, b, tol=1e-6):
    return abs(a - b) <= tol


# ── Unit ─────────────────────────────────────────────────────────────────────

@check
def unit_look_vector_to_angles():
    """2_dataset: UnityEyes look vector -> (pitch, yaw); up and right are positive."""
    ds = importlib.import_module("2_dataset")
    assert ds.look_vec_to_angles([0, 0, -1]) == (0.0, 0.0)
    a = math.radians(10)
    p, y = ds.look_vec_to_angles([0, -math.sin(a), -math.cos(a)])
    assert near(p, a) and near(y, 0), (p, y)
    p, y = ds.look_vec_to_angles([math.sin(a), 0, -math.cos(a)])
    assert near(p, 0) and near(y, a), (p, y)


@check
def unit_angular_error():
    """3_train: the angle between two gaze directions, in degrees."""
    import torch
    tr = importlib.import_module("3_train")
    t = torch.tensor([[0.0, 0.0], [0.2, -0.1]])
    assert near(tr.mean_angular_error_deg(t, t), 0, 1e-3)
    assert near(tr.mean_angular_error_deg(torch.tensor([[math.radians(10), 0.0]]), torch.tensor([[0.0, 0.0]])), 10, 1e-3)


@check
def unit_deviation_from_straight_ahead():
    """score_synthetic_val: the 15-degree eye-contact rule's angle."""
    sv = importlib.import_module("score_synthetic_val")
    d = sv.deviation_deg(np.radians([[0, 0], [15, 0], [0, -15]]))
    assert np.allclose(d, [0, 15, 15]), d


@check
def unit_step_times_and_rule():
    """run_participant: the timed calibration script parses as written, and the rule's threshold is 70%."""
    rp = importlib.import_module("run_participant")
    s = rp.parse_steps("standard")
    assert s["eyes"] == [(2.5, 6.5), (45.5, 47.5)] and s["left"] == [(8.0, 11.5)] and s["head"] == [(28.0, 34.5)], s
    assert rp.parse_steps("eyes=0.5-4,30.5-35 left=8-11.5 right=15-17.5")["eyes"] == [(0.5, 4.0), (30.5, 35.0)]
    assert rp.RULE_MIN_NITEC_ON_EYES == 0.70


@check
def unit_one_sided_calibration_axis_is_ignored():
    """4_inference.fit_geometric_calibration: up/down measured in one direction only -> vertical off (12 Nov fix)."""
    inf = importlib.import_module("4_inference")
    rng = np.random.default_rng(0)
    at = lambda ex, ey: np.c_[rng.normal(ex, 0.002, 60), rng.normal(ey, 0.002, 60), np.zeros(60), np.zeros(60)]
    both = dict(CENTER=at(0, 0), LEFT=at(-0.05, 0), RIGHT=at(0.05, 0), UP=at(0, -0.03), DOWN=at(0, 0.03))
    assert inf.fit_geometric_calibration(both, use_head=False)["y"]["valid"]
    one = {**both, "UP": at(0, 0)}        # no real "up" step: UP sits where CENTER is
    cal = inf.fit_geometric_calibration(one, use_head=False)
    assert not cal["y"]["valid"] and cal["x"]["valid"], cal


@check
def unit_kappa_table_uses_frame_numbers():
    """run_participant.kappa_table matches labels by frame number, not by row position."""
    rp = importlib.import_module("run_participant")
    out = pd.DataFrame({"frame": [0, 1, 2, 3, 4, 5], "eye_contact": [1, 1, 0, 0, 1, 0]})
    with tempfile.TemporaryDirectory() as tmp:
        lab = Path(tmp) / "labels.csv"
        pd.DataFrame({"frame": [5, 0, 2, 4], "eye_contact": [0, 1, 0, 1]}).to_csv(lab, index=False)
        table, n = rp.kappa_table({"m": out}, lab)
    assert n == 4 and table.kappa.iloc[0] == 1.0 and table.accuracy.iloc[0] == 1.0, table


# ── TC06: session metrics against a hand count ───────────────────────────────

# 20 frames at 10 fps (t = 0.0 ... 1.9 s), counted by hand with gaps of up to 3 frames bridged:
#   frames 2-6 contact, 7-8 gap (bridged), 9-11 contact, 12-15 gap (4 > 3: bout ends at frame 11) -> bout 0.2-1.1 s
#   frames 16-17 contact, 18 gap (bridged), 19 contact, end of session                             -> bout 1.6-1.9 s
# Session 1.9 s (last timestamp), 2 bouts, 1.2 s of contact: 63.16 bouts/min, 63.16 %, mean bout 0.6 s.
HAND = [0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1]
# A session that ends in a gap: contact on frames 1-3, then 2 away frames. By hand: one bout, 0.1-0.3 s = 0.2 s.
HAND_END_GAP = [0, 1, 1, 1, 0, 0]


def session(seq, fps=10):
    return pd.DataFrame({"frame": range(len(seq)), "timestamp_s": [i / fps for i in range(len(seq))],
                         "eye_contact": seq})


def dashboard_metrics():
    """The dashboard's own copy of the metrics (7_dashboard.py runs Streamlit on import, so lift the functions)."""
    tree = ast.parse((SCRIPT_DIR / "7_dashboard.py").read_text(encoding="utf-8"))
    ns = {"pd": pd, "np": np}
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name in ("detect_bouts", "metrics_from_df", "gaze_spread")]
    exec(compile(ast.Module(body=keep, type_ignores=[]), "7_dashboard.py", "exec"), ns)
    return ns


@check
def tc06_metrics_match_hand_count():
    """5_metrics.compute_metrics against the hand count above."""
    m = importlib.import_module("5_metrics").compute_metrics(session(HAND))
    assert m["n_bouts"] == 2, m
    assert [(round(b["start_s"], 2), round(b["end_s"], 2)) for b in m["bouts"]] == [(0.2, 1.1), (1.6, 1.9)], m["bouts"]
    assert (m["ec_frequency"], m["ec_duration_rate"], m["ec_mean_bout_s"], m["ec_total_s"]) == (63.16, 63.16, 0.6, 1.2), m


@check
def tc06_dashboard_shows_the_same_metrics():
    """7_dashboard.metrics_from_df gives the numbers the dashboard displays for the same session."""
    m = dashboard_metrics()["metrics_from_df"](session(HAND))
    assert (m["N Bouts"], m["EC Frequency"], m["EC Duration Rate"], m["Mean Bout Length"]) == \
        ("2", "63.16 bouts/min", "63.2%", "0.60 s"), m


@check
def tc06_gaze_spread_and_concentration():
    """7_dashboard.gaze_spread against a hand count; the no-face frame (angles 0, 0) is left out."""
    adf = pd.DataFrame({"yaw_deg": [1, 1, 1, 4, 0], "pitch_deg": [1, 1, 1, 1, 0]})
    g = dashboard_metrics()["gaze_spread"](adf)
    # usual point (1, 1); offsets 0, 0, 0, 3 -> 3 of 4 within 2 deg. spread = sd of yaw 1,1,1,4 = 1.5
    assert near(g["concentration"], 75.0) and near(g["spread"], 1.5), g


@check
def tc06_session_ending_in_a_gap():
    """A bout cut off by the end of the session stops at its last contact frame (both copies)."""
    for name, bouts in (("5_metrics", importlib.import_module("5_metrics").detect_bouts(session(HAND_END_GAP))),
                        ("7_dashboard", dashboard_metrics()["detect_bouts"](session(HAND_END_GAP)))):
        got = [(round(b["start_s"], 2), round(b["end_s"], 2)) for b in bouts]
        assert got == [(0.1, 0.3)], f"{name}: {got} (by hand: [(0.1, 0.3)])"


@check
def tc06_blips_are_not_bouts():
    """Contact for 1 frame, then for 3 frames (0.2 s): only the second is a bout (both copies)."""
    seq = [0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
    for name, bouts in (("5_metrics", importlib.import_module("5_metrics").detect_bouts(session(seq))),
                        ("7_dashboard", dashboard_metrics()["detect_bouts"](session(seq)))):
        got = [(round(b["start_s"], 2), round(b["end_s"], 2)) for b in bouts]
        assert got == [(0.6, 0.8)], f"{name}: {got} (by hand: [(0.6, 0.8)])"


# ── TC05: session CSVs readable as a spreadsheet ─────────────────────────────

COLUMNS = ["frame", "timestamp_s", "pitch_deg", "yaw_deg", "deviation_deg", "eye_contact", "prob", "cutoff"]


@check
def tc05_session_csvs():
    """Each participant's session CSV: documented columns first, one row per frame from 0, ASCII comma-separated."""
    for p in PARTICIPANTS:
        path = RESULTS / f"session_{p}_glasses.csv"
        raw = path.read_bytes()
        assert raw.isascii() and not raw.startswith(b"\xef\xbb\xbf"), f"{path.name}: not plain ASCII"
        df = pd.read_csv(path)
        assert list(df.columns[:len(COLUMNS)]) == COLUMNS, f"{path.name}: columns {list(df.columns)}"
        assert (df.frame.values == np.arange(len(df))).all(), f"{path.name}: frames not 0..n-1 in order"
        assert set(df.eye_contact.unique()) <= {0, 1}, f"{path.name}: eye_contact not 0/1"


# ── Integration: hand labels line up with the session CSVs ───────────────────

@check
def integration_labelled_frames_present():
    """Every labelled frame is in that participant's session CSV, and the CSV covers the whole video."""
    import cv2
    for p in PARTICIPANTS:
        lab = pd.read_csv(RESULTS / f"labels_{p}_glasses.csv")
        df = pd.read_csv(RESULTS / f"session_{p}_glasses.csv")
        assert lab.frame.isin(df.frame).all(), f"{p}: labelled frames missing from the session CSV"
        video = VIDEOS / f"{p}_glasses.mp4"
        if not video.exists():   # participant videos are not in the public repo (privacy)
            continue
        n_video = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT))
        assert len(df) == n_video, f"{p}: {len(df)} CSV rows, {n_video} video frames"


# ── TC11: data handling ──────────────────────────────────────────────────────

CODE_NAMES = re.compile(r"(P\d{2,3}_(calib|glasses)|live_\d{8}_\d{6})\.mp4")
OWN_CLIPS = {"glasses_20261022.mp4"}   # the author's own first glasses test (22 Oct), not a participant


@check
def tc11_videos_named_by_code():
    """Videos in videos/ are named by participant code (or live_<time> / OWN_CLIPS for the author's own footage)."""
    bad = [f.name for f in VIDEOS.glob("*.mp4") if not CODE_NAMES.fullmatch(f.name) and f.name not in OWN_CLIPS]
    bad += [str(f.relative_to(VIDEOS)) for d in ("raw_uploads", "raw_20261031") for f in (VIDEOS / d).rglob("*.mp4")
            if not re.search(r"P\d{2,3}", str(f.relative_to(VIDEOS)))]
    assert not bad, f"not named by code: {bad}"


@check
def tc11_data_stays_on_the_laptop():
    """The project folder isn't in a cloud-synced folder, and no script sends data anywhere."""
    here = str(SCRIPT_DIR.resolve()).lower()
    assert not any(s in here for s in ("onedrive", "dropbox", "google drive", "icloud")), here
    send = re.compile(r"\b(requests\.|urlopen|smtplib|ftplib|boto3|\.upload\(|httpx)")
    hits = [f"{f.name}:{i}" for f in SCRIPT_DIR.glob("*.py") if f.name != "tests.py"
            for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1) if send.search(line)]
    assert not hits, f"possible network sends: {hits}"
    # The only network use is downloading MediaPipe's face model (urlretrieve) on first run: nothing is uploaded.


if __name__ == "__main__":
    failed = 0
    for fn in CHECKS:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} passed")
    sys.exit(failed)
