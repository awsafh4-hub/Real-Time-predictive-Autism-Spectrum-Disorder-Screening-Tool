"""
Step 7 — Streamlit DSS Dashboard.

Review eye-contact sessions recorded with the FYP pipeline.

Usage:
    streamlit run 7_dashboard.py

Features:
  • Analyse a glasses participant: calibration clip + question clips -> run_participant.py
    (calibration check, method chosen by the rule, every method's kappa)
  • Analyse a video with fine-tuned NITEC or the Columbia classifier
    (runs 4_inference.py, so results match the command line exactly),
    optionally watching each frame being processed in its window
  • Live webcam session in 4_inference.py's window, report shown afterwards
  • List of all sessions with metrics and hand-label agreement
  • Eye-contact timeline and metrics for one session
  • Cohen's kappa against hand labels (target 0.8); the labels are made here ("Label frames by hand")
    or with label_frames.py, which give the same frames and the same file
  • Download session CSV
  • Geometric preference test video (demo extra, own section): geopref_eye_check.py's dot check and
    patterns/people video, with % looking at each side. Kept apart from the eye-contact results.

Naming: analysing P03_glasses.mp4 saves results/session_P03_glasses.csv,
and `python label_frames.py P03_glasses.mp4` saves labels_P03_glasses.csv,
so the dashboard pairs them automatically.
"""

import ast
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, cohen_kappa_score

PIPE_DIR = Path(__file__).parent
RESULTS  = PIPE_DIR / "results"
VIDEO_DIRS = [PIPE_DIR, PIPE_DIR / "videos"]
KAPPA_TARGET = 0.8   # NFR2 in Documentation II
# Online (Streamlit Community Cloud mounts the repo under /mount/src; FYP_ONLINE=1 tests it locally): no webcam and no
# windows on the server, so only saved sessions and short uploaded clips, analysed on the CPU.
ONLINE = Path("/mount/src").exists() or os.environ.get("FYP_ONLINE") == "1"
ONLINE_MAX_MB, ONLINE_MAX_S = 50, 60

MODES = {
    "NITEC fine-tuned (recommended)": ["--mode", "nitec", "--nitec-finetune"],
    "Columbia classifier (own model)": ["--mode", "columbia"],
    # MediaPipe iris position, no ML. Uncalibrated on video (no one did the dot calibration).
    "Geometric, uncalibrated (fixed 15° rule, baseline)": ["--mode", "geometric"],
}
# Glasses participants (run_participant.py): its timed calibration script, and the step names in words.
STANDARD_STEPS = ast.literal_eval(re.search(r"^STANDARD_STEPS = (\(.*?\))$",
                                            (PIPE_DIR / "run_participant.py").read_text(encoding="utf-8"),
                                            re.M | re.S).group(1))
STEP_LABELS = {"eyes": "Look at my eyes", "left": "Left shoulder", "right": "Right shoulder",
               "up": "Top of my head", "down": "My chin", "head": "Eyes, moving the head",
               "palm_r": "Right palm", "palm_l": "Left palm"}
METHOD_LABELS = {"calibrated": "Calibrated MediaPipe", "nitec": "NITEC (published weights)",
                 "nitec_ft": "NITEC fine-tuned", "columbia": "Columbia classifier",
                 "geometric_uncal": "Geometric, uncalibrated"}

# Live only: these need the person's own calibration, which a recorded video can't give.
ASD_DEMO = "Geometric, calibrated (ASD demo window)"
EC_CALIB = RESULTS / "eye_contact_calibration.json"
LIVE_MODES = {
    **MODES,
    ASD_DEMO: None,      # live_eye_contact.py, not 4_inference.py
    "Synthetic gaze model (EfficientNet-B0)": ["--mode", "trained", "--crop", "tight",
                                               "--model-path", "models/gaze_model_v3_bnfixed.pth"],
}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FYP Eye-Contact DSS",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-box {
    background: #1e293b; border-radius: 12px;
    padding: 16px 20px; text-align: center;
    border: 1px solid #334155;
  }
  .metric-val  { font-size: 2.2rem; font-weight: 700; color: #38bdf8; }
  .metric-label{ font-size: 0.8rem; color: #94a3b8; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)


# ── Running the pipeline ──────────────────────────────────────────────────────

def run_inference(source: str, stem: str, args, status):
    """Run 4_inference.py on a video path or webcam "0"; save as results/session_<stem>.csv.

    Without --no-window in `args`, 4_inference.py opens its own window showing
    each frame with the face points and the EYE CONTACT / LOOKING AWAY overlay.
    """
    log = Path(tempfile.gettempdir()) / f"fyp_inference_{stem}.log"
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            [sys.executable, str(PIPE_DIR / "4_inference.py"), "--source", source, *args],
            cwd=PIPE_DIR, stdout=fh, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        start = time.time()
        while proc.poll() is None:
            status.text(f"Running … {time.time() - start:.0f} s elapsed")
            time.sleep(1)
    out = log.read_text(encoding="utf-8", errors="replace")
    saved = re.search(r"saved -> (.+\.csv)", out)
    if proc.returncode != 0 or not saved:
        st.error("Analysis failed. Last lines of output:")
        st.code(out[-2000:])
        return None
    final = RESULTS / f"session_{stem}.csv"
    os.replace(saved.group(1).strip(), final)
    status.text(f"Done in {time.time() - start:.0f} s")
    return final


def run_participant(args, status):
    """run_participant.py for one glasses participant; its step lines and a timer update `status` every second."""
    log = Path(tempfile.gettempdir()) / f"fyp_participant_{args[0]}.log"
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(PIPE_DIR / "run_participant.py"), *args],
            cwd=PIPE_DIR, stdout=fh, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        start = time.time()
        while proc.poll() is None:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            shown = [l for l in lines if (l[:1].isdigit() or l.startswith(("  ", "Done")))   # its own output,
                     and "warnings.warn" not in l]                                         # not library noise
            status.code("\n".join(shown[-25:]) + f"\n… {time.time() - start:.0f} s")
            time.sleep(1)
    session = RESULTS / f"session_{args[0]}_glasses.csv"
    if proc.returncode != 0 or not session.exists():
        st.error("The participant run failed. Last lines of output:")
        st.code(log.read_text(encoding="utf-8", errors="replace")[-2000:])
        return None
    return session


def live_video_args(stem, keep):
    """--save-video for a live session, named so the report pairs it with session_<stem>.csv for Grad-CAM."""
    if not keep:
        return []
    (PIPE_DIR / "videos").mkdir(exist_ok=True)
    return ["--save-video", str(PIPE_DIR / "videos" / f"{stem}.mp4")]


def run_asd_demo(stem: str, tolerance: float, seconds: int, status, video_args=()):
    """Run live_eye_contact.py (the testiris demo window); stream its REC lines into `status`."""
    out = RESULTS / f"session_{stem}.csv"
    proc = subprocess.Popen(
        [sys.executable, str(PIPE_DIR / "live_eye_contact.py"), "--out", str(out),
         "--tolerance", str(tolerance), "--seconds", str(seconds), *video_args],
        cwd=PIPE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    log = []
    for line in proc.stdout:
        log.append(line)
        if line.startswith("REC "):
            _, el, n = line.split()
            status.markdown(f"**Recording** - {float(el):.0f} s, {n} frames. "
                            "Press **Esc** in the demo window to stop and save.")
    if proc.wait() != 0 or not out.exists():
        st.error("The live demo failed. Last lines of output:")
        st.code("".join(log)[-2000:])
        return None
    return out


def run_ec_calibration():
    """eye_contact.py's ~45 s fullscreen calibration. True if a new calibration was saved."""
    before = EC_CALIB.stat().st_mtime if EC_CALIB.exists() else 0
    subprocess.run([sys.executable, str(PIPE_DIR / "eye_contact.py"), "--recalibrate", "--max-seconds", "2"],
                   cwd=PIPE_DIR, capture_output=True)
    return EC_CALIB.exists() and EC_CALIB.stat().st_mtime > before


# ── Geometric preference test video (demo extra, kept apart from the eye-contact results) ──
GEOPREF = "Geometric preference test video"
GEOPREF_VIDEO = PIPE_DIR / "videos" / "geopref" / "geopref_stimulus.mp4"
SIDE_ORDER = ["LEFT", "MIDDLE", "RIGHT", "BLINK", "NO FACE", "OFF SCREEN"]


def run_geopref(seconds: int):
    """geopref_eye_check.py (dot check, then the patterns/people video) in its own fullscreen window."""
    proc = subprocess.run([sys.executable, str(PIPE_DIR / "geopref_eye_check.py"), "--seconds", str(seconds)],
                          cwd=PIPE_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    saved = re.search(r"saved -> (.+)", proc.stdout)
    if proc.returncode != 0 or not saved:
        st.error("The test failed. Last lines of output:")
        st.code((proc.stdout + proc.stderr)[-2000:])
        return None
    return Path(saved.group(1).strip())


def geopref_page():
    st.subheader(GEOPREF)
    st.caption("A demo extra, separate from the eye-contact results. Based on the GeoPref test (Pierce et al., 2011; "
               "Conant, 2011): moving patterns on one half of the screen, children doing yoga and dancing on the "
               "other. The calibrated MediaPipe eye tracker decides which half is being looked at. "
               "Adults only, not validated, not a diagnosis.")
    runs = sorted((RESULTS / "geopref").glob("eyecheck_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    left, right = st.columns([3, 2])
    with right:
        if GEOPREF_VIDEO.exists():
            st.video(str(GEOPREF_VIDEO))
            st.caption("The test video: patterns on the left, people on the right (Pexels clips, free licence).")
    with left:
        if not runs:
            st.info("No test run yet. Calibrate, then press **▶ Start test** in the sidebar.")
            return
        picked = st.session_state.get("geopref")
        run = st.selectbox("Saved test", runs, index=runs.index(picked) if picked in runs else 0,
                           format_func=lambda p: p.stem.removeprefix("eyecheck_"))
    df = pd.read_csv(run)
    chk = df[(df.phase == "check") & (df.scored == 1)]
    vid = df[df.phase == "video"]
    on = vid.looking_at.isin(["shapes", "people"])
    pct = lambda x: f"{x:.0%}"
    c = st.columns(4)
    c[0].metric("Dot check", pct((chk.side == chk.target).mean()) if len(chk) else "–")
    c[1].metric("Patterns", pct((vid.looking_at == "shapes").sum() / on.sum()) if on.any() else "–")
    c[2].metric("People", pct((vid.looking_at == "people").sum() / on.sum()) if on.any() else "–")
    c[3].metric("On a side", pct(on.mean()) if len(vid) else "–")
    st.caption("Dot check: how often the tracker named the half the dot was in (the first second of each dot is "
               "not scored). Below about 80%, recalibrate before trusting the video numbers.  \n"
               "Patterns and people are shares of the time spent looking at either side, as in GeoPref; "
               "on a side is how much of the video that was (the rest: middle, blinks, no face).")

    if len(chk):
        st.markdown("**Dot check, what the tracker said**")
        tab = pd.crosstab(chk.target, chk.side, normalize="index")
        st.dataframe(tab.reindex(columns=[s for s in SIDE_ORDER if s in tab.columns])
                     .rename_axis("Dot on").map(pct))
    plot = df.assign(part=df.phase.map({"check": "Dot check", "video": "Video"}))
    st.altair_chart(alt.Chart(plot).mark_tick(thickness=2).encode(
        x=alt.X("timestamp_s:Q", title="Time (s)"),
        y=alt.Y("side:N", title="Tracker said", sort=SIDE_ORDER),
        color=alt.Color("part:N", title=None)), use_container_width=True)
    st.caption("Which half the tracker picked, frame by frame: first the dot check, then the video.  \n"
               "Long runs on one side mean steady tracking; rapid flicking or NO FACE means poor light or position.")
    st.download_button("Download this test's CSV", run.read_bytes(), file_name=run.name, mime="text/csv")


# ── Metrics (mirrors 5_metrics.py) ───────────────────────────────────────────

def detect_bouts(df, gap=3, min_s=0.2):
    contacts = df["eye_contact"].values
    times    = df["timestamp_s"].values
    bouts, in_bout, gap_count, start_s = [], False, 0, 0.0
    for i, (c, t) in enumerate(zip(contacts, times)):
        if c == 1:
            if not in_bout:
                start_s, in_bout = t, True
            gap_count = 0
        else:
            if in_bout:
                gap_count += 1
                if gap_count > gap:
                    bouts.append({"start_s": start_s,
                                  "end_s":  times[i - gap_count],
                                  "duration_s": times[i - gap_count] - start_s})
                    in_bout, gap_count = False, 0
    if in_bout:
        # end at the last contact frame, not the last frame: the session may stop mid-gap
        end_s = times[len(times) - 1 - gap_count]
        bouts.append({"start_s": start_s, "end_s": end_s,
                      "duration_s": end_s - start_s})
    # a blip of a frame or two is not a look at the eyes (rounded: 0.3 - 0.1 is 0.19999 in floating point)
    return [b for b in bouts if round(b["duration_s"], 3) >= min_s]


def metrics_from_df(df):
    dur   = df["timestamp_s"].max()
    bouts = detect_bouts(df)
    ec_s  = sum(b["duration_s"] for b in bouts)
    return {
        "Session Duration": f"{dur:.1f} s",
        "EC Frequency":     f"{len(bouts) / (dur / 60):.2f} bouts/min" if dur else "—",
        "EC Duration Rate": f"{ec_s / dur * 100:.1f}%" if dur else "—",
        "Mean Bout Length": f"{ec_s / len(bouts):.2f} s" if bouts else "0 s",
        "Total EC Time":    f"{ec_s:.1f} s",
        "N Bouts":          str(len(bouts)),
        "_bouts":           bouts,
        "_duration":        dur,
    }


# ── Agreement with hand labels ───────────────────────────────────────────────

def load_session(path: Path):
    """Session CSV as a DataFrame, or None for old/empty files in another format."""
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty or not {"frame", "timestamp_s", "eye_contact"} <= set(df.columns):
        return None
    return df


def matching_labels(session_csv: Path):
    p = RESULTS / f"labels_{session_csv.stem.removeprefix('session_')}.csv"
    return p if p.exists() else None


def matching_video(name: str):
    """The video a session was analysed from (session_<name>.csv <- <name>.mp4), if it is still on disk."""
    for d in VIDEO_DIRS:
        for ext in ("mp4", "avi", "mov", "mkv"):
            if (p := d / f"{name}.{ext}").exists():
                return p
    return None


def run_gradcam(video: Path, n: int, models):
    """Run 6_gradcam.py; returns the saved picture or None (error shown)."""
    proc = subprocess.run(
        [sys.executable, str(PIPE_DIR / "6_gradcam.py"), str(video), "--n", str(n), "--models", *models],
        cwd=PIPE_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    saved = re.search(r"Saved -> (.+\.png)", proc.stdout)
    if proc.returncode != 0 or not saved:
        st.error("Grad-CAM failed. Last lines of output:")
        st.code((proc.stdout + proc.stderr)[-2000:])
        return None
    return Path(saved.group(1).strip())


def agreement(df, labels_csv: Path):
    """Frames labelled by hand, joined to the model's answer for the same frame."""
    labels = pd.read_csv(labels_csv)[["frame", "eye_contact"]]
    return df[["frame", "eye_contact"]].merge(
        labels, on="frame", suffixes=("_model", "_human"))


def kappa_of(merged):
    # kappa is undefined when the hand labels are all one class
    if merged.empty or merged["eye_contact_human"].nunique() < 2:
        return None
    return cohen_kappa_score(merged["eye_contact_human"], merged["eye_contact_model"])


def method_kappas(folder: Path, labels_csv: Path):
    """kappa of every method saved for a glasses participant, worked out now from the files
    (summary.json's copy is only as new as the last run_participant.py run)."""
    out = {}
    for method in METHOD_LABELS:
        d = load_session(folder / f"{method}.csv") if (folder / f"{method}.csv").exists() else None
        k = kappa_of(agreement(d, labels_csv)) if d is not None else None
        if k is not None:
            out[method] = round(k, 2)
    return out


def iris_angles(df, name):
    """The session with yaw_deg/pitch_deg fit to plot, and whether they are real degrees.

    Calibrated sessions (the ones with a `dist` column) save the calibrated scores x40 / x25 in those
    columns, not degrees. A glasses participant has MediaPipe's real iris angles for the same frames in
    its NITEC output, so those are used; otherwise the scores are shown as what they are (calibrated units).
    """
    if "dist" not in df or df["dist"].isna().all():
        return df, True
    real = RESULTS / "participants" / name.removesuffix("_glasses") / "nitec.csv"
    if name.endswith("_glasses") and real.exists():
        r = pd.read_csv(real)
        if len(r) == len(df) and (r["frame"].values == df["frame"].values).all():
            return df.assign(yaw_deg=r["yaw_deg"].values, pitch_deg=r["pitch_deg"].values), True
    return df.assign(yaw_deg=df["yaw_deg"] / 40, pitch_deg=df["pitch_deg"] / 25), False


def gaze_spread(adf, zone_deg=2.0):
    """Gaze variance and gaze concentration (Yu et al., 2024), from iris angles in degrees.

    Spread: how much the gaze wanders, sqrt(var yaw + var pitch), in degrees.
    Concentration: % of frames within zone_deg of the person's usual (median) gaze point.
    zone_deg is a chosen value, like the 0.2 s minimum bout. Descriptive only: never checked against hand labels.
    Frames with no face (angles exactly 0) are left out. Reads saved angles only; no decision or kappa changes.
    """
    f = adf[(adf["pitch_deg"] != 0) | (adf["yaw_deg"] != 0)]
    if len(f) < 2:
        return None
    off = np.hypot(f["yaw_deg"] - f["yaw_deg"].median(), f["pitch_deg"] - f["pitch_deg"].median())
    return {"spread": float(np.sqrt(f["yaw_deg"].var() + f["pitch_deg"].var())),
            "concentration": float((off <= zone_deg).mean() * 100)}


def gaze_boxes(df, name):
    """The two gaze numbers as display text; "—" when the session has no angles in degrees (live ASD demo)."""
    adf, degrees = iris_angles(df, name)
    g = gaze_spread(adf) if degrees else None
    return {"Gaze Spread":        f"{g['spread']:.1f}°" if g else "—",
            "Gaze Concentration": f"{g['concentration']:.0f}%" if g else "—"}


def raw_table(d, name):
    """The last 200 rows for "Raw frame data". A calibrated glasses session also gets the real iris
    angles (iris_angles) as two highlighted columns next to the saved calibrated scores."""
    real, degrees = iris_angles(d, name)
    if real is d or not degrees:
        st.dataframe(d.tail(200), width="stretch")
        return
    d = d.copy()
    at = d.columns.get_loc("yaw_deg") + 1
    d.insert(at, "real_yaw_deg", real["yaw_deg"])
    d.insert(at, "real_pitch_deg", real["pitch_deg"])
    st.warning("**real_pitch_deg** and **real_yaw_deg** (highlighted) are the real iris angles in degrees.  \n"
               "**pitch_deg** and **yaw_deg** in this table are calibrated scores, not degrees; pitch_deg is 0 "
               "when the up/down calibration could not be measured. The decision uses `dist`, `look_up` and "
               "`look_down`, not the angles.")
    st.dataframe(d.tail(200).style.format(precision=3, na_rep="None").set_properties(
        subset=["real_pitch_deg", "real_yaw_deg"], **{"background-color": "rgba(255, 193, 7, 0.30)"}),
        width="stretch")


# ── Hand labelling in the browser (same frames and file as label_frames.py) ──

LABEL_SEED = 0      # label_frames.py's default seed: same seed and number = the same frames


@st.cache_data(show_spinner=False, max_entries=2)
def frames_to_label(video: str, mtime: float, n: int):
    """{frame number: JPEG} for the frames label_frames.py shows for this video and --n.
    Reads every frame in order from 0, never seeking, so the numbers match the session CSV."""
    import cv2
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(random.Random(LABEL_SEED).sample(range(total), min(n, total)))
    frames, idx = {}, 0
    while len(frames) < len(wanted):
        if idx in wanted:
            ok, frame = cap.read()
            if ok:
                scale = 960 / frame.shape[1]
                if scale < 1:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale)
                frames[idx] = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        else:
            ok = cap.grab()
        if not ok:
            break
        idx += 1
    cap.release()
    return frames


def save_labels(name, labels):
    """Write results/labels_<name>.csv (frame, eye_contact), skipped frames left out, like label_frames.py.
    An existing file is copied to results/labels_backup/ first. Returns the number of labels written."""
    rows = [(f, v) for f, v in sorted(labels.items()) if v is not None]
    if not rows:
        return 0
    out = RESULTS / f"labels_{name}.csv"
    if out.exists():
        (RESULTS / "labels_backup").mkdir(exist_ok=True)
        shutil.copy2(out, RESULTS / "labels_backup" / f"{out.stem}_{datetime.now():%Y%m%d_%H%M%S}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "eye_contact"])
        w.writerows(rows)
    return len(rows)


def next_frame():
    """Redraw only the labelling part (fast); the whole page if this is not a fragment rerun."""
    try:
        st.rerun(scope="fragment")
    except st.errors.StreamlitAPIException:
        st.rerun()


@st.fragment
def labelling_ui():
    """One frame at a time; the model's answer and the report are not on the page while this is open."""
    L = st.session_state["labelling"]
    st.subheader(f"Hand labelling — {L['name']}")
    st.caption("Label what you see. The system's answer is hidden until you save, so your labels stay "
               "independent. Keys: E = eye contact (Streamlit keeps C for itself), A = looking away, S = skip (unsure or no face), B = back.")
    with st.spinner("Loading the frames … the whole video is read once"):
        frames = frames_to_label(L["video"], L["mtime"], L["n"])
    order = list(frames)
    i, labels = L["i"], L["labels"]
    done = sum(v is not None for v in labels.values())

    def answer(value):
        labels[order[i]] = value
        L["i"] = i + 1
        next_frame()

    def finish(save):
        n = save_labels(L["name"], labels) if save else 0
        del st.session_state["labelling"]
        if n:
            st.session_state["labels_saved"] = f"Saved {n} hand labels to labels_{L['name']}.csv."
        st.rerun()

    if i < len(order):
        st.progress(i / len(order), text=f"Frame {i + 1} of {len(order)} — labelled so far: {done}")
        st.image(frames[order[i]])
        c = st.columns(4)
        if c[0].button("Eye contact (E)", shortcut="e", type="primary", width="stretch"):
            answer(1)
        if c[1].button("Looking away (A)", shortcut="a", width="stretch"):
            answer(0)
        if c[2].button("Skip (S)", shortcut="s", width="stretch"):
            answer(None)
        if c[3].button("Back (B)", shortcut="b", width="stretch", disabled=i == 0):
            L["i"] = i - 1
            next_frame()
    else:
        st.success(f"All {len(order)} frames seen, {done} labelled.")
        if st.button("Back (B)", shortcut="b"):
            L["i"] = i - 1
            next_frame()
    st.divider()
    c = st.columns(2)
    if c[0].button(f"Save {done} labels and show the report", type="primary", disabled=done == 0, width="stretch"):
        finish(True)
    if c[1].button("Cancel without saving", width="stretch"):
        finish(False)


# ── Charts (styles ported from testiris/demo_dashboard) ──────────────────────

GREEN, RED, BLUE, AMBER = "#22c55e", "#b91c1c", "#38bdf8", "#f59e0b"
CAL_UNITS = "Calibrated units (1 = the calibration's look-away point)"


def ec_timeline(df, bouts, duration):
    """Green = eye contact, red = not (looking away / no face). Built from the same bouts as the metrics."""
    t = df["timestamp_s"].to_numpy()
    inside = np.zeros(len(t), dtype=int)
    for b in bouts:
        inside[(t >= b["start_s"]) & (t <= b["end_s"])] = 1
    chart = (alt.Chart(pd.DataFrame({"time": t, "contact": inside}))
             .mark_area(interpolate="step-after", color=GREEN, opacity=1)
             .encode(x=alt.X("time:Q", title="Time (s)", scale=alt.Scale(domain=[0, duration], nice=False)),
                     y=alt.Y("contact:Q", scale=alt.Scale(domain=[0, 1]), axis=None))
             .properties(height=130).configure_view(fill=RED, strokeWidth=0))
    st.altair_chart(chart, width="stretch")


def prob_chart(df):
    """Model's eye-contact probability per frame, with the cutoff it was judged against."""
    d = df.dropna(subset=["prob"])
    line_ = alt.Chart(d).mark_line(color=BLUE).encode(
        x=alt.X("timestamp_s:Q", title="Time (s)"),
        y=alt.Y("prob:Q", title="Eye-contact probability", scale=alt.Scale(domain=[0, 1])))
    rule = alt.Chart(pd.DataFrame({"y": [float(d["cutoff"].iloc[0])]})).mark_rule(
        color="#ef4444", strokeDash=[6, 4]).encode(y="y:Q")
    st.altair_chart(line_ + rule, width="stretch")


def angle_lines(d, degrees=True):
    long = d.melt(id_vars="timestamp_s", value_vars=["yaw_deg", "pitch_deg"],
                  var_name="series", value_name="value")
    long["series"] = long["series"].map({"yaw_deg": "left / right (yaw)", "pitch_deg": "up / down (pitch)"})
    st.altair_chart(alt.Chart(long).mark_line().encode(
        x=alt.X("timestamp_s:Q", title="Time (s)"),
        y=alt.Y("value:Q", title="Degrees" if degrees else CAL_UNITS, scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(range=[BLUE, AMBER]))), width="stretch")


def away_breakdown(d):
    """Share of looking-away frames by which way the iris angle points (larger of yaw/pitch)."""
    away = d[d["eye_contact"] == 0]
    if away.empty:
        return pd.Series(dtype=float)
    if "direction" in away:      # ASD demo sessions name the direction themselves
        return (away["direction"].fillna("other").value_counts(normalize=True) * 100).round(0)
    side = np.where(away["yaw_deg"].abs() >= away["pitch_deg"].abs(),
                    np.where(away["yaw_deg"] > 0, "right", "left"),
                    np.where(away["pitch_deg"] > 0, "up", "down"))
    return (pd.Series(side).value_counts(normalize=True) * 100).round(0)


def gaze_path(d, degrees=True):
    unit = "°" if degrees else "calibrated units"
    path = d.assign(**{"Eye contact": d["eye_contact"].map({1: "yes", 0: "no"})})
    st.altair_chart(alt.Chart(path).mark_circle(size=18, opacity=0.6).encode(
        x=alt.X("yaw_deg:Q", title=f"left / right ({unit}), right +"),
        y=alt.Y("pitch_deg:Q", title=f"down / up ({unit}), up +"),
        color=alt.Color("Eye contact:N", scale=alt.Scale(domain=["yes", "no"], range=[GREEN, RED])),
        tooltip=["timestamp_s", "yaw_deg", "pitch_deg"]), width="stretch")


# ══ DASHBOARD ════════════════════════════════════════════════════════════════

st.title("👁 FYP Eye-Contact DSS")
st.caption("Decision Support System — Eye-Contact Measurement from PoV Video. "
           "Decision support only, not a diagnosis: results are for the researcher "
           "or clinician to interpret.")

sessions = [p for p in sorted(RESULTS.glob("session_*.csv"),
                              key=lambda p: p.stat().st_mtime, reverse=True)
            if load_session(p) is not None]
if ONLINE:   # each visitor sees the study's participants and their own uploads, never another visitor's
    mine = st.session_state.setdefault("mine", set())
    sessions = [p for p in sessions if re.fullmatch(r"session_P\d{2,3}_glasses", p.stem) or str(p) in mine]
    st.info("**Online demo.** Browse the study's saved sessions (P01–P11), or upload a short clip "
            f"(up to {ONLINE_MAX_S} s, {ONLINE_MAX_MB} MB) for a quick analysis on the server's CPU. "
            "Only upload video of yourself or of people who agreed. Uploads are not kept: they disappear "
            "when the server restarts. The live webcam, glasses-participant and geometric-preference modes "
            "need the desktop version (see the GitHub README).")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Input")
    source = st.radio("Source", ["Open a saved session", "Quick analysis (no calibration)"] if ONLINE else
                      ["Open a saved session", "Analyse a participant (glasses)",
                       "Quick analysis (no calibration)", "Live webcam", GEOPREF])

    if source == "Live webcam":
        mode = st.selectbox("Model", list(LIVE_MODES))
        keep_video = st.checkbox("Save the webcam video (for Grad-CAM)", value=True,
                                 help="Saved as videos/live_<date>_<time>.mp4, so the report's Grad-CAM can show "
                                      "what each model looked at. It films whoever is on camera: delete it from "
                                      "videos/ when you no longer need it.")
        if mode == ASD_DEMO:
            if not EC_CALIB.exists():
                st.warning("Not calibrated yet.")
            tolerance = st.slider("Eye-contact tolerance", 0.30, 0.80, 0.50, 0.05,
                                  help="How far from your calibrated 'looking at the centre' still counts as "
                                       "eye contact. Lower = stricter.")
            if st.button("Calibrate eye contact (about 45 s)",
                         help="Once per person and camera. A fullscreen window opens: look at 5 dots moving only "
                              "your eyes, then keep your eyes on the centre dot while slowly moving your head."):
                with st.spinner("Calibration window is open on your screen - follow the dots ..."):
                    done = run_ec_calibration()
                st.success("Calibration saved.") if done else st.warning("No new calibration was saved (cancelled?).")
            limit = st.slider("Stop automatically after (seconds, 0 = only when I press Esc)", 0, 300, 0)
            st.caption("A window opens with your webcam, the iris points and a live EYE CONTACT / LOOKING AWAY "
                       "bar. Press Esc in that window to stop; the report then appears here.")
            if st.button("▶ Start live demo", type="primary", disabled=not EC_CALIB.exists()):
                status = st.empty()
                status.text("Opening the demo window … (it can take a few seconds)")
                stem = "live_" + datetime.now().strftime("%Y%m%d_%H%M%S")
                saved = run_asd_demo(stem, tolerance, limit, status, live_video_args(stem, keep_video))
                if saved:
                    st.session_state["session"] = saved
                    st.rerun()
        elif "geometric" in LIVE_MODES[mode]:      # uncalibrated: nothing to calibrate
            calibrate = False
        else:
            calibrate = st.checkbox("Calibrate first (look at camera, then away)", value=True,
                                    help="Sets the cutoff for this face and lighting. "
                                         "Used by NITEC and synthetic; Columbia ignores it.")
        if mode != ASD_DEMO:
            st.caption("A window opens with the live webcam and the detection drawn on it. "
                       "Click that window and press Q to stop; the report then appears here. "
                       "If you don't see it, it may be behind the browser.")
            if st.button("▶ Start live webcam", type="primary"):
                status = st.empty()
                stem = "live_" + datetime.now().strftime("%Y%m%d_%H%M%S")
                with st.spinner("Live session running … press Q in the webcam window to stop"):
                    saved = run_inference("0", stem, LIVE_MODES[mode] + (["--calibrate"] if calibrate else [])
                                          + live_video_args(stem, keep_video), status)
                if saved:
                    st.session_state["session"] = saved
                    st.rerun()

    elif source == GEOPREF:
        if not EC_CALIB.exists():
            st.warning("Not calibrated yet.")
        if st.button("Calibrate (about 45 s)",
                     help="Same calibration as the live ASD demo. A fullscreen window opens: look at 5 dots moving "
                          "only your eyes, then keep your eyes on the centre dot while slowly moving your head."):
            with st.spinner("Calibration window is open on your screen - follow the dots ..."):
                done = run_ec_calibration()
            st.success("Calibration saved.") if done else st.warning("No new calibration was saved (cancelled?).")
        geo_secs = st.slider("Video length (seconds)", 20, 120, 60, 10)
        st.caption("A fullscreen window opens: first a dot in the left and right halves (16 s), then the video "
                   "with what the tracker sees drawn on top. Esc stops early; the results then appear here.")
        if st.button("▶ Start test", type="primary", disabled=not (EC_CALIB.exists() and GEOPREF_VIDEO.exists())):
            with st.spinner("The test window is open on your screen ..."):
                saved = run_geopref(geo_secs)
            if saved:
                st.session_state["geopref"] = saved
                st.rerun()

    elif source == "Analyse a participant (glasses)":
        pid = st.text_input("Participant code", placeholder="Type a code, for example P12",
                            help="A code, never a name.").strip().upper()
        valid = re.fullmatch(r"P\d{2,3}", pid) is not None
        # A participant already analysed: show the step times that were used for them, not the standard script.
        used = RESULTS / "participants" / pid / "summary.json"
        used = json.loads(used.read_text()).get("steps") if valid and used.exists() else None
        steps_text = (" ".join(f"{k}=" + ",".join(f"{a:g}-{b:g}" for a, b in v) for k, v in used.items())
                      if isinstance(used, dict) else STANDARD_STEPS)
        calib_up = st.file_uploader("1. Calibration clip", type=["mp4", "avi", "mov", "mkv"],
                                    help="The ~50 s timed calibration clip, straight from the glasses.")
        q_up = st.file_uploader("2. Question clips", type=["mp4", "avi", "mov", "mkv"], accept_multiple_files=True,
                                help="Straight from the glasses. Joined in file-name order "
                                     "(the glasses name files by time).")
        steps = st.text_area("Calibration step times (seconds)", steps_text.replace(" ", "\n"), height=200,
                             key=f"steps_{pid}",
                             help="Pre-filled with the timed calibration script, or with the times already used "
                                  "for this participant. If the calibration check in the "
                                  "report shows a step at the wrong level, correct its times and run again "
                                  "(the clips don't need uploading again).")
        quick = st.checkbox("Quick: only calibrated MediaPipe and NITEC", value=True,
                            help="The two methods the rule picks between. About 3 min for 2.5 min of questions "
                                 "(measured). Untick to also run NITEC fine-tuned, Columbia and uncalibrated "
                                 "geometric (longer; not timed).")
        watch = st.checkbox("Show the processing window", value=False,
                            help="A window shows each frame with its decision: the calibration steps, then "
                                 "calibrated MediaPipe and NITEC on the questions. It redoes the whole analysis, "
                                 "so it takes the full time even for a participant already done. Q closes the "
                                 "window; the analysis carries on.")
        made = {k: PIPE_DIR / "videos" / f"{pid}_{k}.mp4" for k in ("calib", "glasses")}
        # videos/<P>_calib.mp4 and <P>_glasses.mp4 are made BY the analysis. Uploaded as clips they would overwrite
        # that participant's videos and delete its results (this happened to P02 on 4 Nov).
        not_raw = [f.name for f in [calib_up, *(q_up or [])]
                   if f and re.fullmatch(r"P\d{2,3}_(calib|glasses)\.\w+", f.name, re.I)]
        if not_raw:
            st.error(f"{', '.join(not_raw)}: this is a video the system already made, not a raw clip from the "
                     "glasses. Uploading it would overwrite that participant's results. Remove it (the ✕). To see "
                     "a participant already done, use **Open a saved session**; to rerun one, type the code "
                     "with no uploads.")
        if not pid:
            st.caption("Type a participant code above to switch the button on.")
        if pid and not valid:
            st.warning("Use a participant code like P05, never a name.")
        elif valid and not (calib_up or q_up) and all(v.exists() for v in made.values()):
            st.caption(f"Videos for {pid} are already made: running again only applies the step times.")
        if q_up:
            st.caption("Joined in this order: " + " → ".join(sorted(f.name for f in q_up)))
        ready = (valid and not not_raw and bool(calib_up or made["calib"].exists())
                 and bool(q_up or made["glasses"].exists()))
        saved_session = RESULTS / f"session_{pid}_glasses.csv"
        if valid and saved_session.exists() and not (calib_up or q_up):
            st.info(f"{pid} is already analysed. **Demo** replays the processing window and then opens the saved "
                    "results. It changes nothing in `results/`.")
            if st.button("▶ Demo: show processing, keep saved results"):
                with st.spinner("Processing window open (Q closes it) …"):
                    subprocess.run([sys.executable, str(PIPE_DIR / "run_participant.py"), pid, "--demo"],
                                   cwd=PIPE_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace")
                st.session_state["session"] = saved_session
                st.rerun()
        if st.button("▶ Analyse participant", type="primary", disabled=not ready):
            raw = PIPE_DIR / "videos" / "raw_uploads" / pid
            raw.mkdir(parents=True, exist_ok=True)

            def save(f, prefix):
                dest = raw / f"{prefix}_{Path(f.name).name}"
                dest.write_bytes(f.getbuffer())
                return str(dest)
            args = [pid, "--steps", " ".join(steps.split())] + (["--quick"] if quick else []) + (["--show"] if watch else [])
            if calib_up:
                args += ["--calib-clips", save(calib_up, "calib")]
            if q_up:
                args += ["--question-clips", *[save(f, "q") for f in sorted(q_up, key=lambda f: f.name)]]
            status = st.empty()
            with st.spinner("Running run_participant.py …"):
                saved = run_participant(args, status)
            if saved:
                st.session_state["session"] = saved
                st.rerun()
        st.caption("Raw clips are kept in `videos/raw_uploads/`. Delete them when the project is done.")

    elif source == "Quick analysis (no calibration)":
        uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
        if not ONLINE:
            st.caption("Saved into the `videos` folder under its own name, so the report can hand-label "
                       "the same file. Delete it there when the project is done.")
        if uploaded and st.session_state.get("uploaded_id") != uploaded.file_id:
            st.session_state["uploaded_id"] = uploaded.file_id
            # Online: a neutral, unique name, so visitors' files never meet and no one's file name is shown.
            name = (f"upload_{datetime.now():%Y%m%d_%H%M%S_%f}{Path(uploaded.name).suffix.lower()}" if ONLINE
                    else Path(uploaded.name).name)
            dest = PIPE_DIR / "videos" / name
            dest.parent.mkdir(exist_ok=True)
            if ONLINE and uploaded.size > ONLINE_MAX_MB * 1e6:
                st.error(f"That file is {uploaded.size / 1e6:.0f} MB; the online demo takes up to {ONLINE_MAX_MB} MB.")
            else:
                dest.write_bytes(uploaded.getbuffer())
                if ONLINE:
                    import cv2
                    cap = cv2.VideoCapture(str(dest))
                    secs = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
                    cap.release()
                    if secs > ONLINE_MAX_S:
                        dest.unlink()
                        st.error(f"That clip is {secs:.0f} s long; the online demo takes up to {ONLINE_MAX_S} s.")
                        dest = None
                st.session_state["video"] = dest

        if ONLINE:   # only this visitor's own upload
            videos = [st.session_state["video"]] if st.session_state.get("video") else []
        else:
            videos = sorted({v for d in VIDEO_DIRS if d.exists()
                             for ext in ("mp4", "avi", "mov", "mkv") for v in d.glob(f"*.{ext}")})
        if not videos:
            st.info("Upload a video above, or put one in the FYP_Pipeline folder "
                    "(or its `videos` subfolder).")
        else:
            picked = st.session_state.get("video")
            video = st.selectbox("Video", videos, format_func=lambda p: p.name,
                                 index=videos.index(picked) if picked in videos else 0)
            mode  = st.selectbox("Model", list(MODES))
            show = not ONLINE and st.checkbox("Show the processing window", value=True,
                                              help="Watch each frame being analysed, with the detection drawn on it.")
            st.caption("No calibration: the model's default cutoff is used." + (
                       " Calibrating to the person needs the desktop version." if ONLINE else
                       " For a glasses participant, use **Analyse a participant**, which calibrates to the person."))
            if "geometric" in MODES[mode]:
                st.caption("Baseline only. Without calibration it mostly checks the iris is near the "
                           "middle of the eye, so it calls most frames eye contact (88% on the test clip).")
            if st.button("▶ Run eye-contact analysis", type="primary"):
                status = st.empty()
                with st.spinner("Running 4_inference.py … a 5-minute video can take several minutes"):
                    saved = run_inference(str(video), video.stem,
                                          MODES[mode] + ([] if show else ["--no-window"]), status)
                if saved:
                    st.session_state["session"] = saved
                    st.session_state.setdefault("mine", set()).add(str(saved))
                    st.rerun()
    elif sessions:
        default = st.session_state.get("session")
        idx = sessions.index(default) if default in sessions else 0
        st.session_state["session"] = st.selectbox(
            "Session", sessions, index=idx,
            format_func=lambda p: p.stem.removeprefix("session_"))
    else:
        st.warning("No session CSVs in `results/` yet. Analyse a video first.")

    bench = RESULTS / "geometric_calibrated_metrics.json"
    if bench.exists():
        with st.expander("How the methods compare"):
            b = json.loads(bench.read_text())
            rows = [("Geometric, uncalibrated", "geometric_uncalibrated"),
                    ("Geometric, calibrated", "geometric_calibrated"),
                    ("NITEC (published weights)", "nitec0")]
            st.dataframe(pd.DataFrame([{"Method": n, "κ": b["camera"][k]["kappa"], "AUC": b["camera"][k]["auc"]}
                                       for n, k in rows]), hide_index=True)
            st.caption(f"Same {b['camera']['n']} labelled webcam frames (3 capture sessions, one person). "
                       "Calibrating to the person roughly doubles geometric κ, but NITEC is still better "
                       "and needs no calibration, so it is the one used on recorded video. "
                       "From `benchmark_geometric_calibrated.py`.")

# ── Hand labelling: nothing else is shown, so the system's answers stay out of sight ──
if st.session_state.get("labelling"):
    labelling_ui()
    st.stop()

if source == GEOPREF:
    geopref_page()
    st.stop()

# ── One session ───────────────────────────────────────────────────────────────
if st.session_state.get("labels_saved"):
    st.success(st.session_state.pop("labels_saved"))
chosen = st.session_state.get("session")
if chosen and Path(chosen).exists():
    chosen = Path(chosen)
    df   = load_session(chosen)
    name = chosen.stem.removeprefix("session_")
    m    = metrics_from_df(df) | gaze_boxes(df, name)

    st.subheader(f"Session report — {name}")
    summary_json = RESULTS / "participants" / name.removesuffix("_glasses") / "summary.json"
    if summary_json.exists():
        s = json.loads(summary_json.read_text())
        st.info(f"**Method used for {name.removesuffix('_glasses')}: {METHOD_LABELS[s['chosen']]}.**  \n"
                f"NITEC called {s['nitec_contact_on_eyes_step']:.0%} of the 'look at my eyes' calibration step "
                f"eye contact. The rule: {s['rule_min']:.0%} or more → NITEC, otherwise calibrated MediaPipe.")
    display_keys = ["EC Frequency", "EC Duration Rate", "Mean Bout Length", "Total EC Time",
                    "N Bouts", "Session Duration", "Gaze Spread", "Gaze Concentration"]
    for col, key in zip(st.columns(4) + st.columns(4), display_keys):
        with col:
            st.markdown(f"""
            <div class="metric-box">
              <div class="metric-val">{m[key]}</div>
              <div class="metric-label">{key}</div>
            </div>""", unsafe_allow_html=True)

    summary_json = RESULTS / "participants" / name.removesuffix("_glasses") / "summary.json"
    if summary_json.exists():
        s = json.loads(summary_json.read_text())
        st.subheader("Calibration check and method choice")
        left, right = st.columns([3, 2])
        with left:
            if s.get("calibration_check"):
                st.dataframe(pd.DataFrame([{"Calibration step": STEP_LABELS.get(k, k),
                                            "Called eye contact": f"{v:.0%}",
                                            "Should be": "high" if k in ("eyes", "head") else "low"}
                                           for k, v in s["calibration_check"].items()]), hide_index=True)
                st.caption("Shows how often each calibration step was called eye contact.  \n"
                           "We use it to check the calibration worked: a step at the wrong level means its times "
                           "are wrong (top of head and chin often read high, a known limit).")
            if s.get("calibration_warnings"):
                st.caption("Calibration warnings: " + "; ".join(s["calibration_warnings"]))
        with right:
            st.metric("NITEC eye contact on the 'look at my eyes' step", f"{s['nitec_contact_on_eyes_step']:.0%}")
            st.markdown(f"Rule: {s['rule_min']:.0%} or more → NITEC can read this person's eyes, so use it; "
                        f"otherwise calibrated MediaPipe.  \n**This report uses {METHOD_LABELS[s['chosen']]}.**")
            kappas = method_kappas(summary_json.parent, matching_labels(chosen)) if matching_labels(chosen) else {}
            if kappas:
                st.dataframe(pd.DataFrame([{"Method": METHOD_LABELS.get(k, k), "κ vs hand labels": v}
                                           for k, v in kappas.items()]), hide_index=True)
        tl = summary_json.parent / "calib_timeline.png"
        if tl.exists():
            with st.expander("Calibration clip: iris and head movement over time"):
                st.image(str(tl))

    st.markdown("")
    st.subheader("Eye-Contact Timeline")
    st.caption("Shows when the person made eye contact (green) and when they looked away or no face was found (red).  \n"
               "We use it to see the pattern of eye contact across the whole session at a glance.")
    ec_timeline(df, m["_bouts"], m["_duration"])

    if "prob" in df and df["prob"].notna().any():
        st.subheader("Model confidence over time")
        st.caption("Shows how sure the model was on each frame; above the red dashed line counts as eye contact.  \n"
                   "We use it to spot the moments where the model was unsure.")
        prob_chart(df)

    if "dist" in df and df["dist"].notna().any():
        st.subheader("Distance from eye contact over time")
        st.caption("Shows how far the gaze was from this person's own 'looking at you' point; below the red dashed "
                   "line counts as eye contact.  \nWe use it to see how close the near misses were.")
        d = df.dropna(subset=["dist"])
        st.altair_chart(alt.Chart(d).mark_line(color=BLUE).encode(
            x=alt.X("timestamp_s:Q", title="Time (s)"), y=alt.Y("dist:Q", title="Distance from eye contact"))
            + alt.Chart(pd.DataFrame({"y": [float(d["tolerance"].iloc[0])]})).mark_rule(
                color="#ef4444", strokeDash=[6, 4]).encode(y="y:Q"), width="stretch")

    # Frames where no face was found are logged with all angles at exactly 0.
    adf, in_degrees = iris_angles(df, name)     # calibrated sessions don't hold degrees in these columns
    faced = adf[(adf["pitch_deg"] != 0) | (adf["yaw_deg"] != 0)]
    if not faced.empty:
        smooth = st.slider("Smoothing for the angle charts (frames)", 1, 30, 5,
                           help="Display only; the metrics always use the raw numbers.")
        angles = faced.copy()
        angles[["yaw_deg", "pitch_deg"]] = angles[["yaw_deg", "pitch_deg"]].rolling(
            smooth, min_periods=1, center=True).mean()

        breakdown = away_breakdown(faced)
        if len(breakdown):
            st.subheader("Where the gaze went when it was not eye contact")
            st.caption("Shows which way the eyes pointed when it was not eye contact (%, as seen on screen).  \n"
                       "We use it to see where the attention went instead.")
            st.bar_chart(breakdown, horizontal=True)

        st.subheader("Gaze angles over time")
        st.caption("Shows where the eyes pointed over time: left/right and up/down.  \n"
                   "We use it to see when the gaze moved away, and how far.")
        angle_lines(angles, in_degrees)

        st.subheader("Gaze path")
        st.caption("Each dot is one frame: green = eye contact, red = not. The middle is looking straight at the camera.  \n"
                   "We use it to check that the eye-contact frames sit together around the middle.")
        gaze_path(angles, in_degrees)

    with st.expander("What do these numbers mean?"):
        st.markdown(
            "- **EC Frequency**: eye-contact bouts per minute. **EC Duration Rate**: share of the session in eye "
            "contact. **Mean Bout Length**: average length of one bout. Gaps of 3 frames or fewer inside a bout "
            "are ignored, so a blink doesn't split it. Bouts shorter than 0.2 s are not counted, so a one-frame "
            "blip is not a bout.\n"
            "- **Model confidence**: how sure NITEC or the Columbia classifier is that the person is looking at "
            "the camera (0 to 1). Not saved for geometric or synthetic sessions, or for sessions recorded before "
            "this chart was added.\n"
            "- **Gaze angles**: where the iris points, worked out from the face points (MediaPipe). They are an "
            "estimate, not a measured angle, and up/down is less reliable than left/right (eyelids cover the iris). "
            "For NITEC and Columbia they are for context only: the eye-contact decision is the model's.\n"
            "- **Gaze Spread**: how much the gaze wanders during the session (spread of the gaze angles, in "
            "degrees); bigger = more wandering. **Gaze Concentration**: share of frames within 2° of where this "
            "person usually looks; bigger = steadier gaze. Both follow Yu et al. (2024), use only frames with a "
            "face, and are descriptive: they were not checked against hand labels. Shown as — when the session "
            "has no angles in degrees (the live ASD demo saves calibrated units).\n"
            "- **Agreement (κ)**: how often the model agrees with your hand labels, after removing agreement by "
            "luck. 1 = perfect, 0 = no better than chance; the project target is 0.8."
        )

    # ── Agreement with hand labels ────────────────────────────────────────────
    st.subheader("Agreement with hand labels")
    st.caption("Compares the system's answer with your own labels on the same frames.  \n"
               "We use it to measure how far the system can be trusted (target κ 0.8).")
    label_files = sorted(RESULTS.glob("labels_*.csv"))
    if name.startswith("live_") and matching_video(name) is None:
        st.info("This live session didn't save its video, so it can't be hand-labelled. Tick **Save the "
                "webcam video** next time, or record a video and use **Quick analysis (no calibration)**.")
    elif name.startswith("live_") and matching_labels(chosen) is None:
        st.info("No hand labels yet. Open **Label frames by hand** below.")
    elif not label_files:
        st.info("No hand labels yet. Open **Label frames by hand** below.")
    else:
        match = matching_labels(chosen)
        labels_csv = st.selectbox(
            "Hand-label file", label_files,
            index=label_files.index(match) if match else 0,
            format_func=lambda p: p.name)
        if not match:
            st.caption(f"No labels_{name}.csv found; make sure the file you pick is "
                       "from the same video, or the comparison means nothing.")
        merged = agreement(df, labels_csv)
        kappa  = kappa_of(merged)
        if merged.empty:
            st.warning("None of the labelled frame numbers are in this session. "
                       "The labels are probably from a different video.")
        else:
            human, model = merged["eye_contact_human"], merged["eye_contact_model"]
            tp, tn = int(((model == 1) & (human == 1)).sum()), int(((model == 0) & (human == 0)).sum())
            fp, fn = int(((model == 1) & (human == 0)).sum()), int(((model == 0) & (human == 1)).sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Frames compared", len(merged))
            c2.metric("Accuracy", f"{accuracy_score(merged['eye_contact_human'], merged['eye_contact_model']):.1%}")
            c3.metric("Cohen's κ", "—" if kappa is None else f"{kappa:.2f}",
                      None if kappa is None else f"{kappa - KAPPA_TARGET:+.2f} vs {KAPPA_TARGET} target")
            if kappa is None:
                st.warning("κ can't be computed: the hand labels contain only one class. "
                           "The session needs both eye contact and looking away.")
            c4, c5, c6 = st.columns(3)
            c4.metric("Sensitivity", f"{tp / max(tp + fn, 1):.1%}", help="Of the frames you called eye contact, "
                      "the share the system also called eye contact.")
            c5.metric("Specificity", f"{tn / max(tn + fp, 1):.1%}", help="Of the frames you called looking away, "
                      "the share the system also called looking away.")
            c6.metric("F1", f"{2 * tp / max(2 * tp + fp + fn, 1):.1%}", help="One number combining 'catches eye "
                      "contact' and 'is right when it says eye contact'.")
            names = {1: "Eye contact", 0: "Looking away"}
            table = pd.crosstab(merged["eye_contact_human"].map(names),
                                merged["eye_contact_model"].map(names),
                                rownames=["Hand label"], colnames=["Model"])
            st.dataframe(table, width="content")

    label_video = matching_video(name)
    if label_video is not None:
        have = matching_labels(chosen)
        with st.expander("Label frames by hand", expanded=have is None):
            n_labels = st.number_input("How many frames to label", 10, 2000, 100, step=10,
                                       help="Frames are picked at random from the whole video. The same number "
                                            "always gives the same frames (and the same ones as label_frames.py).")
            agreed = True
            if have:
                st.warning(f"`{have.name}` already has {len(pd.read_csv(have))} labels. Saving new labels replaces "
                           "them; a copy of the old file is kept in `results/labels_backup/`.")
                agreed = st.checkbox("Yes, replace the existing labels")
            st.caption("The report is hidden while you label, so you can't see the system's answers. "
                       "It comes back, with the agreement scores, when you save.")
            if st.button("Start labelling", type="primary", disabled=not agreed):
                st.session_state["labelling"] = dict(name=name, video=str(label_video),
                                                     mtime=label_video.stat().st_mtime, n=int(n_labels),
                                                     i=0, labels={})
                st.rerun()

    # ── Grad-CAM viewer ───────────────────────────────────────────────────────
    st.subheader("Grad-CAM: what each model looked at")
    st.caption("Red/yellow shows the part of the picture each model used for its decision (CONTACT or AWAY).  \n"
               "We use it to check the model looks at the eyes, not the background.")
    picture = RESULTS / "gradcam" / f"{name}_gradcam.png"
    video_file = matching_video(name)
    if video_file is None and picture.exists():
        st.caption("Made from the participant's video on the project laptop (the videos themselves are not online).")
    elif video_file is None:
        st.info("Grad-CAM needs the session's video, and none was found "
                f"(looked for `{name}.mp4` in the FYP_Pipeline and `videos` folders). "
                "Live webcam sessions save one when **Save the webcam video** is ticked.")
    else:
        g1, g2 = st.columns([3, 1])
        gc_models = g1.multiselect("Models", ["synthetic", "nitec", "nitec-ft", "columbia"],
                                   default=["synthetic", "nitec", "nitec-ft", "columbia"])
        gc_n = g2.number_input("Frames", 2, 20, 6, step=2,
                               help="Half eye contact, half looking away when hand labels exist.")
        if st.button("Generate Grad-CAM" if not picture.exists() else "Regenerate Grad-CAM",
                     disabled=not gc_models):
            with st.spinner("Running 6_gradcam.py … loading the models takes about 20 s"):
                run_gradcam(video_file, int(gc_n), gc_models)
    if picture.exists():
        st.image(str(picture), caption=f"{picture.name}: one row per frame, one column per model. "
                 "The left column is the frame and, if labelled, the hand label.")

    with st.expander("Raw frame data"):
        mp_csv = summary_json.parent / "calibrated.csv"
        if summary_json.exists() and mp_csv.exists() and s["chosen"] != "calibrated":
            # The rule picked another method: show calibrated MediaPipe's frames as well.
            mp_df = pd.read_csv(mp_csv)
            st.caption(f"Method used for this report: {METHOD_LABELS[s['chosen']]}")
            st.dataframe(df.tail(200), width="stretch")
            st.caption("Calibrated MediaPipe on the same video (not the method used for this report)")
            raw_table(mp_df, name)
            st.download_button("⬇ Download calibrated MediaPipe CSV", data=mp_df.to_csv(index=False).encode(),
                               file_name=f"eyecontact_{name}_calibrated_mediapipe.csv", mime="text/csv")
        else:
            raw_table(df, name)

    st.download_button(
        "⬇ Download session CSV",
        data=df.to_csv(index=False).encode(),
        file_name=f"eyecontact_{name}.csv",
        mime="text/csv",
    )
else:
    st.info("Pick a saved session or analyse a video from the sidebar.")
    st.markdown("""
    ### How a session is processed
    1. Put the recording in the FYP_Pipeline folder, e.g. `P03_glasses.mp4`
    2. Here: **Analyse a participant (glasses)** with the calibration and question clips,
       or **Quick analysis (no calibration)** for any other video
    3. In the session report, open **Label frames by hand** and label as many frames as you choose
    4. The report then shows the metrics and the agreement (κ) with your labels
    """)

# ── All sessions ──────────────────────────────────────────────────────────────
st.divider()
st.subheader("All sessions")
rows = []
for p in sessions:
    d   = load_session(p)
    mm  = metrics_from_df(d)
    lab = matching_labels(p)
    k   = kappa_of(agreement(d, lab)) if lab else None
    sj  = RESULTS / "participants" / p.stem.removeprefix("session_").removesuffix("_glasses") / "summary.json"
    rows.append({
        "Session":     p.stem.removeprefix("session_"),
        "Method used": METHOD_LABELS[json.loads(sj.read_text())["chosen"]] if sj.exists() else "—",
        "Saved":       datetime.fromtimestamp(p.stat().st_mtime).strftime("%d %b %Y %H:%M"),
        "Duration":    mm["Session Duration"],
        "EC rate":     mm["EC Duration Rate"],
        "Bouts":       mm["N Bouts"],
        **gaze_boxes(d, p.stem.removeprefix("session_")),
        "Hand labels": "yes" if lab else "—",
        "κ":           "—" if k is None else f"{k:.2f}",
    })
if rows:
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.caption("No sessions yet.")
