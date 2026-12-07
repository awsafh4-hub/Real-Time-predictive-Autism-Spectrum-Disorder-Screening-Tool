"""
run_participant.py - one glasses participant, end to end, in one command.

    python run_participant.py P05 --calib-clips <raw calib clip> --question-clips <raw clip> <raw clip> ...
        (first run: makes the videos and a calibration timeline, then asks for the step times)
    python run_participant.py P05 --steps "eyes=0.5-5,30-35 left=6-9 right=11-14 up=15-19 down=20-25 head=36-43 palm_r=44-48"
    python run_participant.py P05 --calib-clips ... --question-clips ... --steps standard --quick
        (calibration recorded to the timed script, P05 onwards; --quick runs only calibrated + NITEC)
    add --show to watch it work: a window with each frame and its decision (implies --redo)

1. Crops (--crop, default x300:1300 y450:1200: faces sit low and centred in the 1600x1200 glasses frame)
   and joins the raw clips into videos/<P>_calib.mp4 and videos/<P>_glasses.mp4. Skipped when no clips are given.
2. Fits the geometric calibration from the calibration video -> results/calibration_<P>.json, and prints how
   much of each step is called eye contact: "eyes" and "head" should be high; shoulders, top of head, chin and
   palms low. If they are not, the step times are wrong. Without --steps it only saves
   results/participants/<P>/calib_timeline.png (iris and head movement over time, always saved) to read the
   times from. "--steps standard" means the timed calibration script (STANDARD_STEPS below).
   Step names: eyes, left, right, up, down, head (up/down/head fall back to eyes if left out);
   any other name (palm_r, ...) is a test step, printed but not fitted.
3. Runs every method (--quick: only calibrated and NITEC) on the questions video -> results/participants/<P>/<method>.csv
4. Picks the method from the calibration video alone (the rule below), copies it to
   results/session_<P>_glasses.csv, which the dashboard, 5_metrics.py and 6_gradcam.py pair with
   results/labels_<P>_glasses.csv, and writes results/participants/<P>/summary.json.
5. If the hand labels exist, prints Cohen's kappa for every method.

Model outputs are reused if present; --redo reruns them (step times alone never need it). Giving new clips
reruns everything for the video they make.
"""
import argparse
import importlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np
import pandas as pd

from gaze_common import RollingSmoother

inf = importlib.import_module("4_inference")   # leading digit: not importable by name

PIPE_DIR = Path(__file__).parent
VIDEOS, RESULTS = PIPE_DIR / "videos", PIPE_DIR / "results"
CROP = "300,450,1000,750"                       # x, y, w, h
TOL = 0.6                                       # calibrated tolerance, as in eye_contact.py
LOOK_UP_MAX, LOOK_DOWN_MAX = 0.35, 0.5          # live_eye_contact.py's eyes up/down rule
# The rule (fixed 1 Nov 2026, before any hand labels): NITEC original (cutoff 0.5) on the "eyes" step of the
# calibration video. It calls >= 70% contact -> it can read this person's eyes -> use it; otherwise use
# calibrated MediaPipe. P01-P04 scored 0 / 0 / 0.90 / 0.94 and the rule picked the better method for all four.
RULE_MIN_NITEC_ON_EYES = 0.70
MODES = {"nitec": ["--mode", "nitec"], "nitec_ft": ["--mode", "nitec", "--nitec-finetune"],
         "columbia": ["--mode", "columbia"], "geometric_uncal": ["--mode", "geometric"]}
# The timed calibration script (from P05): eyes 2-7 s, left shoulder 7-12, right shoulder 12-17, top of head 17-22,
# chin 22-27, eyes while moving the head 27-35, right palm 35-40, left palm 40-45, eyes 45-48. Half a second is
# left out at each change for the eyes to move.
STANDARD_STEPS = ("eyes=2.5-6.5,45.5-47.5 left=8-11.5 right=13-16.5 up=18-21.5 down=23-26.5 head=28-34.5 "
                  "palm_r=36-39.5 palm_l=41-44.5")
FIT_KEYS = {"eyes": "CENTER", "left": "LEFT", "right": "RIGHT", "up": "UP", "down": "DOWN", "head": "HEAD"}
WINDOW = "run_participant - Q closes this window, the analysis carries on"
SHOW = False                                    # --show


def parse_steps(text):
    """'eyes=0.5-5,30-35 left=6-9' -> {'eyes': [(0.5, 5.0), (30.0, 35.0)], 'left': [(6.0, 9.0)]}"""
    steps = {}
    for tok in (STANDARD_STEPS if text.strip() == "standard" else text).split():
        name, ranges = tok.split("=")
        steps[name] = [tuple(float(v) for v in r.split("-")) for r in ranges.split(",")]
    if "eyes" not in steps or "left" not in steps or "right" not in steps:
        sys.exit("--steps needs at least eyes, left and right")
    return steps


def make_video(clips, out, crop):
    """Join raw clips in order, crop, re-encode (no audio)."""
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(c).resolve().as_posix()}'\n" for c in clips))
    vf = [] if crop == "none" else ["-vf", "crop={2}:{3}:{0}:{1}".format(*crop.split(","))]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(lst), *vf, "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                    "-fps_mode", "passthrough", "-an", str(out)], check=True)
    lst.unlink()
    print(f"  {out.name}: {int(cv2.VideoCapture(str(out)).get(cv2.CAP_PROP_FRAME_COUNT))} frames")


def show(img, label, contact, top):
    """--show: one frame as it is processed, with its decision (contact None = grey bar). Drawn on img."""
    global SHOW
    if not SHOW:
        return
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, h - 50), (w, h), (130, 130, 130) if contact is None else (0, 170, 0) if contact
                  else (0, 0, 210), -1)
    cv2.putText(img, label, (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, top, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow(WINDOW, img)
    if not getattr(show, "raised", False):      # in front of the browser, once
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
        show.raised = True
    if cv2.waitKey(1) & 0xFF == ord("q"):
        SHOW = False
        cv2.destroyAllWindows()


def features(video, out, redo, on_frame=None):
    """Every frame -> iris offsets ex/ey, head yaw/pitch hy/hp, MediaPipe look-up/down and blink.
    on_frame(image, row) is called for each frame (--show)."""
    if out.exists() and not redo:
        return pd.read_csv(out)
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(PIPE_DIR / "models" / "face_landmarker.task")),
        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True))
    cap, rows = cv2.VideoCapture(str(video)), []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, im = cap.read()
        if not ok:
            break
        h, w = im.shape[:2]
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
        row = dict(frame=len(rows), t=len(rows) / fps, face=0)
        if r.face_landmarks:
            ex, ey, hy, hp = inf.geometric_features(r.face_landmarks[0], h, w, r.facial_transformation_matrixes)
            bs = {b.category_name: b.score for b in r.face_blendshapes[0]}
            row.update(face=1, ex=ex, ey=ey, hy=hy, hp=hp,
                       lu=(bs["eyeLookUpLeft"] + bs["eyeLookUpRight"]) / 2,
                       ld=(bs["eyeLookDownLeft"] + bs["eyeLookDownRight"]) / 2,
                       blink=(bs["eyeBlinkLeft"] + bs["eyeBlinkRight"]) / 2)
        rows.append(row)
        if on_frame:
            on_frame(im, row)
    lm.close()
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"  {video.name}: face found in {df.face.mean():.0%} of {len(df)} frames"
          + ("  <-- low: check the crop (--crop)" if df.face.mean() < 0.9 else ""))
    return df


def timeline(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = df[df.face == 1]
    fig, ax = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
    for a, cols, title in [(ax[0], ["ex"], "iris left/right (shoulders show as steps)"),
                           (ax[1], ["ey", "lu", "ld"], "iris up/down, MediaPipe look-up (lu) / look-down (ld)"),
                           (ax[2], ["hy", "hp"], "head yaw / pitch, degrees (head-move step)")]:
        for c in cols:
            a.plot(f.t, f[c].rolling(5, min_periods=1).median(), label=c, lw=1)
        a.set_title(title, fontsize=9, loc="left")
        a.legend(fontsize=8, loc="upper right")
        a.grid(alpha=0.3)
    ax[2].set_xlabel("seconds")
    ax[2].set_xticks(np.arange(0, f.t.max() + 1, 2))
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def segment(df, ranges):
    return pd.concat([df[(df.t >= a) & (df.t < b)] for a, b in ranges])


def fit_calibration(cf, steps):
    ok = cf[(cf.face == 1) & (cf.blink < 0.4)]
    xy = lambda name: segment(ok, steps.get(name, steps["eyes"]))[["ex", "ey", "hy", "hp"]].values
    samples = {FIT_KEYS[k]: xy(k) for k in ("eyes", "left", "right", "up", "down")}
    return inf.fit_geometric_calibration(samples, head=np.vstack([xy("head"), samples["CENTER"]]))


def calibrated_decider(cal, fps):
    """A function: one frame's features (in order) -> its row. Same decision and CSV columns as
    live_eye_contact.py: calibrated distance <= TOL, head within range, not looking up/down by MediaPipe's
    blendshapes."""
    sx, sy = RollingSmoother(inf.SMOOTH_WINDOW), RollingSmoother(inf.SMOOTH_WINDOW)

    def decide(r):
        row = dict(frame=r.frame, timestamp_s=round(r.frame / fps, 3), pitch_deg=0.0, yaw_deg=0.0,
                   deviation_deg=0.0, eye_contact=0, prob="", cutoff="", direction="NO FACE", dist="",
                   tolerance=TOL, look_up=0.0, look_down=0.0)
        if r.face:
            nx, ny = inf.geometric_gaze_scores(cal, r.ex, r.ey, r.hy, r.hp)
            nx, ny = sx.update(nx), sy.update(ny)
            d = math.hypot(nx, ny)
            if abs(r.hy - cal["c_hy"]) > inf.HEAD_MAX_YAW or abs(r.hp - cal["c_hp"]) > inf.HEAD_MAX_PITCH:
                direction = "HEAD TURNED"
            elif r.lu > LOOK_UP_MAX:
                direction = "UP"
            elif r.ld > LOOK_DOWN_MAX:
                direction = "DOWN"
            elif d > TOL:
                direction = ("RIGHT" if nx > 0 else "LEFT") if abs(nx) >= abs(ny) else ("DOWN" if ny > 0 else "UP")
            else:
                direction = ""
            row.update(pitch_deg=round(-ny * 25, 2), yaw_deg=round(nx * 40, 2),
                       deviation_deg=round(math.hypot(ny * 25, nx * 40), 2), eye_contact=int(direction == ""),
                       direction=direction, dist=round(d, 3), look_up=round(r.lu, 3), look_down=round(r.ld, 3))
        return row
    return decide


def calibrated_session(df, cal, fps):
    return pd.DataFrame(map(calibrated_decider(cal, fps), df.itertuples()))


def run_model(video, mode, out, redo):
    """4_inference.py on a video, one at a time (its output names are timestamped to the second)."""
    if out.exists() and not redo:
        return pd.read_csv(out)
    print(f"  {mode} on {video.name} ...", flush=True)
    p = subprocess.run([sys.executable, str(PIPE_DIR / "4_inference.py"), "--source", str(video), "--no-window",
                        *MODES[mode]], cwd=PIPE_DIR, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    saved = re.search(r"saved -> (.+\.csv)", p.stdout)
    if p.returncode != 0 or not saved:
        sys.exit(f"4_inference.py failed ({mode}):\n{(p.stdout + p.stderr)[-2000:]}")
    os.replace(saved.group(1).strip(), out)
    return pd.read_csv(out)


NITEC_BATCH = 16    # frames per GPU call: face detection 31 -> 8 ms a frame against one frame at a time


def nitec_session(video, out, redo, ranges=None):
    """NITEC original (cutoff 0.5) as 4_inference.py --mode nitec computes it: mirrored frames, the first RetinaFace
    face scoring >= 0.7, probability smoothed over the last 5 face frames, MediaPipe iris angles in the pitch/yaw
    columns. The difference is that the frames go to the GPU NITEC_BATCH at a time.
    ranges: only frames inside these (start, end) seconds, each started 1 s early so the smoothing is warmed up."""
    if out.exists() and not redo:
        return pd.read_csv(out)
    import torch
    from nitec import NITEC_Classifier
    # cuDNN spends 20-30 s setting up each new input shape (batch size, faces per batch) on this laptop's GPU;
    # without it a batch of 16 still takes ~0.16 s. Only this process: the other methods run in 4_inference.py.
    torch.backends.cudnn.enabled = False
    print(f"  nitec on {video.name} ...", flush=True)
    clf = NITEC_Classifier(weights=inf.NITEC_PATH,
                           device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    landmarker = inf.build_face_landmarker()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    smoother, rows, batch = RollingSmoother(inf.SMOOTH_WINDOW), [], []

    def run(batch):
        frames = [f for _, f in batch]
        with torch.no_grad():
            faces = clf.detector(frames)
            crops, boxes = [], []
            for f, found in zip(frames, faces):      # NITEC_Classifier.predict()'s crop of its first good face
                box = next((b for b, _, score in found if score >= 0.7), None)
                boxes.append(box)
                if box is not None:
                    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
                    crops.append(cv2.resize(cv2.cvtColor(f[y0:int(box[3]), x0:int(box[2])], cv2.COLOR_BGR2RGB),
                                            (224, 224)))
                else:
                    crops.append(None)
            have = [c for c in crops if c is not None]
            probs = iter(clf.process_frame(np.stack(have)) if have else [])
        for (idx, f), crop, box in zip(batch, crops, boxes):
            h, w = f.shape[:2]
            r = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            pitch = yaw = dev = 0.0
            if r.face_landmarks:
                pitch, yaw = inf.geometric_gaze(r.face_landmarks[0], h, w)
                dev = math.hypot(pitch, yaw)
            prob = None if crop is None else smoother.update(float(next(probs)))
            rows.append(dict(frame=idx, timestamp_s=round(idx / fps, 3), pitch_deg=round(pitch, 2),
                             yaw_deg=round(yaw, 2), deviation_deg=round(dev, 2),
                             eye_contact=int(prob is not None and prob >= 0.5),
                             prob="" if prob is None else round(prob, 4), cutoff=0.5))
            if SHOW:
                if box is not None:
                    cv2.rectangle(f, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)
                show(f, "NO FACE" if prob is None else "EYE CONTACT" if prob >= 0.5 else "LOOKING AWAY",
                     None if prob is None else prob >= 0.5,
                     f"NITEC  {video.name}  {idx / fps:.1f} s" + ("" if prob is None else f"  p={prob:.2f}"))

    idx = 0
    while True:
        ok, f = cap.read()                           # every frame, in order: frame numbers match the labels
        if not ok:
            break
        if ranges is None or any(a - 1 <= idx / fps < b for a, b in ranges):
            batch.append((idx, cv2.flip(f, 1)))      # 4_inference.py mirrors every frame
            if len(batch) == NITEC_BATCH:
                run(batch)
                batch = []
        idx += 1
    if batch:
        run(batch)
    landmarker.close()
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


def kappa_table(outputs, labels):
    from sklearn.metrics import cohen_kappa_score
    lab = pd.read_csv(labels)
    rows = []
    for name, df in outputs.items():
        pred = df.set_index("frame").loc[lab.frame, "eye_contact"].astype(int).values
        rows.append(dict(method=name, kappa=round(cohen_kappa_score(lab.eye_contact, pred), 2),
                         accuracy=round((pred == lab.eye_contact.values).mean(), 2)))
    return pd.DataFrame(rows), len(lab)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pid", help="participant code, e.g. P05 (never a name)")
    ap.add_argument("--calib-clips", nargs="+", help="raw glasses clip(s) of the calibration, in order")
    ap.add_argument("--question-clips", nargs="+", help="raw glasses clips of the questions, in order")
    ap.add_argument("--crop", default=CROP, help=f"x,y,w,h for the raw clips (default {CROP}) or 'none'")
    ap.add_argument("--steps", help='calibration step times in seconds, e.g. "eyes=0.5-5 left=6-9 right=11-14 ..."')
    ap.add_argument("--out-dir", type=Path, default=RESULTS,
                    help="where results go (default results/; a test run can point elsewhere)")
    ap.add_argument("--redo", action="store_true", help="rerun face tracking and models even if saved")
    ap.add_argument("--quick", action="store_true", help="only calibrated MediaPipe and NITEC (what the rule picks "
                    "between), not NITEC fine-tuned, Columbia and uncalibrated geometric")
    ap.add_argument("--show", action="store_true", help="watch it work: a window with each frame and its "
                    "decision (calibration steps, calibrated MediaPipe, NITEC). Implies --redo")
    ap.add_argument("--demo", action="store_true", help="show the processing window on the saved videos and "
                    "write NOTHING into results/ (saved metrics stay as they are)")
    a = ap.parse_args()
    global SHOW
    if a.demo:                       # everything goes to a throw-away folder; saved results are never touched
        import tempfile
        a.show, a.redo, a.out_dir = True, True, Path(tempfile.mkdtemp(prefix="demo_"))
        a.calib_clips = a.question_clips = None
        if not a.steps:
            saved = RESULTS / "participants" / a.pid / "summary.json"
            if saved.exists():
                a.steps = " ".join(f"{k}=" + ",".join(f"{s:g}-{e:g}" for s, e in v)
                                   for k, v in json.load(open(saved))["steps"].items())
    SHOW = a.show
    a.redo = a.redo or a.show       # saved outputs would leave nothing to watch
    steps = parse_steps(a.steps) if a.steps else None

    calib_video, q_video = VIDEOS / f"{a.pid}_calib.mp4", VIDEOS / f"{a.pid}_glasses.mp4"
    work = a.out_dir / "participants" / a.pid
    work.mkdir(parents=True, exist_ok=True)

    if a.calib_clips or a.question_clips:
        print("1. Making the videos")
        if a.calib_clips:
            make_video(a.calib_clips, calib_video, a.crop)
        if a.question_clips:
            make_video(a.question_clips, q_video, a.crop)
    for v in (calib_video, q_video):
        if not v.exists():
            sys.exit(f"Missing {v}: give the raw clips with --calib-clips / --question-clips")

    print("2. Calibration")
    redo_calib, redo_q = a.redo or bool(a.calib_clips), a.redo or bool(a.question_clips)

    def calib_frame(im, row):
        step = next((k for k, rs in (steps or {}).items() for s, e in rs if s <= row["t"] < e), "between steps")
        show(im, f"step: {step}", None, f"Calibration  {calib_video.name}  {row['t']:.1f} s  "
             f"MediaPipe face: {'yes' if row['face'] else 'no'}")
    cf = features(calib_video, work / "calib_features.csv", redo_calib, calib_frame if a.show else None)
    timeline(cf, work / "calib_timeline.png")
    if not steps:
        sys.exit(f"\nNow give the step times. Watch {calib_video.name} (and/or look at {work / 'calib_timeline.png'})\n"
                 f"and note when each instruction is being followed, leaving out the second or so of moving between steps:\n"
                 f'  python run_participant.py {a.pid} --steps "eyes=0.5-5 left=6-9 right=11-14 up=15-19 down=20-25 head=33-38 palm_r=40-44"')
    cal = fit_calibration(cf, steps)
    fps = cv2.VideoCapture(str(calib_video)).get(cv2.CAP_PROP_FPS)
    check = calibrated_session(cf, cal, fps).assign(t=cf.t)
    print("   warnings:", "; ".join(cal["warnings"]) or "none")
    print("   share of each step called EYE CONTACT (eyes/head should be high, the rest low):")
    step_contact = {}
    for name, ranges in steps.items():
        step_contact[name] = round(float(segment(check, ranges).eye_contact.mean()), 3)
        print(f"     {name:8s} {step_contact[name]:5.0%}   {ranges}")
    cal.update(segments_s=steps, source=calib_video.name, tolerance=TOL)
    json.dump(cal, open(a.out_dir / f"calibration_{a.pid}.json", "w"), indent=1)

    print("3. Methods on the questions video")
    if a.question_clips:            # outputs of a --quick run's skipped methods would be from the old video
        for mode in MODES:
            (work / f"{mode}.csv").unlink(missing_ok=True)
    q_fps = cv2.VideoCapture(str(q_video)).get(cv2.CAP_PROP_FPS)
    decide = calibrated_decider(cal, q_fps)

    def q_frame(im, row):                       # the same decision calibrated_session makes below
        r = decide(SimpleNamespace(**row))
        show(im, "EYE CONTACT" if r["eye_contact"] else r["direction"] if r["direction"] == "NO FACE"
             else f"LOOKING AWAY - {r['direction']}", None if r["direction"] == "NO FACE" else bool(r["eye_contact"]),
             f"Calibrated MediaPipe  {q_video.name}  {row['t']:.1f} s")
    qf = features(q_video, work / "questions_features.csv", redo_q, q_frame if a.show else None)
    if a.demo:
        cv2.destroyAllWindows()
        print("Demo finished. Nothing in results/ was changed.")
        return
    outputs = {"calibrated": calibrated_session(qf, cal, q_fps)}
    outputs["calibrated"].to_csv(work / "calibrated.csv", index=False)
    for mode in (["nitec"] if a.quick else MODES):
        outputs[mode] = (nitec_session(q_video, work / "nitec.csv", redo_q) if mode == "nitec"
                         else run_model(q_video, mode, work / f"{mode}.csv", redo_q))

    print("4. Choosing the method from the calibration video")
    # Only the eyes step, which is all the rule reads; always redone, since it depends on the step times
    nitec_cal = nitec_session(calib_video, work / "calib_nitec.csv", True, ranges=steps["eyes"])
    on_eyes = float(segment(nitec_cal.assign(t=nitec_cal.timestamp_s), steps["eyes"]).eye_contact.mean())
    chosen = "nitec" if on_eyes >= RULE_MIN_NITEC_ON_EYES else "calibrated"
    print(f"   NITEC calls {on_eyes:.0%} of the eyes step contact (rule: >= {RULE_MIN_NITEC_ON_EYES:.0%} -> NITEC)"
          f"  ->  using {chosen}")
    session = a.out_dir / f"session_{a.pid}_glasses.csv"
    outputs[chosen].to_csv(session, index=False)
    summary = dict(participant=a.pid, nitec_contact_on_eyes_step=round(on_eyes, 3),
                   rule_min=RULE_MIN_NITEC_ON_EYES, chosen=chosen, session_csv=session.name,
                   steps=steps, calibration_check=step_contact, calibration_warnings=cal["warnings"],
                   contact_share={k: round(float(v.eye_contact.mean()), 3) for k, v in outputs.items()})

    labels = RESULTS / f"labels_{a.pid}_glasses.csv"
    if labels.exists():
        table, n = kappa_table(outputs, labels)
        print(f"5. Against your {n} hand labels:\n{table.to_string(index=False)}")
        summary["kappa"] = dict(zip(table.method, table.kappa))
    else:
        print(f"5. No hand labels yet: python label_frames.py {q_video.relative_to(PIPE_DIR).as_posix()} --n 100")
    json.dump(summary, open(work / "summary.json", "w"), indent=1)
    print(f"\nDone: {session.relative_to(PIPE_DIR) if session.is_relative_to(PIPE_DIR) else session}")


if __name__ == "__main__":
    main()
