"""
Track A data collection: labelled eye-contact frames from a scripted protocol.

Produces the matched real-webcam dataset that compare_modes.py sessions cannot
(they only ever collect two conditions, and only in service of scoring three
estimators). This script collects nothing but frames and labels -- no model runs
during capture, so it is fast, model-agnostic, and the data outlives any
checkpoint.

Protocol design -- the three things that decide whether this data is usable
---------------------------------------------------------------------------
1. INTERLEAVED CONDITIONS. Every round contains one "look at the camera" trial
   and one "look at a screen dot" trial, in randomised order. If the two classes
   were recorded as separate clips, a classifier would learn the session's
   nuisance cues -- lighting drift, posture, shirt -- and report a high accuracy
   that collapses on new footage. Interleaving makes those cues identical across
   classes by construction.

2. RANDOMISED TARGET ORDER. Screen targets are drawn from a shuffled 3x3 grid so
   "away" is never a single fixed direction. A model trained on look-left-only
   negatives learns "is the iris left", not "is this eye contact".

3. HOLD OUT BY SESSION, NOT BY FRAME. Adjacent frames are near-identical, so a
   random frame split leaks. Each run writes its own directory and a session.json
   describing the conditions, so training code can split on session id.

The ambiguity problem this script handles explicitly
----------------------------------------------------
The webcam sits just above the screen, so a dot near the TOP-CENTRE of the screen
is only a few degrees from the lens -- looking at it is barely distinguishable
from eye contact, and labelling it "away" injects noise straight into the
training target. Every target's angular distance from the lens is computed from
the physical screen size and viewing distance, and targets closer than
--ambiguous-deg are labelled ambiguous (label = -1) rather than away. They are
still captured -- the boundary region is worth studying -- but training code
should filter them by default.

Usage:
    python capture_eyecontact.py --rounds 10 --lighting "daylight, blinds open"
    python capture_eyecontact.py --rounds 10 --glasses --distance-cm 70 \
        --lighting "overhead LED, evening" --notes "second session, different shirt"

Output:
    results/capture_<timestamp>/frames/NNNNN.jpg
    results/capture_<timestamp>/labels.csv     frame_file, label, target, ...
    results/capture_<timestamp>/session.json   conditions + protocol parameters
"""

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import cv2

SCRIPT_DIR = Path(__file__).parent
RESULTS = SCRIPT_DIR / "results"

WINDOW = "Eye-contact capture"

# 3x3 grid in screen fractions (0,0 = top-left). Deliberately inset from the
# edges so targets stay comfortably fixatable without head movement -- head
# rotation is a different signal from gaze and would confound the labels.
# Bottom row is 0.84 rather than 0.88 so a 26px dot clears the status text at
# the foot of the canvas. Positions must be renderable EXACTLY as specified:
# angle_from_camera_deg is derived from these values, so nudging a dot at draw
# time to make it fit would silently record an angle the subject never looked
# at. check_layout() enforces that at startup instead.
GRID = [(x, y) for y in (0.12, 0.5, 0.84) for x in (0.1, 0.5, 0.9)]

# A laptop screen does not subtend enough angle to generate clean negatives.
# Measured on a 31x17.5cm panel with the lens at top-centre: at 55cm viewing
# distance 4 of the 9 grid points sit within 15 degrees of the lens, and at 70cm
# it is 7 of 9 -- sitting further back makes this WORSE, not better, because the
# screen shrinks in angular terms. Screen targets alone would therefore yield a
# training set whose "away" class is mostly near-boundary cases.
#
# These off-screen targets are prompted by text and fixate real objects in the
# room, which are tens of degrees off-axis and unambiguously not eye contact.
# Their angles are nominal (the real value depends on the room) but they are
# far outside any plausible eye-contact cone, so the label is safe regardless.
OFFSCREEN = [
    ("far left",           "Look at the wall to your FAR LEFT",      45.0),
    ("far right",          "Look at the wall to your FAR RIGHT",     45.0),
    ("down at keyboard",   "Look DOWN at your keyboard",             35.0),
    ("up at ceiling",      "Look UP at the ceiling",                 35.0),
    ("over left shoulder", "Look OVER YOUR LEFT SHOULDER",           60.0),
]

# Head-pose conditions, crossed with the gaze target and drawn INDEPENDENTLY of
# it. Measured on the first validation capture (results/capture_20260727_113204):
# head yaw averaged -0.266 during "look at the camera" trials and ~0.00 during
# every away target, because the subject naturally re-orients toward whatever
# they are told to look at. Head pose alone therefore separated the classes, and
# a classifier trained on that data would learn "head turned = eye contact" --
# a shortcut that scores well in-session and fails on every other person.
#
# Freezing the head is the wrong fix: a model that has only seen a rigid head
# will not survive real use either. The fix is to make head pose INDEPENDENT of
# the label, by asking for each pose roughly equally often in both classes. The
# nuisance variable stays present and varied; it just stops being predictive.
HEAD_POSES = [
    ("neutral",     "head facing FORWARD"),
    ("turn_left",   "head turned slightly LEFT"),
    ("turn_right",  "head turned slightly RIGHT"),
    ("tilt_down",   "chin slightly DOWN"),
    ("tilt_up",     "chin slightly UP"),
]

# Fraction of away-trials drawn from the ambiguous near-lens screen points
# instead of the clean pool. Kept deliberately non-zero: a detector that has
# never seen a near-boundary negative will be overconfident exactly where real
# use is hardest. They are labelled -1 and excluded from binary training by
# default, but they are the data an analysis chapter is made of.
AMBIGUOUS_SAMPLE_RATE = 0.2

LABEL_CONTACT = 1
LABEL_AWAY = 0
LABEL_AMBIGUOUS = -1


def target_angle_deg(target_xy, camera_xy, screen_w_cm, screen_h_cm, distance_cm):
    """Angular separation between a screen target and the camera lens, in degrees.

    Both points are in screen fractions. Converts the on-screen offset to cm via
    the physical panel size, then to an angle at the given viewing distance.
    """
    dx_cm = (target_xy[0] - camera_xy[0]) * screen_w_cm
    dy_cm = (target_xy[1] - camera_xy[1]) * screen_h_cm
    offset_cm = math.hypot(dx_cm, dy_cm)
    return math.degrees(math.atan2(offset_cm, distance_cm))


def build_trials(rounds, grid_angles, ambiguous_deg, seed):
    """One camera trial + one away trial per round, order randomised within each
    round so neither class ever occupies a fixed position in time.

    Away targets are drawn from a clean pool (screen points beyond
    ambiguous_deg, plus the off-screen room directions), with
    AMBIGUOUS_SAMPLE_RATE of them replaced by near-lens screen points so the
    boundary region is still sampled. Each pool is drawn without replacement
    until exhausted, then reshuffled -- so short sessions still spread across
    directions instead of repeating whatever the RNG happened to favour.
    """
    rng = random.Random(seed)

    clean = [("screen", i) for i, a in enumerate(grid_angles) if a >= ambiguous_deg]
    clean += [("offscreen", i) for i in range(len(OFFSCREEN))]
    ambiguous = [("screen", i) for i, a in enumerate(grid_angles) if a < ambiguous_deg]

    if not clean:
        raise ValueError(
            f"No unambiguous away targets: every screen point is within "
            f"{ambiguous_deg}° of the lens and OFFSCREEN is empty. Move closer, "
            f"use a larger display, or add off-screen targets."
        )

    def cycler(pool):
        bag = []
        while True:
            if not bag:
                bag = list(pool)
                rng.shuffle(bag)
            yield bag.pop()

    clean_next, amb_next = cycler(clean), cycler(ambiguous) if ambiguous else None

    # STRATIFIED pose assignment: one independent cycler per class, so each
    # class walks through all five poses separately and the (pose x class) cells
    # fill evenly by construction.
    #
    # A single shared cycler -- drawing pose independently of class -- is not
    # enough, and results/capture_20260727_124648 shows why: over 40 trials it
    # produced 402 contact frames vs 63 away for "tilt_up" and the reverse for
    # "tilt_down". Independence holds only in expectation; at this sample size
    # the realised imbalance is large enough to reintroduce the very confound
    # the crossing was meant to remove.
    pose_next = {
        LABEL_CONTACT: cycler(HEAD_POSES),
        "away": cycler(HEAD_POSES),
    }

    def make_away():
        use_amb = amb_next is not None and rng.random() < AMBIGUOUS_SAMPLE_RATE
        kind, idx = next(amb_next if use_amb else clean_next)
        if kind == "screen":
            return {
                "target": f"screen_{idx}",
                "point_idx": idx,
                "xy": GRID[idx],
                "prompt": None,
                "angle_from_camera_deg": round(grid_angles[idx], 2),
            }
        name, prompt, angle = OFFSCREEN[idx]
        return {
            "target": f"offscreen_{name.replace(' ', '_')}",
            "point_idx": -1,
            "xy": None,
            "prompt": prompt,
            "angle_from_camera_deg": angle,
        }

    trials = []
    for r in range(rounds):
        camera_trial = {
            "target": "camera",
            "point_idx": -1,
            "xy": None,
            "prompt": None,
            "angle_from_camera_deg": 0.0,
        }
        pair = [camera_trial, make_away()]
        rng.shuffle(pair)
        for t in pair:
            stratum = LABEL_CONTACT if t["target"] == "camera" else "away"
            pose_key, pose_text = next(pose_next[stratum])
            trials.append(dict(t, round=r, head_pose=pose_key,
                               head_pose_text=pose_text))
    return trials


# Layout budget, in pixels from the top/bottom of the canvas. Every element is
# assigned a band and nothing is drawn outside its own -- the first version
# placed the camera prompt at y=60 with an arrow running from y=30 to y=-30,
# which crossed the pose banner and left the canvas entirely.
BAND_TOP = 150       # nothing above this except the camera arrow's tip
BAND_BOTTOM = 90     # status text lives below canvas_h - BAND_BOTTOM


DOT_RADIUS = 26


def check_layout(canvas_w, canvas_h):
    """Fail at startup if any grid target cannot be drawn where it is specified.

    Targets must render at their exact nominal position, because
    angle_from_camera_deg -- the value that decides each frame's label -- is
    computed from that position. Silently clamping a dot to fit the canvas would
    record an angle the subject never actually looked at.
    """
    lo, hi = DOT_RADIUS, canvas_h - BAND_BOTTOM - DOT_RADIUS
    bad = [(i, p) for i, p in enumerate(GRID)
           if not lo <= p[1] * canvas_h <= hi]
    if bad:
        detail = ", ".join(f"grid {i} at y={p[1]:.2f} ({p[1] * canvas_h:.0f}px)"
                           for i, p in bad)
        raise ValueError(
            f"Canvas {canvas_w}x{canvas_h} cannot render every target inside the "
            f"drawable band [{lo}, {hi}]px: {detail}. Increase --canvas height or "
            f"move the offending GRID rows -- do not let targets be nudged to fit."
        )


def _centre_text(canvas, text, y, scale, colour, thickness=2):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(canvas, text, ((canvas.shape[1] - tw) // 2, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness)


def _blank(canvas_w, canvas_h):
    import numpy as np
    return np.zeros((canvas_h, canvas_w, 3), dtype="uint8")


def _target_description(trial):
    if trial["target"] == "camera":
        return "the CAMERA LENS"
    if trial["prompt"]:
        return trial["prompt"].replace("Look ", "").replace("at ", "")
    return "the GREEN DOT"


def draw_prep(canvas_w, canvas_h, trial, remaining, idx, total):
    """Instruction screen shown BEFORE recording starts.

    Exists because the pose instruction and the target appeared together in the
    first version: the subject had to read a pose, adopt it, then find the
    target, all inside a 2.5s recording window. Nothing is recorded during this
    phase, so it can take as long as it needs to.
    """
    canvas = _blank(canvas_w, canvas_h)
    _centre_text(canvas, f"trial {idx} of {total}", 110, 0.7, (110, 110, 110), 1)
    _centre_text(canvas, trial["head_pose_text"].upper(),
                 canvas_h // 2 - 70, 1.3, (150, 190, 255), 3)
    _centre_text(canvas, "then look at", canvas_h // 2 - 10, 0.7, (120, 120, 120), 1)
    _centre_text(canvas, _target_description(trial),
                 canvas_h // 2 + 55, 1.3, (0, 220, 255), 3)
    _centre_text(canvas, f"starting in {max(0.0, remaining):.0f}",
                 canvas_h - 110, 0.9, (90, 90, 90), 2)
    return canvas


def draw_target(canvas_w, canvas_h, trial, camera_xy, remaining, idx, total):
    """Recording screen: the fixation target itself.

    No webcam preview -- seeing their own face would make the subject look at
    themselves rather than the target.
    """
    canvas = _blank(canvas_w, canvas_h)

    if trial["target"] == "camera":
        cx = int(camera_xy[0] * canvas_w)
        # Prompt sits in the upper-middle band and the arrow rises from it,
        # stopping short of the canvas edge instead of running off it.
        _centre_text(canvas, "LOOK AT THE CAMERA LENS", BAND_TOP + 90, 1.0,
                     (0, 220, 255), 2)
        cv2.arrowedLine(canvas, (cx, BAND_TOP + 50), (cx, 40),
                        (0, 220, 255), 3, tipLength=0.35)
    elif trial["prompt"]:
        # Off-screen target: nothing to fixate on the display, so the canvas
        # carries only the instruction. Dim, so it does not become a fixation
        # point in its own right.
        _centre_text(canvas, trial["prompt"], canvas_h // 2, 0.9, (90, 90, 110), 2)
    else:
        # Drawn exactly where specified -- never nudged to fit. See GRID.
        tx = int(trial["xy"][0] * canvas_w)
        ty = int(trial["xy"][1] * canvas_h)
        cv2.circle(canvas, (tx, ty), 26, (40, 40, 40), -1)
        cv2.circle(canvas, (tx, ty), 14, (0, 220, 120), -1)
        cv2.circle(canvas, (tx, ty), 5, (255, 255, 255), -1)

    # Persistent pose reminder, bottom-left, well clear of every target band.
    # Shown on EVERY trial including camera trials -- the confound this corrects
    # came from head pose differing systematically by class, so the cue must be
    # equally present in both.
    cv2.putText(canvas, f"HOLD: {trial['head_pose_text'].upper()}",
                (20, canvas_h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (150, 190, 255), 2)
    cv2.putText(canvas, f"trial {idx}/{total}   {max(0.0, remaining):.1f}s   "
                        f"Q = stop early",
                (20, canvas_h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
    return canvas


def run(args):
    check_layout(*args.canvas)
    camera_xy = tuple(args.camera_pos)
    grid_angles = [
        target_angle_deg(p, camera_xy, args.screen_w_cm, args.screen_h_cm,
                         args.distance_cm)
        for p in GRID
    ]

    trials = build_trials(args.rounds, grid_angles, args.ambiguous_deg, args.seed)
    for t in trials:
        if t["target"] == "camera":
            t["label"] = LABEL_CONTACT
        elif t["angle_from_camera_deg"] < args.ambiguous_deg:
            t["label"] = LABEL_AMBIGUOUS
        else:
            t["label"] = LABEL_AWAY

    print("\nTarget geometry (screen fraction -> degrees from lens):")
    for i, (p, a) in enumerate(zip(GRID, grid_angles)):
        mark = "  AMBIGUOUS - excluded from binary training" if a < args.ambiguous_deg else ""
        print(f"  grid {i}  ({p[0]:.2f}, {p[1]:.2f})  {a:6.1f}°{mark}")
    n_contact = sum(1 for t in trials if t["label"] == LABEL_CONTACT)
    n_away = sum(1 for t in trials if t["label"] == LABEL_AWAY)
    n_amb = sum(1 for t in trials if t["label"] == LABEL_AMBIGUOUS)
    print(f"\n{len(trials)} trials  ({n_contact} camera / {n_away} away / "
          f"{n_amb} ambiguous)")
    per_trial = args.prep_seconds + args.trial_seconds
    print(f"{args.prep_seconds}s instructions + {args.trial_seconds}s recording "
          f"per trial -> roughly {len(trials) * per_trial / 60:.1f} min")

    # Ambiguous trials are captured but excluded from binary training, so the
    # usable class balance is contact vs away only. Flagged up front because the
    # fix is simply "more rounds", and finding out afterwards wastes a session.
    if n_away and n_contact / n_away > 1.4:
        print(f"\n⚠  Usable balance is skewed: {n_contact} contact vs {n_away} away "
              f"({n_contact / n_away:.1f}:1).")
        print(f"   Raise --rounds (try {int(args.rounds * n_contact / n_away)}). Note "
              f"that moving FURTHER BACK makes this")
        print(f"   worse, not better -- the screen subtends a smaller angle, so more "
              f"grid points fall inside")
        print(f"   {args.ambiguous_deg:.0f}°. Move closer, or rely on the off-screen "
              f"targets. Do NOT lower --ambiguous-deg")
        print(f"   below the 15° criterion to rebalance: that trades label noise for "
              f"balance, the worse deal.")
    print()

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS / f"capture_{session_ts}"
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cv2.namedWindow(WINDOW, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    canvas_w, canvas_h = args.canvas
    rows, row_idx, aborted = [], 0, False

    print("Starting in 3s — get comfortable, then follow the targets.")
    t_end = time.time() + 3.0
    while time.time() < t_end:
        import numpy as np
        splash = np.zeros((canvas_h, canvas_w, 3), dtype="uint8")
        cv2.putText(splash, "Get ready…", (canvas_w // 2 - 90, canvas_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
        cv2.imshow(WINDOW, splash)
        cap.read()
        if cv2.waitKey(30) & 0xFF == ord("q"):
            aborted = True
            break

    for i, trial in enumerate(trials, start=1):
        if aborted:
            break

        # Prep phase -- nothing recorded. Gives the subject time to read the
        # pose, adopt it, and learn where to look before the window opens.
        prep_end = time.time() + args.prep_seconds
        while time.time() < prep_end:
            cv2.imshow(WINDOW, draw_prep(canvas_w, canvas_h, trial,
                                         prep_end - time.time(), i, len(trials)))
            cap.read()          # keep the capture buffer draining
            if cv2.waitKey(15) & 0xFF == ord("q"):
                aborted = True
                break
        if aborted:
            break

        t0 = time.time()
        deadline = t0 + args.trial_seconds

        while time.time() < deadline:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)   # mirrored, matching compare_modes.py

            cv2.imshow(WINDOW, draw_target(canvas_w, canvas_h, trial, camera_xy,
                                           deadline - time.time(), i, len(trials)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                aborted = True
                break

            # Guard band: frames captured while the eyes are still travelling to
            # the new target would carry the destination's label while showing
            # the previous fixation.
            if time.time() - t0 < args.guard_seconds:
                continue

            fname = f"{row_idx:05d}.jpg"
            cv2.imwrite(str(frames_dir / fname), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                "frame_file": fname,
                "timestamp_s": round(row_idx / fps, 3),
                "label": trial["label"],
                "target": trial["target"],
                "target_x": trial["xy"][0] if trial["xy"] else "",
                "target_y": trial["xy"][1] if trial["xy"] else "",
                "angle_from_camera_deg": trial["angle_from_camera_deg"],
                "head_pose": trial["head_pose"],
                "trial": i,
                "round": trial["round"],
                "session": session_ts,
            })
            row_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    if not rows:
        print("No frames captured — nothing written.")
        return

    import csv
    csv_path = out_dir / "labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    counts = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1

    session = {
        "session": session_ts,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "n_frames": len(rows),
        "counts": {"contact": counts.get(LABEL_CONTACT, 0),
                   "away": counts.get(LABEL_AWAY, 0),
                   "ambiguous": counts.get(LABEL_AMBIGUOUS, 0)},
        "aborted_early": aborted,
        "frames_mirrored": True,
        "protocol": {
            "rounds": args.rounds,
            "trials": len(trials),
            "trial_seconds": args.trial_seconds,
            "guard_seconds": args.guard_seconds,
            "prep_seconds": args.prep_seconds,
            "seed": args.seed,
            "grid": GRID,
            "grid_angles_deg": [round(a, 2) for a in grid_angles],
            "ambiguous_deg": args.ambiguous_deg,
            "interleaved": True,
            "head_poses": [k for k, _ in HEAD_POSES],
            "head_pose_crossed_with_target": True,
        },
        "geometry": {
            "camera_pos_screen_fraction": list(camera_xy),
            "screen_w_cm": args.screen_w_cm,
            "screen_h_cm": args.screen_h_cm,
            "distance_cm": args.distance_cm,
        },
        "conditions": {
            "lighting": args.lighting,
            "glasses": args.glasses,
            "notes": args.notes,
        },
    }
    (out_dir / "session.json").write_text(json.dumps(session, indent=2),
                                          encoding="utf-8")

    print(f"\nSaved -> {csv_path}")
    print(f"Saved -> {out_dir / 'session.json'}")
    print(f"Saved -> {frames_dir}  ({len(rows)} frames)")
    print(f"\ncontact {session['counts']['contact']}  |  "
          f"away {session['counts']['away']}  |  "
          f"ambiguous {session['counts']['ambiguous']} (excluded by default)")
    if aborted:
        print("\n(stopped early — data above is still valid, just shorter)")
    print("\nRecord at least 3 sessions on different days/lighting before training, "
          "and split by the 'session' column — never by frame.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--rounds", type=int, default=10,
                    help="rounds; each = 1 camera trial + 1 screen trial")
    ap.add_argument("--trial-seconds", type=float, default=3.0, dest="trial_seconds",
                    help="recording window per trial")
    ap.add_argument("--prep-seconds", type=float, default=2.5, dest="prep_seconds",
                    help="instruction screen shown before each recording window; "
                         "nothing is recorded during it, so it costs only time")
    ap.add_argument("--guard-seconds", type=float, default=0.8, dest="guard_seconds",
                    help="discarded at the start of each recording window while "
                         "the eyes are still travelling to the target")
    ap.add_argument("--seed", type=int, default=None,
                    help="omit for a fresh random order each session (recommended)")
    ap.add_argument("--canvas", type=int, nargs=2, default=[1280, 800],
                    help="fullscreen canvas size in px")
    ap.add_argument("--camera-pos", type=float, nargs=2, default=[0.5, 0.0],
                    dest="camera_pos",
                    help="lens position in screen fractions; default top-centre")
    ap.add_argument("--screen-w-cm", type=float, default=31.0, dest="screen_w_cm")
    ap.add_argument("--screen-h-cm", type=float, default=17.5, dest="screen_h_cm")
    ap.add_argument("--distance-cm", type=float, default=55.0, dest="distance_cm")
    ap.add_argument("--ambiguous-deg", type=float, default=15.0, dest="ambiguous_deg",
                    help="targets closer than this to the lens are labelled "
                         "ambiguous (-1) instead of away. Defaults to 15° to match "
                         "this project's own eye-contact criterion (deviation <= 15° "
                         "= contact) -- a target at 13° labelled 'away' would "
                         "directly contradict the definition being learned")
    ap.add_argument("--lighting", default="", help="e.g. 'daylight, blinds open'")
    ap.add_argument("--glasses", action="store_true")
    ap.add_argument("--notes", default="")
    run(ap.parse_args())
