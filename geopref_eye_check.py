"""
geopref_eye_check.py - standalone check, kept out of the dashboard: can the MediaPipe eye tracker tell which
half of the screen you look at while the geometric-preference video plays?

1. Accuracy check: a dot appears in the LEFT half, then the RIGHT half (twice, 4 s each). After 1 s to move
   your eyes, every frame is scored: did the tracker name the half the dot is in?
2. The video (videos/geopref/geopref_stimulus.mp4, patterns on the left) plays with what the tracker sees drawn on
   top: a ring where it thinks you look, a green frame round that half, the running %, and the webcam
   picture with the iris points in the corner.

It uses eye_contact.py's MediaPipe tracker and calibration and geopref_test.py's left/right rule, and changes
neither.

    python geopref_eye_check.py --calibrate      # calibrate first (~45 s), then the check
    python geopref_eye_check.py                  # reuse the saved calibration
    python geopref_eye_check.py --check          # self-check of the scoring, no webcam

Output: results/geopref/eyecheck_<time>.csv (phase, frame, timestamp_s, target, scored, nx, side, looking_at).
Esc stops.
"""
import argparse
import csv
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import eye_contact as ec
import geopref_test as gp

HERE = Path(__file__).resolve().parent
WINDOW = "Eye-tracking check  -  Esc = stop"
TARGETS = ["LEFT", "RIGHT", "LEFT", "RIGHT"]
TARGET_S, SETTLE_S = 4.0, 1.0          # each dot shows 4 s; the first 1 s is not scored (eyes still moving)


def score(rows):
    """% of scored check frames on the dot's half, and per dot side a count of what the tracker said."""
    per = {}
    for r in rows:
        if r["phase"] == "check" and r["scored"]:
            per.setdefault(r["target"], Counter())[r["side"]] += 1
    total = sum(sum(c.values()) for c in per.values())
    right = sum(c[t] for t, c in per.items())
    return (100.0 * right / total if total else 0.0), per


def text(img, s, org, scale=0.7, col=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)   # outline
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)


def check():
    row = lambda tgt, side, scored=1: dict(phase="check", target=tgt, side=side, scored=scored)
    rows = [row("LEFT", "LEFT")] * 3 + [row("LEFT", "MIDDLE"), row("RIGHT", "RIGHT"), row("RIGHT", "NO FACE"),
                                        row("LEFT", "RIGHT", scored=0), dict(phase="video", side="LEFT")]
    acc, per = score(rows)
    assert round(acc, 1) == 66.7, acc                       # 4 right out of 6 scored
    assert per["LEFT"] == Counter(LEFT=3, MIDDLE=1) and per["RIGHT"] == Counter(RIGHT=1, **{"NO FACE": 1})
    assert score([]) == (0.0, {})
    print("geopref_eye_check.py: all checks passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=HERE / "videos" / "geopref" / "geopref_stimulus.mp4")
    ap.add_argument("--geo-side", choices=["left", "right"], default="left", help="patterns side in --video")
    ap.add_argument("--seconds", type=float, default=60.0, help="how long the video part runs")
    ap.add_argument("--calibrate", action="store_true", help="run the ~45 s calibration first")
    ap.add_argument("--calib-file", type=Path, default=ec.CALIB_PATH)
    ap.add_argument("--device", default="0", help="webcam number, or a video file to test with")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--check", action="store_true", help="run the self-check and exit")
    a = ap.parse_args()
    if a.check:
        return check()

    if a.calibrate:     # same command as the dashboard, at the size this check runs at
        subprocess.run([sys.executable, str(HERE / "eye_contact.py"), "--recalibrate", "--max-seconds", "2",
                        "--calib-file", str(a.calib_file), "--width", str(a.width), "--height", str(a.height)])
    cal = ec.load_cal(a.calib_file)
    if cal is None:
        sys.exit("No calibration. Run: python geopref_eye_check.py --calibrate")
    if not cal["x"]["valid"] or any(w.startswith("horizontal") for w in cal.get("warnings", [])):
        sys.exit("The calibration did not measure left/right properly. Run: python geopref_eye_check.py --calibrate")
    clip = gp.Clip(a.video)
    tracker, clf = ec.GazeTracker(), ec.ContactClassifier(cal)
    cap = ec.open_capture(int(a.device) if a.device.isdigit() else a.device, a.width, a.height)
    if not cap.isOpened():
        sys.exit("Cannot open the webcam (is another program using it?)")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    geo_label, s = a.geo_side.upper(), (1 if cal["x"]["pos_label"] == "RIGHT" else -1)
    check_s = len(TARGETS) * TARGET_S
    rows, t0 = [], time.monotonic()
    while True:
        t = time.monotonic() - t0
        if t >= check_s + a.seconds:
            break
        ok, cam = cap.read()
        if not ok:
            break
        cam = cv2.flip(cam, 1)                                # as live_eye_contact.py, which shares the calibration
        h, w = cam.shape[:2]
        f = tracker.process(cam, (time.monotonic() - ec.CLOCK0) * 1000)
        out = clf.update(f, t)
        side = gp.side_of(out, cal)

        if t < check_s:                                       # part 1: dot in one half
            target = TARGETS[int(t // TARGET_S)]
            scored = int(t % TARGET_S >= SETTLE_S)
            screen = np.full((h, w, 3), 30, np.uint8)
            cx = w // 4 if target == "LEFT" else 3 * w // 4
            cv2.circle(screen, (cx, h // 2), int(18 + 6 * np.sin(6 * t)), (0, 220, 255), -1, cv2.LINE_AA)
            cv2.line(screen, (w // 2, 0), (w // 2, h), (80, 80, 80), 1)
            looking = ""
            acc, _ = score(rows)
            text(screen, f"Look at the dot ({target})   correct so far: {acc:.0f}%", (20, 35))
        else:                                                 # part 2: the video
            target, scored = "", 0
            screen = cv2.resize(clip.at(t - check_s), (w, h))
            looking = "shapes" if side == geo_label else "people" if side in ("LEFT", "RIGHT") else ""
            res = gp.summary([r["looking_at"] for r in rows if r["phase"] == "video"] + [looking])
            text(screen, f"Patterns {res['shapes_pct']:.0f}%   People {res['people_pct']:.0f}%", (20, 35))

        if side in ("LEFT", "RIGHT"):
            x0 = 0 if side == "LEFT" else w // 2
            cv2.rectangle(screen, (x0 + 3, 3), (x0 + w // 2 - 3, h - 3), (0, 220, 0), 4)
        if side in ("LEFT", "RIGHT", "MIDDLE"):       # ponytail: x only and approximate - the half is what counts
            gx = int(w * min(max(0.5 + 0.44 * s * out["nx"], 0.0), 1.0))
            cv2.circle(screen, (gx, h // 2), 22, (255, 255, 255), 3, cv2.LINE_AA)
        text(screen, f"Tracker: {side}" + (f"   nx {out['nx']:+.2f}" if out["face"] else ""), (20, h - 20),
             col=(0, 255, 0) if side in ("LEFT", "RIGHT") else (0, 200, 255))

        for x, y in (tracker.iris_px if f else []):           # webcam inset with the iris points
            cv2.circle(cam, (int(x), int(y)), 4, (0, 0, 255), -1)
        iw = w // 4
        ih = int(h * iw / w)
        screen[h - ih - 50:h - 50, w - iw - 10:w - 10] = cv2.resize(cam, (iw, ih))

        rows.append(dict(phase="check" if target else "video", frame=len(rows), timestamp_s=round(t, 3),
                         target=target, scored=scored, nx=round(out["nx"], 3) if out["face"] else "",
                         side=side, looking_at=looking))
        cv2.imshow(WINDOW, screen)
        if len(rows) == 1:
            try:
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
            except cv2.error:
                pass
        if cv2.waitKey(1) == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cap.release()
    tracker.close()
    if not rows:
        sys.exit("No frames were recorded")

    gp.OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = gp.OUT_DIR / f"eyecheck_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    acc, per = score(rows)
    lines = [f"Dot check: tracker named the right half {acc:.0f}% of the time"]
    for tgt in ("LEFT", "RIGHT"):
        c = per.get(tgt, Counter())
        n = sum(c.values()) or 1
        lines.append(f"  dot {tgt}: " + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in c.most_common()))
    res = gp.summary([r["looking_at"] for r in rows if r["phase"] == "video"])
    if res["frames"]:
        lines.append(f"Video: patterns {res['shapes_pct']:.0f}%, people {res['people_pct']:.0f}% "
                     f"(on a side {res['tracked_pct']:.0f}% of the time)")
    print("\n".join(lines))
    print(f"saved -> {csv_path}", flush=True)

    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
        end = np.zeros((h, w, 3), np.uint8)
        for i, line in enumerate(lines + ["", "Demo check only - press any key"]):
            text(end, line, (40, 80 + 45 * i))
        cv2.imshow(WINDOW, end)
        while cv2.waitKey(100) == -1 and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
            pass
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
