"""
geopref_test.py - demo extra: a geometric-preference test in the style of GeoPref (Pierce et al.).
The screen is split in two: moving fractal-style patterns (drawn here) on one side, a clip of people (you supply it)
on the other. The webcam and eye_contact.py's calibration decide which half the person looks at, frame
by frame, and the end screen shows the % of looking time on shapes and on people.

A demo only: adults, not validated, kept out of the results, and it gives no verdict.

    python eye_contact.py --recalibrate --max-seconds 2          # first: the live demo's calibration
    python geopref_test.py --people videos/geopref/people_clip.mp4       # 60 s, shapes on the left
    python geopref_test.py --people videos/geopref/people_clip.mp4 --geo-side right --show-gaze
    python geopref_test.py --check                               # self-check, no webcam

Output: results/geopref/geopref_<time>.csv (frame, timestamp_s, nx, side, looking_at). Esc stops early.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import eye_contact as ec

WINDOW = "Geometric preference test  -  Esc = stop"
OUT_DIR = Path(__file__).resolve().parent / "results" / "geopref"
DEAD_ZONE = 0.15     # |nx| below this = looking at the middle line, counted for neither side
OFF_SCREEN = 1.5     # the calibration dots sit at nx = +-1 (6% from the screen edges); well past them = off screen
PEOPLE_WIDTH = 0.8   # share of the people clip's width shown (centre crop): bigger people, still all three in view.
                     # Filling the half-screen completely (about 0.45 for a wide clip) cut two of them in half.

# The geometric side copies the features Conant (2011) varied in his fractal (Apophysis) clips: few objects
# (fewer gave the bigger ASD/TD difference), movement across the screen, expanding/contracting, rotation.
PATTERNS = [  # (petals = k-fold symmetry, start hue 0-179, x / y drift in cycles/s, phase, spin rad/s)
    (6, 0, 0.05, 0.08, 0.0, 0.6),
    (8, 60, 0.07, 0.04, 2.1, -0.5),
    (5, 120, 0.04, 0.06, 4.0, 0.9),
]
_P = 256                                                    # each pattern is drawn at 256 px, then resized
_yy, _xx = np.mgrid[-1:1:_P * 1j, -1:1:_P * 1j]
_R, _TH = np.hypot(_xx, _yy), np.arctan2(_yy, _xx)
_FADE = np.clip((1 - _R) / 0.2, 0, 1)                      # soft round edge


def pattern(k, hue0, spin, t):
    """A glowing kaleidoscope: k swirling petals over rings that flow outwards, colours drifting."""
    swirl = np.sin(k * (_TH + spin * t) + 3 * np.sin(5 * _R - 1.3 * t))
    v = 0.5 + 0.5 * np.cos(12 * _R - 2.5 * t + 2 * swirl)
    hsv = np.dstack([(hue0 + 50 * _R + 25 * swirl + 15 * t) % 180,
                     np.full_like(_R, 220), 255 * v * v * _FADE]).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_shapes(w, h, t):
    img = np.full((h, w, 3), 15, np.uint8)
    r = 0.2 * min(w, h)                                     # radius before expanding (up to 1.1 r)
    for k, hue0, fx, fy, ph, spin in PATTERNS:
        size = max(2, int(2 * r * (0.75 + 0.35 * np.sin(0.6 * t + ph))))      # expand / contract
        cx = w / 2 + (w / 2 - 1.1 * r) * np.sin(2 * np.pi * fx * t + ph)
        cy = h / 2 + (h / 2 - 1.1 * r) * np.sin(2 * np.pi * fy * t + 1.7 * ph)
        x0 = min(max(int(cx - size / 2), 0), w - size)
        y0 = min(max(int(cy - size / 2), 0), h - size)
        img[y0:y0 + size, x0:x0 + size] = cv2.add(img[y0:y0 + size, x0:x0 + size],   # overlaps glow brighter
                                                  cv2.resize(pattern(k, hue0, spin, t), (size, size)))
    return img


def fit(img, w, h):
    """Letterbox img into a w x h black panel."""
    s = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def stimulus(w, h, t, people_frame, geo_side):
    gap = w // 40
    pw = (w - gap) // 2
    ih, iw = people_frame.shape[:2]
    cw = min(iw, max(int(iw * PEOPLE_WIDTH), int(ih * pw / h)))   # never crop past filling the panel
    x = (iw - cw) // 2
    geo, ppl = draw_shapes(pw, h, t), fit(people_frame[:, x:x + cw], pw, h)
    left, right = (geo, ppl) if geo_side == "left" else (ppl, geo)
    screen = np.zeros((h, w, 3), np.uint8)
    screen[:, :pw], screen[:, w - pw:] = left, right
    return screen


class Clip:
    """The people clip, played by wall-clock time (webcam + MediaPipe would slow a frame-per-loop
    player down) and looped if shorter than the test."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        ok, self.frame = self.cap.read()
        if not ok:
            sys.exit(f"Cannot read the people clip {path}")
        self.i, self.t0 = 0, 0.0

    def at(self, t):
        while (self.i + 1) / self.fps <= t - self.t0:
            ok, fr = self.cap.read()
            if not ok:                                   # end of clip: start again
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.t0 += (self.i + 1) / self.fps
                self.i = -1
                continue
            self.i, self.frame = self.i + 1, fr
        return self.frame


def side_of(out, cal):
    """Which part of the screen: LEFT / RIGHT / MIDDLE / OFF SCREEN / BLINK / NO FACE.
    The sign comes from the calibration's own labels, so the mirror setting is handled there."""
    if not out["face"]:
        return "NO FACE"
    if out["blink"]:
        return "BLINK"
    nx = out["nx"]
    if abs(nx) < DEAD_ZONE:
        return "MIDDLE"
    if abs(nx) > OFF_SCREEN:
        return "OFF SCREEN"
    return cal["x"]["pos_label" if nx > 0 else "neg_label"]


def summary(looks):
    """looks: one of 'shapes' / 'people' / '' per frame. % shapes and % people are of the time spent
    on either side (as in GeoPref); tracked % is that time as a share of all frames."""
    s, p = looks.count("shapes"), looks.count("people")
    on = s + p
    return dict(frames=len(looks), shapes_pct=100.0 * s / on if on else 0.0,
                people_pct=100.0 * p / on if on else 0.0,
                tracked_pct=100.0 * on / len(looks) if looks else 0.0)


def end_screen(w, h, res, csv_path):
    img = np.zeros((h, w, 3), np.uint8)
    lines = [(f"Shapes: {res['shapes_pct']:.0f}%     People: {res['people_pct']:.0f}%", 1.4, (255, 255, 255)),
             (f"of the time spent looking at either side ({res['tracked_pct']:.0f}% of the test)", 0.7, (200, 200, 200)),
             ("Demo only - not a diagnosis", 0.7, (0, 200, 255)),
             (f"saved {csv_path.name}  -  press any key", 0.6, (150, 150, 150))]
    y = h // 3
    for text, scale, col in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)
        y += th + 40
    return img


def check():
    cal = dict(x=dict(neg_label="LEFT", pos_label="RIGHT"))
    flipped = dict(x=dict(neg_label="RIGHT", pos_label="LEFT"))
    o = lambda nx, face=True, blink=False: dict(face=face, blink=blink, nx=nx)
    assert side_of(o(0.6), cal) == "RIGHT" and side_of(o(-0.6), cal) == "LEFT"
    assert side_of(o(0.6), flipped) == "LEFT"                     # labels decide, not the sign
    assert side_of(o(0.05), cal) == "MIDDLE" and side_of(o(-2.0), cal) == "OFF SCREEN"
    assert side_of(o(0.6, face=False), cal) == "NO FACE" and side_of(o(0.6, blink=True), cal) == "BLINK"
    r = summary(["shapes"] * 3 + ["people"] + [""] * 4)
    assert (r["shapes_pct"], r["people_pct"], r["tracked_pct"]) == (75.0, 25.0, 50.0)
    assert summary([""])["shapes_pct"] == 0.0 and summary([])["tracked_pct"] == 0.0
    scr = stimulus(960, 540, 3.0, np.full((360, 640, 3), 200, np.uint8), "left")
    assert scr.shape == (540, 960, 3) and scr[270, -10:].mean() > 150 > scr[:, :400].mean()  # people (grey) right
    print("geopref_test.py: all checks passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=Path, help="video of people (e.g. children playing) for the social side")
    ap.add_argument("--geo-side", choices=["left", "right"], default="left", help="which side shows the shapes")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--show-gaze", action="store_true", help="draw a dot where the person is judged to look")
    ap.add_argument("--calib-file", type=Path, default=ec.CALIB_PATH)
    ap.add_argument("--device", default="0", help="webcam number, or a video file to test with")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--check", action="store_true", help="run the self-check and exit")
    a = ap.parse_args()
    if a.check:
        return check()
    if a.people is None:
        ap.error("--people is required")

    cal = ec.load_cal(a.calib_file)
    if cal is None:
        sys.exit(f"No calibration at {a.calib_file}. Run: python eye_contact.py --recalibrate --max-seconds 2")
    if not cal["x"]["valid"] or any(w.startswith("horizontal") for w in cal.get("warnings", [])):
        sys.exit("The calibration did not measure left/right properly. Recalibrate: "
                 "python eye_contact.py --recalibrate --max-seconds 2")
    clip = Clip(a.people)
    tracker, clf = ec.GazeTracker(), ec.ContactClassifier(cal)
    cap = ec.open_capture(int(a.device) if a.device.isdigit() else a.device, a.width, a.height)
    if not cap.isOpened():
        sys.exit("Cannot open the webcam (is another program using it?)")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"geopref_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    geo_label = a.geo_side.upper()
    rows, t0, w, h = [], time.monotonic(), a.width, a.height
    while True:
        t = time.monotonic() - t0
        if t >= a.seconds:
            break
        ok, cam = cap.read()
        if not ok:
            break
        cam = cv2.flip(cam, 1)                            # same as live_eye_contact.py, which shares the calibration
        h, w = cam.shape[:2]                              # draw at the camera's size, as the calibration dots were
        out = clf.update(tracker.process(cam, (time.monotonic() - ec.CLOCK0) * 1000), t)
        side = side_of(out, cal)
        looking = "shapes" if side == geo_label else "people" if side in ("LEFT", "RIGHT") else ""
        rows.append(dict(frame=len(rows), timestamp_s=round(t, 3), nx=round(out["nx"], 3) if out["face"] else "",
                         side=side, looking_at=looking))
        screen = stimulus(w, h, t, clip.at(t), a.geo_side)
        if a.show_gaze and side in ("LEFT", "RIGHT", "MIDDLE"):
            s = 1 if cal["x"]["pos_label"] == "RIGHT" else -1      # nx = +-1 is the dot 6% from the edge
            x = int(w * min(max(0.5 + 0.44 * s * out["nx"], 0.0), 1.0))
            cv2.circle(screen, (x, h // 2), 18, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.imshow(WINDOW, screen)
        if len(rows) == 1:                               # in front of the browser, like the live demo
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

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    res = summary([r["looking_at"] for r in rows])
    print(f"shapes {res['shapes_pct']:.1f}%  people {res['people_pct']:.1f}%  "
          f"(tracked {res['tracked_pct']:.1f}% of {res['frames']} frames)")
    print(f"saved -> {csv_path}", flush=True)
    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
        cv2.imshow(WINDOW, end_screen(w, h, res, csv_path))
        while cv2.waitKey(100) == -1 and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
            pass                                          # any key or closing the window ends it
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
