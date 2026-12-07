"""
live_eye_contact.py - the testiris ASD live demo window, inside FYP: webcam, iris points with their x,y,
FPS, a REC timer and the big EYE CONTACT / LOOKING AWAY bar, decided by eye_contact.py's calibrated
detector. Every frame goes to a session CSV the dashboard reads. Esc (or closing the window) stops.

    python eye_contact.py --recalibrate --max-seconds 2     # once per person and camera (~45 s)
    python live_eye_contact.py --out results/session_live_<ts>.csv [--tolerance 0.5] [--seconds 60]

stdout (read by 7_dashboard.py): "REC <elapsed_s> <frames>" about twice a second, then "saved -> <csv>".
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import cv2

import eye_contact as ec

WINDOW = "Eye contact live  -  Esc = stop and save"
COLUMNS = ["frame", "timestamp_s", "pitch_deg", "yaw_deg", "deviation_deg", "eye_contact", "prob", "cutoff",
           "direction", "dist", "tolerance", "look_up", "look_down"]


class LiveClassifier(ec.ContactClassifier):
    """eye_contact.py's classifier plus two rules:
    * from testiris demo_track.py: a blink only counts for 0.4 s. Longer means the lids are lowered or
      closed (e.g. looking down at a keyboard), which is not eye contact; the plain classifier froze there.
    * MediaPipe's eyeLookUp/Down scores: looking up moves the iris very little against the eye corners,
      so small looks up were missed. On the capture sessions, look_up > 0.35 caught 99% of looks at the
      ceiling and never fired on looks at the camera with the head level (it can with the head tilted
      down). look_down is set high (0.5) so the screen centre, the calibrated contact point, stays contact.
    """

    def __init__(self, *a, max_blink_s=0.4, look_up_max=0.35, look_down_max=0.5, **k):
        super().__init__(*a, **k)
        self.max_blink_s, self._blink_t0 = max_blink_s, None
        self.look_up_max, self.look_down_max = look_up_max, look_down_max

    def _away(self, t, direction):
        self._misses = 0
        self._push(False, t)
        self.last = dict(self.last, direction=direction)
        return dict(face=True, contact=self.state, blink=False, **self.last)

    def update(self, f, t, look_up=0.0, look_down=0.0):
        if f is not None and f.ear < self.blink_thr:
            if self._blink_t0 is None:
                self._blink_t0 = t
            if t - self._blink_t0 > self.max_blink_s:
                return self._away(t, "EYES DOWN/CLOSED")
        else:
            self._blink_t0 = None
            if f is not None and look_up > self.look_up_max:
                return self._away(t, "UP")
            if f is not None and look_down > self.look_down_max:
                return self._away(t, "DOWN")
        return super().update(f, t)


def draw(img, out, iris_px, fps, elapsed, frames):
    h, w = img.shape[:2]
    for x, y in iris_px or []:
        cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)
        cv2.putText(img, f"x:{x:.0f} y:{y:.0f}", (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    if not out["face"]:
        label, col = "NO FACE", (130, 130, 130)
    elif out["contact"]:
        label, col = "EYE CONTACT", (0, 170, 0)
    else:
        label, col = "LOOKING AWAY" + (f" - {out['direction']}" if out["direction"] else ""), (0, 0, 210)
    cv2.rectangle(img, (0, h - 56), (w, h), col, -1)
    cv2.putText(img, label, (20, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, f"FPS:{fps:.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    rec = f"REC {int(elapsed // 60):02d}:{int(elapsed % 60):02d}  {frames} frames"
    (tw, _), _ = cv2.getTextSize(rec, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.circle(img, (w - tw - 40, 25), 9, (0, 0, 255), -1)
    cv2.putText(img, rec, (w - tw - 20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--calib-file", type=Path, default=ec.CALIB_PATH)
    ap.add_argument("--tolerance", type=float, default=0.5, help="lower = stricter")
    ap.add_argument("--look-up-max", type=float, default=0.35, help="MediaPipe eyeLookUp above this = looking up")
    ap.add_argument("--look-down-max", type=float, default=0.5, help="MediaPipe eyeLookDown above this = looking down")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long (0 = only on Esc)")
    ap.add_argument("--save-video", type=Path, default=None,
                    help="also save the frames as this .mp4 (as captured, one per CSV row) for 6_gradcam.py")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    a = ap.parse_args()

    cal = ec.load_cal(a.calib_file)
    if cal is None:
        sys.exit(f"No calibration at {a.calib_file}. Run: python eye_contact.py --recalibrate --max-seconds 2")
    tracker = ec.GazeTracker()
    clf = LiveClassifier(cal, a.tolerance, look_up_max=a.look_up_max, look_down_max=a.look_down_max)
    cap = ec.open_capture(a.device, a.width, a.height)
    if not cap.isOpened():
        sys.exit("Cannot open the webcam (is another program using it?)")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    frames, t0, last_report, fps, t_prev = 0, time.monotonic(), 0.0, 0.0, time.monotonic()
    writer = None
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        wr.writeheader()
        while True:
            elapsed = time.monotonic() - t0
            if a.seconds and elapsed >= a.seconds:
                break
            ok, img = cap.read()
            if not ok:
                break
            if a.save_video:          # before the mirror, which 6_gradcam.py applies when reading
                if writer is None:
                    writer = cv2.VideoWriter(str(a.save_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 30.0, (img.shape[1], img.shape[0]))
                writer.write(img)
            img = cv2.flip(img, 1)
            f = tracker.process(img, (time.monotonic() - ec.CLOCK0) * 1000)
            look = (tracker.look_up, tracker.look_down) if f else (0.0, 0.0)
            out = clf.update(f, elapsed, *look)
            # Same scale as 4_inference.py's calibrated geometric, so the dashboard's angle charts work.
            yaw, pitch = (out["nx"] * 40.0, -out["ny"] * 25.0) if out["face"] else (0.0, 0.0)
            wr.writerow(dict(frame=frames, timestamp_s=round(elapsed, 3), pitch_deg=round(pitch, 2),
                             yaw_deg=round(yaw, 2), deviation_deg=round(math.hypot(pitch, yaw), 2),
                             eye_contact=int(out["contact"]), prob="", cutoff="",
                             direction="NO FACE" if not out["face"] else "" if out["contact"] else out["direction"],
                             dist=round(out["dist"], 3) if out["face"] else "", tolerance=a.tolerance,
                             look_up=round(look[0], 3), look_down=round(look[1], 3)))
            frames += 1

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            cv2.imshow(WINDOW, draw(img, out, tracker.iris_px if f else None, fps, elapsed, frames))
            if frames == 1:                               # bring the window in front of the browser
                try:
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
                except cv2.error:
                    pass
            if elapsed - last_report >= 0.5:
                print(f"REC {elapsed:.1f} {frames}", flush=True)
                last_report = elapsed
            if cv2.waitKey(1) == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    cap.release()
    if writer is not None:
        writer.release()
    tracker.close()
    cv2.destroyAllWindows()
    if frames == 0:
        sys.exit("No frames were recorded")
    print(f"saved -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
