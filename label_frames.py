"""
Hand-label sampled video frames as eye contact / looking away.

Shows N random frames from a video, one at a time. You press a key for each.
The model's answer is never shown, so your labels stay independent of it.
Writes the labels CSV that `5_metrics.py --labels` compares against a session
CSV from `4_inference.py` (same video) to get accuracy and Cohen's kappa.

Keys:
    C      = eye contact      (label 1)
    A      = looking away     (label 0)
    S      = skip / unsure / no face visible  (not written)
    B      = go back one frame
    Q/Esc  = stop early and save what is labelled so far

Usage:
    python label_frames.py path/to/video.mp4 --n 100
    python 4_inference.py --source path/to/video.mp4 --mode nitec --nitec-finetune
    python 5_metrics.py results/session_<ts>.csv --labels results/labels_video.csv
"""

import argparse
import csv
import random
from pathlib import Path

import cv2

RESULTS = Path(__file__).resolve().parent / "results"
KEYS = {ord("c"): 1, ord("a"): 0, ord("s"): None}


def grab_frames(video, wanted):
    """Read the video front to back and keep the wanted frames.

    Frame numbers count every frame read from 0, exactly like 4_inference.py,
    so the labels line up with the session CSV. Reading in order (instead of
    jumping to a frame) avoids seek errors on phone/glasses MP4s.
    """
    cap = cv2.VideoCapture(str(video))
    wanted, frames, idx = set(wanted), {}, 0
    while len(frames) < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            scale = 960 / frame.shape[1]  # shrink big glasses frames to fit the screen
            frames[idx] = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        idx += 1
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--n", type=int, default=100, help="frames to label (proposal: 50-100)")
    ap.add_argument("--seed", type=int, default=0, help="same seed = same frames for a second rater")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    wanted = sorted(random.Random(args.seed).sample(range(total), min(args.n, total)))
    print(f"Loading {len(wanted)} of {total} frames ...")
    frames = grab_frames(args.video, wanted)
    order = [f for f in wanted if f in frames]  # frame count can overstate real frames

    labels, i = {}, 0
    while i < len(order):
        f = order[i]
        img = frames[f].copy()
        done = sum(v is not None for v in labels.values())
        cv2.putText(img, f"frame {f}   [{i + 1}/{len(order)}]   labelled: {done}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(img, "C = eye contact   A = looking away   S = skip   B = back   Q = quit",
                    (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Label frames", img)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("b"):
            i = max(0, i - 1)
        elif key in KEYS:
            labels[f] = KEYS[key]
            i += 1
    cv2.destroyAllWindows()

    out = args.out or RESULTS / f"labels_{args.video.stem}.csv"
    out.parent.mkdir(exist_ok=True)
    rows = [(f, v) for f, v in sorted(labels.items()) if v is not None]
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "eye_contact"])
        w.writerows(rows)

    contact = sum(v for _, v in rows)
    print(f"Saved {len(rows)} labels ({contact} contact, {len(rows) - contact} away) -> {out}")


if __name__ == "__main__":
    main()
