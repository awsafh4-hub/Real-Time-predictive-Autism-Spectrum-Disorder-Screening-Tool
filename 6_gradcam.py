"""
Step 6 — Grad-CAM explainability for every learned model.

Grad-CAM (Selvaraju et al., 2017) colours the parts of the input image that
drove the model's decision for that frame (red/yellow = strong influence):
the eye-contact evidence when it says CONTACT, the looking-away evidence when
it says AWAY. If a model relies on real eye features, the heat sits on the
iris, pupil and eyelids rather than the background, hair or face edges
(Objective 3).

Models, each fed exactly the crop it gets in 4_inference.py:
  synthetic  EfficientNet-B0 gaze regressor (gaze_model_v3_bnfixed.pth, tight eye crop).
             It outputs angles, not a class: CONTACT = angle <= 15° (the project
             default), explained as "closer to the camera axis" (minus the squared
             angle); AWAY as "further from it".
  nitec      NITEC zero-shot, the authors' weights (RetinaFace face crop)
  nitec-ft   NITEC fine-tuned on own webcam captures (MediaPipe face crop)
  columbia   own ResNet-18 classifier (both tight eye crops)
Geometric has no neural network, so there is nothing for Grad-CAM to explain.

Frames: if results/labels_<video>.csv from label_frames.py exists (or --labels
is given), half are hand-labelled eye contact and half looking away; otherwise
they are evenly spaced through the video.

Usage:
    python 6_gradcam.py videos/P03_glasses.mp4 --n 6
    python 6_gradcam.py test.mp4 --models columbia nitec-ft

Output: results/gradcam/<video>_gradcam.png, one row per frame, one column per model.
"""

import argparse
import importlib
import math
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from finetune_nitec import EVAL_TRANSFORM, face_crop
from gaze_common import TRANSFORM, tight_crop_eye

inf = importlib.import_module("4_inference")   # leading digit: not importable by name

SCRIPT_DIR  = Path(__file__).parent
RESULTS     = SCRIPT_DIR / "results"
GRADCAM_DIR = RESULTS / "gradcam"
MODELS      = ["synthetic", "nitec", "nitec-ft", "columbia"]
DEV         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD   = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
CELL        = 224
SYNTH_THRESHOLD_DEG = 15.0   # project default eye-contact angle (CLAUDE.md conventions)
GREEN, RED  = (80, 220, 80), (80, 80, 255)


# ── Models: network, layer Grad-CAM reads, crop, to-tensor, decision rule ─────

def load(name):
    """Returns a dict describing how 4_inference.py runs this model."""
    if name == "synthetic":
        net = inf.build_trained(SCRIPT_DIR / "models" / "gaze_model_v3_bnfixed.pth").to(DEV)
        return dict(net=net, layer=net.features[-1],
                    # mirrored frame, tight crop, un-mirrored crop (as --crop tight)
                    crops=lambda f, lm, raw, lm_raw: [cv2.flip(c, 1)] if (c := tight_crop_eye(f, lm, *f.shape[:2])[0]) is not None else [],
                    tensor=lambda c: TRANSFORM(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))),
                    decide=lambda out: (f"angle {(a := math.degrees(out[0].norm().item())):.1f}°", a <= SYNTH_THRESHOLD_DEG),
                    target=lambda contact: (lambda o: -(o[0] ** 2 + o[1] ** 2)) if contact
                                           else (lambda o: o[0] ** 2 + o[1] ** 2))
    if name == "nitec":
        from nitec.utils import transformations
        pipe = inf.build_nitec(finetune=False)

        def retina_crop(f, lm, raw, lm_raw):
            found = pipe.detector(f)
            faces = [x for x in (found if found is not None else []) if x[2] >= 0.7]   # NITEC's own 0.7 rule
            if not faces:
                return []
            b = max(faces, key=lambda x: x[2])[0]
            x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
            return [cv2.resize(f[y1:int(b[3]), x1:int(b[2])], (224, 224))]
        return dict(net=pipe.model, layer=pipe.model.layer4, crops=retina_crop,
                    tensor=lambda c: transformations(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)),
                    decide=lambda out: (f"p={(p := torch.sigmoid(out)[:, 1].mean().item()):.2f}", p >= 0.5),
                    target=lambda contact: ClassifierOutputTarget(int(contact)))
    if name == "nitec-ft":
        net = inf.FineTunedNitecPipeline(inf.NITEC_FINETUNE_PATH, DEV).model
        return dict(net=net, layer=net.layer4,
                    crops=lambda f, lm, raw, lm_raw: [c] if (c := face_crop(f, lm, *f.shape[:2])) is not None else [],
                    tensor=lambda c: EVAL_TRANSFORM(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)),
                    decide=lambda out: (f"p={(p := torch.softmax(out, 1)[:, 1].mean().item()):.2f}", p >= 0.5),
                    target=lambda contact: ClassifierOutputTarget(int(contact)))
    if name == "columbia":
        net, cutoff = inf.build_columbia()

        def both_eyes(f, lm, raw, lm_raw):
            # un-mirrored frame; other eye mirrored, as columbia_prepare.py --crop eye2
            h, w = raw.shape[:2]
            left, right = tight_crop_eye(raw, lm_raw, h, w)[0], tight_crop_eye(raw, lm_raw, h, w, eye="R")[0]
            return [c for c in (left, None if right is None else cv2.flip(right, 1)) if c is not None]
        return dict(net=net, layer=net.layer4, crops=both_eyes,
                    tensor=lambda c: inf.COLUMBIA_T(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)),
                    # same rule as 4_inference.py: mean of both eyes vs the checkpoint's cutoff
                    decide=lambda out: (f"p={(p := torch.softmax(out, 1)[:, 1].mean().item()):.2f} (cut {cutoff:.3f})", p >= cutoff),
                    target=lambda contact: ClassifierOutputTarget(int(contact)))
    raise ValueError(name)


def explain(m, crops):
    """Heatmaps (one per crop) for the model's own decision, drawn on exactly the
    image the model saw. Returns (overlays, score text, decided contact)."""
    batch = torch.stack([m["tensor"](c) for c in crops]).to(DEV)
    with torch.no_grad():
        text, contact = m["decide"](m["net"](batch))
    with GradCAM(model=m["net"], target_layers=[m["layer"]]) as cam:
        heat = cam(input_tensor=batch, targets=[m["target"](contact)] * len(crops))
    seen = np.clip(batch.cpu().numpy().transpose(0, 2, 3, 1) * STD + MEAN, 0, 1).astype(np.float32)
    overlays = [cv2.cvtColor(show_cam_on_image(s, hm, use_rgb=True), cv2.COLOR_RGB2BGR)
                for s, hm in zip(seen, heat)]
    return overlays, text, contact


# ── Picture building ──────────────────────────────────────────────────────────

def label(img, text, y, colour=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (2, y - th - 4), (10 + tw, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)


def cell(name, overlays, score_text, contact):
    width = CELL * (2 if name == "columbia" else 1)
    if not overlays:
        img = np.full((CELL, width, 3), 60, np.uint8)
        label(img, "no face / crop", CELL // 2)
    else:
        img = np.hstack([cv2.resize(o, (width // len(overlays), CELL)) for o in overlays])
        img = cv2.resize(img, (width, CELL))
        label(img, score_text, CELL - 10)
        label(img, "CONTACT" if contact else "AWAY", 40, GREEN if contact else RED)
    label(img, name, 18)
    return img


def pick_frames(total, n, labels_csv):
    if labels_csv and labels_csv.exists():
        lab = pd.read_csv(labels_csv)
        rng = random.Random(0)
        picks = {}
        for value in (1, 0):
            frames = lab.loc[lab["eye_contact"] == value, "frame"].tolist()
            picks.update({f: value for f in rng.sample(frames, min(n // 2 or 1, len(frames)))})
        return dict(sorted(picks.items()))
    return {int(f): None for f in np.linspace(0, total - 1, n + 2)[1:-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--n", type=int, default=6, help="frames to explain (default 6)")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--labels", type=Path, default=None,
                    help="hand labels to pick frames from (default results/labels_<video>.csv)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    labels_csv = args.labels or RESULTS / f"labels_{args.video.stem}.csv"
    wanted = pick_frames(total, args.n, labels_csv)
    print(f"Frames {list(wanted)} "
          f"({'hand-labelled, from ' + labels_csv.name if labels_csv.exists() else 'evenly spaced'})")

    # Read in order (no seeking) so frame numbers match 4_inference.py and label_frames.py.
    raws, idx = {}, 0
    while len(raws) < len(wanted):
        ok, f = cap.read()
        if not ok:
            break
        if idx in wanted:
            raws[idx] = f
        idx += 1
    cap.release()

    models = {name: load(name) for name in args.models}
    landmarker = inf.build_face_landmarker()

    def landmarks(img):
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        return res.face_landmarks[0] if res.face_landmarks else None

    rows = []
    for frame_no, raw in raws.items():
        frame = cv2.flip(raw, 1)                     # 4_inference.py mirrors every frame
        lm, lm_raw = landmarks(frame), landmarks(raw)
        thumb = cv2.resize(frame, (int(frame.shape[1] * CELL / frame.shape[0]), CELL))
        label(thumb, f"frame {frame_no}", 18)
        hand = wanted[frame_no]
        if hand is not None:
            label(thumb, f"hand label: {'CONTACT' if hand else 'AWAY'}", CELL - 10,
                  GREEN if hand else RED)
        cells = [thumb]
        for name, m in models.items():
            crops = m["crops"](frame, lm, raw, lm_raw) if lm is not None else []
            overlays, score, contact = explain(m, crops) if crops else ([], "", False)
            cells.append(cell(name, overlays, score, contact))
            print(f"  frame {frame_no:>6}  {name:<9} "
                  f"{(score + ('  CONTACT' if contact else '  AWAY')) if crops else 'no face'}")
        rows.append(np.hstack(cells))

    landmarker.close()
    if not rows:
        raise SystemExit("No frames could be read from the video.")
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    out = GRADCAM_DIR / f"{args.video.stem}_gradcam.png"
    cv2.imwrite(str(out), np.vstack(rows))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
