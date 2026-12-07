"""
Shared gaze-estimation building blocks for the trained EfficientNet-B0 model.

Single source of truth for the eye crop, the image transform, and the
inference call, so 4_inference.py, 6_gradcam.py and 7_dashboard.py all
produce identical numbers on the same frame. Imported, never run directly.
"""

import math

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Iris landmarks (MediaPipe FaceMesh, refine_landmarks=True)
IRIS_LEFT  = [468, 469, 470, 471, 472]
IRIS_RIGHT = [473, 474, 475, 476, 477]

# Eye corner / lid landmarks (left eye)
EYE_L_INNER  = 133   # left eye inner corner
EYE_L_OUTER  = 33    # left eye outer corner
EYE_L_UPPER  = 159   # left upper eyelid centre
EYE_L_LOWER  = 145   # left lower eyelid centre

# Eye corner landmarks (other eye). Only the corners are needed: they are the
# reference and the scale for geometric_gaze(), and unlike the eyelids they do
# not move when the subject blinks or raises their brows.
EYE_R_INNER  = 362   # other eye inner corner
EYE_R_OUTER  = 263   # other eye outer corner

# Other eye's lids, needed only by tight_crop_eye(eye="R"). Verified on a real
# frame: 386 sits above and 374 below the two corner landmarks above.
EYE_R_UPPER  = 386
EYE_R_LOWER  = 374

# Landmark sets per eye, so _crop_box can frame either one identically.
_EYE_LANDMARKS = {
    "L": (EYE_L_INNER, EYE_L_OUTER, EYE_L_UPPER, EYE_L_LOWER, IRIS_LEFT),
    "R": (EYE_R_INNER, EYE_R_OUTER, EYE_R_UPPER, EYE_R_LOWER, IRIS_RIGHT),
}

# UnityEyes training images are used whole (2_dataset.py never crops them),
# and the eye's interior margin fills only ~20.8% of that 640x480 (4:3) frame
# -- measured directly from interior_margin_2d in the label JSON. A crop
# tightly bound to just the iris has a completely different composition
# (mostly eye, little surrounding face) and confuses the model.
EYE_WIDTH_FRACTION = 0.2077

# MPIIGaze's Normalized eye patches (36x60) are a TIGHT crop -- the eye
# spans most of the frame width, unlike UnityEyes' wide framing above.
# Estimated visually from sample patches (see mpiigaze_preprocess.py); MPIIGaze's
# own normalization also applies a head-pose-dependent zoom (dn/||er|| in the
# paper), which this fixed fraction only approximates -- close composition,
# not a pixel-exact match. Used only for checkpoints fine-tuned on MPIIGaze
# (gaze_model_v3_mpiigaze.pth), never for the UnityEyes-only model.
EYE_WIDTH_FRACTION_TIGHT = 0.8

TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _crop_box(frame, landmarks, h, w, width_fraction, aspect_ratio, eye="L"):
    """Shared box-compute/pad logic behind crop_eye() and tight_crop_eye().

    The box is centred on the eye socket (midpoint of the inner/outer
    corners and the upper/lower lids), NOT on the iris -- both source
    datasets keep the eyeball roughly fixed in frame and let the iris move
    within it, so iris displacement relative to the fixed socket is the
    gaze signal the model learns. Centring on the iris instead puts it
    dead-centre every frame and cancels the signal out.

    Near a frame edge the box is padded (replicated border) rather than
    clamped, so the eye stays centred in the crop instead of silently
    shifting off-centre.

    Returns (crop, iris_centre_px). iris_centre_px is still the iris
    centroid (not the box centre) -- callers use it as the overlay arrow's
    origin.
    """
    lm = landmarks
    inner, outer, upper, lower, iris = _EYE_LANDMARKS[eye]

    cx = int((lm[inner].x + lm[outer].x) / 2 * w)
    cy = int((lm[upper].y + lm[lower].y) / 2 * h)

    ix = int(np.mean([lm[i].x for i in iris]) * w)
    iy = int(np.mean([lm[i].y for i in iris]) * h)

    eye_w_px = abs(lm[outer].x - lm[inner].x) * w
    crop_w = max(int(eye_w_px / width_fraction), 40)
    crop_h = int(crop_w * aspect_ratio)

    x1, y1 = cx - crop_w // 2, cy - crop_h // 2
    x2, y2 = x1 + crop_w, y1 + crop_h

    pad_left   = max(0, -x1)
    pad_top    = max(0, -y1)
    pad_right  = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    if pad_left or pad_top or pad_right or pad_bottom:
        padded = cv2.copyMakeBorder(frame, pad_top, pad_bottom, pad_left, pad_right,
                                     cv2.BORDER_REPLICATE)
        x1, y1 = x1 + pad_left, y1 + pad_top
        crop = padded[y1:y1 + crop_h, x1:x1 + crop_w]
    else:
        crop = frame[y1:y2, x1:x2]

    return (None, (ix, iy)) if crop.size == 0 else (crop, (ix, iy))


def crop_eye(frame, landmarks, h, w):
    """Crop a region around the eye sized/framed to match UnityEyes' training
    composition, instead of a tight iris-centered square. See _crop_box()."""
    return _crop_box(frame, landmarks, h, w, EYE_WIDTH_FRACTION, aspect_ratio=0.75)


def tight_crop_eye(frame, landmarks, h, w, eye="L"):
    """Crop a region around the eye sized/framed to match MPIIGaze's
    Normalized composition (tight, eye-filling), for use with
    gaze_model_v3_mpiigaze.pth. See _crop_box().

    eye="R" frames the other eye identically. Mirror that crop to feed it to a
    model trained on left eyes -- checked against cropping the left eye out of
    a mirrored frame, the two agree to ~2/255 per pixel, so one landmark
    detection can serve both eyes instead of two."""
    return _crop_box(frame, landmarks, h, w, EYE_WIDTH_FRACTION_TIGHT,
                     aspect_ratio=36 / 60, eye=eye)


# A human eye cannot rotate anywhere near +-90 deg relative to the head, so any
# prediction beyond this is a broken model state or a degenerate crop, not a
# real measurement. Session comparison_20260725_120421 recorded 387/398 frames
# outside this range (median 590 deg, extremes -129157 to +16396) from an
# unidentifiable checkpoint, and those frames sat in the results set for two
# days silently corrupting the reported numbers. Flag them instead.
MAX_PLAUSIBLE_ANGLE_DEG = 90.0


class RollingSmoother:
    """Rolling-mean over the last `window` scalar scores (angular deviation
    or NITEC probability), to reduce single-frame decision flips caused by
    detection jitter/motion blur near the threshold boundary.

    This is exactly what Cohen's kappa penalizes: brief, noise-driven
    disagreements that don't reflect a real change in gaze behaviour. On a
    live comparison session, moving the fine-tuned NITEC checkpoint's
    threshold from a naive midpoint to a Youden's-J-optimal one raised kappa
    from 0.561 to 0.807 (isolated on identical frames); smoothing targets a
    different, complementary source of disagreement and is meant to be used
    together with that fix, not instead of it.

    window=1 disables smoothing (returns the raw value unchanged).
    """

    def __init__(self, window=5):
        from collections import deque
        self.window = max(1, window)
        self.buf = deque(maxlen=self.window)

    def update(self, value):
        """Feed one new raw score, return the smoothed value. Passing None
        (e.g. no face detected this frame) does not corrupt the window --
        it's simply skipped, and the smoothed value from the existing
        buffer is returned (or None if the buffer is still empty)."""
        if value is None:
            return sum(self.buf) / len(self.buf) if self.buf else None
        self.buf.append(value)
        return sum(self.buf) / len(self.buf)

    def reset(self):
        self.buf.clear()


def is_plausible_gaze(pitch_deg, yaw_deg):
    """True if a (pitch, yaw) prediction is physically possible for an eye.

    Callers should record this per frame and exclude implausible frames from
    scoring rather than dropping them silently -- the *rate* of implausible
    frames is itself a useful health signal for a checkpoint.
    """
    return (
        math.isfinite(pitch_deg)
        and math.isfinite(yaw_deg)
        and abs(pitch_deg) <= MAX_PLAUSIBLE_ANGLE_DEG
        and abs(yaw_deg) <= MAX_PLAUSIBLE_ANGLE_DEG
    )


@torch.no_grad()
def trained_gaze(model, crop_bgr):
    """Run the trained model on a BGR eye crop, return (pitch_deg, yaw_deg).

    Caller is responsible for un-mirroring the crop first if the source
    frame was flipped for display -- the model was trained on UnityEyes
    renders that were never mirrored, and eyes aren't left-right symmetric.
    """
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    t   = TRANSFORM(Image.fromarray(rgb)).unsqueeze(0)
    out = model(t)[0]
    return math.degrees(out[0].item()), math.degrees(out[1].item())
