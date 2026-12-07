"""
Step 4 - Eye-contact detection on webcam or video file.

Four gaze/eye-contact modes (set with --mode):

  geometric   Iris-position ratio from MediaPipe landmarks.
              Works immediately, no model download needed.
              Accurate enough for eye-contact YES/NO detection.  [DEFAULT]

  l2cs        L2CS-Net pre-trained model (ResNet-50, Gaze360).
              Requires downloading weights - see instructions below.
              More accurate pitch/yaw values.

  trained     Custom EfficientNet-B0 trained on UnityEyes.
              Requires running 3_train.py first. Known limitation: trained
              purely on synthetic images, exhibits a sim-to-real domain gap
              on live webcam video (see project notes) -- use --calibrate to
              partially correct for it, or prefer geometric/nitec for demos.

  nitec       Pretrained NITEC classifier (Hempel et al., WACV 2024) --
              ResNet-18 trained on real hand-annotated ego-vision eye-contact
              footage. The eye-contact decision (--threshold ignored, uses
              NITEC's own 0.5 confidence cutoff) comes from NITEC's own face
              detection (RetinaFace) + binary classifier. NITEC itself has no
              angle output (it was never trained on pitch/yaw labels), so
              pitch_deg/yaw_deg in the CSV come from running the geometric
              MediaPipe estimator on the same frame purely for reference --
              they do NOT drive the eye-contact decision in this mode.
              Requires `pip install nitec "face_detection@git+
              https://github.com/elliottzheng/face-detection"` and the
              pretrained weights at models/nitec_rs18_e20.pth (download from
              https://github.com/thohemp/nitec's linked Google Drive).

Usage:
    python 4_inference.py --source 0                     # webcam, geometric mode
    python 4_inference.py --source video.mp4             # video file
    python 4_inference.py --source 0 --mode l2cs         # L2CS mode
    python 4_inference.py --source 0 --mode nitec         # NITEC mode
    python 4_inference.py --source 0 --threshold 12      # tighter threshold

To use L2CS mode:
    1. Download weights from the L2CS-Net GitHub releases:
       https://github.com/Ahmednull/L2CS-Net/releases
       File: L2CSNet_gaze360.pkl
    2. Place in:  FYP_Pipeline/models/L2CSNet_gaze360.pkl
    3. Run:  python 4_inference.py --source 0 --mode l2cs

Outputs:
    results/session_<timestamp>.csv
    Live OpenCV window - press Q to quit.
"""

import argparse
import csv
import json
import math
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import cv2
import mediapipe as mp
import numpy as np
import torch

from gaze_common import (
    IRIS_LEFT, IRIS_RIGHT,
    EYE_L_INNER, EYE_L_OUTER, EYE_L_UPPER, EYE_L_LOWER,
    EYE_R_INNER, EYE_R_OUTER,
    crop_eye, tight_crop_eye, trained_gaze,
    is_plausible_gaze, MAX_PLAUSIBLE_ANGLE_DEG,
    RollingSmoother,
)

# Rolling-mean window (frames) applied to the decision score (angular
# deviation or NITEC probability) before thresholding, in both calibration
# and live use. 1 disables smoothing. See RollingSmoother in gaze_common.py.
SMOOTH_WINDOW = 5

# Which eye-crop composition "trained" mode uses -- "wide" (default) matches
# UnityEyes' framing for models/gaze_model.pth; "tight" matches MPIIGaze's
# Normalized framing for models/gaze_model_v3_mpiigaze.pth. Set via
# set_crop_mode(), called from --crop in __main__ below. compare_modes.py
# reads CROP_FN directly rather than calling crop_eye() itself.
CROP_FNS = {"wide": crop_eye, "tight": tight_crop_eye}

# columbia mode: same eval transform columbia_train.py used, imported lazily
# inside the mode branch would re-import per frame, so bind it once here.
from torchvision import transforms as _tv_transforms

COLUMBIA_T = _tv_transforms.Compose([
    _tv_transforms.ToPILImage(),
    _tv_transforms.Resize((224, 224)),
    _tv_transforms.ToTensor(),
    _tv_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
CROP_FN = crop_eye


CROP_MODE = "wide"


def set_crop_mode(name: str):
    global CROP_FN, CROP_MODE
    CROP_FN = CROP_FNS[name]
    CROP_MODE = name   # recorded into each session manifest by compare_modes.py


SCRIPT_DIR = Path(__file__).parent
MODEL_PATH = SCRIPT_DIR / "models" / "gaze_model.pth"
L2CS_PATH  = SCRIPT_DIR / "models" / "L2CSNet_gaze360.pkl"
NITEC_PATH = SCRIPT_DIR / "models" / "nitec_rs18_e20.pth"
NITEC_FINETUNE_PATH = SCRIPT_DIR / "models" / "nitec_finetune_trackA.pth"
RESULTS    = SCRIPT_DIR / "results"
RESULTS.mkdir(exist_ok=True)

# Face landmarker model
FACE_MODEL_PATH = SCRIPT_DIR / "models" / "face_landmarker.task"
FACE_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


# ── MediaPipe face landmarker ─────────────────────────────────────────────────

def ensure_face_model():
    if FACE_MODEL_PATH.exists():
        return
    FACE_MODEL_PATH.parent.mkdir(exist_ok=True)
    print("Downloading MediaPipe face landmarker (~28 MB) …")
    urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
    print(f"Saved -> {FACE_MODEL_PATH}")


def build_face_landmarker():
    ensure_face_model()
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        # Needed for head yaw/pitch (see head_pose_from_matrix below), used by
        # the dot-based geometric calibration to compensate for head movement.
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(opts)


# ── Mode 1: Geometric iris gaze (no model needed) ────────────────────────────

def _eye_gaze(lm, iris_ids, inner_id, outer_id):
    """(pitch, yaw) in degrees for one eye, or None if the eye is degenerate.

    Both axes are normalised by eye WIDTH -- the inter-corner distance -- and
    measured from the midpoint between the two corners. The corners are the
    only landmarks here that stay put when the subject blinks or raises their
    brows, which is what makes the vertical channel mean "where the iris is"
    rather than "how open the eye is". See geometric_gaze() for why that
    matters.
    """
    inner_x, inner_y = lm[inner_id].x, lm[inner_id].y
    outer_x, outer_y = lm[outer_id].x, lm[outer_id].y

    eye_w = abs(outer_x - inner_x)
    if eye_w < 1e-4:
        return None

    iris_x = np.mean([lm[i].x for i in iris_ids])
    iris_y = np.mean([lm[i].y for i in iris_ids])

    mid_x = (inner_x + outer_x) / 2.0
    mid_y = (inner_y + outer_y) / 2.0

    norm_x = (iris_x - mid_x) / eye_w   # -0.5 = inner edge, +0.5 = outer edge
    norm_y = (iris_y - mid_y) / eye_w   # same scale, so the two are comparable

    yaw   =  norm_x * 40.0
    pitch = -norm_y * 25.0
    return pitch, yaw


def geometric_gaze(landmarks, h, w):
    """
    Estimate gaze from iris position relative to the eye corners, averaged
    over both eyes. Returns (pitch_deg, yaw_deg).

    The vertical axis used to be normalised by the eyelid gap
    ((iris_y - upper_lid_y) / eye_height). That made pitch track how open the
    eye was rather than where it was pointing: raising the brows lifts the
    upper lid, which inflates numerator and denominator together and drags
    the ratio toward 0.5. In practice eye contact only registered when the
    brows were raised into whatever posture calibration happened to capture,
    and a blink -- eye_height near zero -- sent pitch past 1000 degrees.

    Normalising both axes by eye width fixes both symptoms at once, because
    the inter-corner distance is unaffected by blinks and brow movement.
    Measured over the 4,771 labelled frames in results/capture_*, with the
    offset fitted on a held-out 4-second window the way calibrate() does:
    ROC-AUC 0.840 -> 0.945, best-threshold accuracy 0.79 -> 0.91, and peak
    |pitch| 1026 deg -> 19 deg.

    The single-eye yaw formula is algebraically unchanged (verified equal to
    1.7e-13). yaw_deg still moves, though, because this now averages both
    eyes -- so geometric numbers are not comparable across this change, in
    either channel. compare_modes.py and validate_capture.py both call this.

    h and w are unused -- landmarks are already in normalised coords -- but
    kept in the signature for the existing call sites.
    """
    lm = landmarks
    eyes = [
        _eye_gaze(lm, IRIS_LEFT,  EYE_L_INNER, EYE_L_OUTER),
        _eye_gaze(lm, IRIS_RIGHT, EYE_R_INNER, EYE_R_OUTER),
    ]
    eyes = [e for e in eyes if e is not None]
    if not eyes:
        return 0.0, 0.0

    pitch = float(np.mean([e[0] for e in eyes]))
    yaw   = float(np.mean([e[1] for e in eyes]))
    return pitch, yaw


# ── Mode 1b: Geometric with dot + head calibration (ported from the ASD demo,
# Desktop/testiris/eye_contact_portable/eye_contact.py -- same maths, shown
# live to an audience 2026-09-23) ────────────────────────────────────────────
#
# geometric_gaze() above stays untouched (compare_modes.py, benchmark_geometric.py
# and validate_capture.py call it directly). This is a separate, opt-in path used
# only by 4_inference.py's own --mode geometric --calibrate: instead of one
# "stare at the camera" snapshot, it shows 5 dots (centre + 4 edges) so the
# fitted tolerance matches how far you actually have to look before it's not
# contact, then has you move your HEAD while staring at the centre dot so head
# movement while still looking at the camera can be subtracted out.

GEOMETRIC_TOLERANCE_DEFAULT = 0.6   # fraction of the calibrated LEFT/RIGHT/UP/DOWN distance that still counts as contact
HEAD_MAX_YAW, HEAD_MAX_PITCH = 40.0, 35.0   # head angle (deg) beyond which it's "away" regardless of iris position


def head_pose_from_matrix(transformation_matrixes):
    """Head (yaw, pitch) in degrees from MediaPipe's facial transform matrix."""
    if not transformation_matrixes:
        return 0.0, 0.0
    m = np.asarray(transformation_matrixes[0])[:3, :3]
    r = m / (np.linalg.norm(m[:, 0]) + 1e-9)
    hy = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    hp = math.degrees(math.asin(float(np.clip(-r[1, 2], -1.0, 1.0))))
    return hy, hp


def _eye_axis_offset(pts, iris_ids, c1_id, c2_id):
    """Iris offset along/across the eye-corner axis, in eye-width units --
    robust to head roll (the old x/y ratio in _eye_gaze isn't). pts is
    landmarks in PIXEL coordinates (fixes aspect ratio); None if degenerate."""
    c1, c2 = pts[c1_id], pts[c2_id]
    axis = c2 - c1
    width = float(np.hypot(*axis))
    if width < 4.0:
        return None
    u = axis / width
    if u[0] < 0:      # same image direction for both eyes
        u = -u
    v = np.array([-u[1], u[0]])
    iris = np.mean([pts[i] for i in iris_ids], axis=0)
    off = iris - (c1 + c2) / 2.0
    return float(off @ u) / width, float(off @ v) / width


def geometric_features(landmarks, h, w, transformation_matrixes=None):
    """(ex, ey, hy, hp): iris offset along/across the eye axis (eye-width
    units), averaged over both eyes, plus head yaw/pitch in degrees."""
    pts = np.array([[p.x * w, p.y * h] for p in landmarks])
    offs = [o for o in (
        _eye_axis_offset(pts, IRIS_LEFT, EYE_L_INNER, EYE_L_OUTER),
        _eye_axis_offset(pts, IRIS_RIGHT, EYE_R_INNER, EYE_R_OUTER),
    ) if o is not None]
    ex = float(np.mean([o[0] for o in offs])) if offs else 0.0
    ey = float(np.mean([o[1] for o in offs])) if offs else 0.0
    hy, hp = head_pose_from_matrix(transformation_matrixes)
    return ex, ey, hy, hp


def _robust_std(a):
    a = np.asarray(a, float)
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) + 1e-9


def _head_gain(eye_off, head_dev, warn, name):
    """Slope of iris offset vs head angle while the eyes stay on the lens (0 if unreliable)."""
    if len(eye_off) < 30 or np.std(head_dev) < 3.0:
        warn.append(f"head {name}: head barely moved during the HEAD step - head compensation off")
        return 0.0
    var = float(np.var(head_dev))
    slope = float(np.mean((head_dev - head_dev.mean()) * (eye_off - eye_off.mean())) / var)
    r2 = float(np.corrcoef(head_dev, eye_off)[0, 1] ** 2)
    if r2 < 0.25:
        warn.append(f"head {name}: no clear link between head angle and iris offset (r2={r2:.2f}) "
                    "- head compensation off")
        return 0.0
    return float(np.clip(slope, -0.05, 0.05))


def fit_geometric_calibration(samples, head=None, use_head=True, per_side=True):
    """samples[name] -> N x 4 array of (ex, ey, hy, hp) while looking at that
    target. head -> N x 4 array recorded while moving the head with the eyes
    held on the centre dot."""
    S = {k: np.asarray(v, float) for k, v in samples.items()}
    ctr = S["CENTER"]
    c_hy, c_hp = float(np.median(ctr[:, 2])), float(np.median(ctr[:, 3]))
    warn = []
    gx = gy = 0.0
    if use_head and head is not None:
        H = np.asarray(head, float)
        gx = _head_gain(H[:, 0], H[:, 2] - c_hy, warn, "left/right")
        gy = _head_gain(H[:, 1], H[:, 3] - c_hp, warn, "up/down")

    def comp(A):
        return np.c_[A[:, 0] - gx * (A[:, 2] - c_hy), A[:, 1] - gy * (A[:, 3] - c_hp)]

    C = {k: np.median(comp(v), axis=0) for k, v in S.items()}
    cx, cy = C["CENTER"]
    cc = comp(ctr)
    noise = (_robust_std(cc[:, 0]), _robust_std(cc[:, 1]))

    def axis(neg_name, pos_name, i, min_snr, what):
        dn, dp = C[neg_name][i] - C["CENTER"][i], C[pos_name][i] - C["CENTER"][i]
        one_sided = not (dn < 0 < dp or dp < 0 < dn)
        if dn < 0 < dp:
            neg, pos, nl, pl = -dn, dp, neg_name, pos_name
        elif dp < 0 < dn:
            neg, pos, nl, pl = -dp, dn, pos_name, neg_name
        else:
            warn.append(f"{what}: {neg_name} and {pos_name} moved the iris the same way - recalibrate")
            neg = pos = max(abs(dn), abs(dp))
            nl, pl = neg_name, pos_name
        if per_side:
            floor = 0.5 * max(neg, pos)   # one noisy side must not become hypersensitive
            neg, pos = max(neg, floor), max(pos, floor)
        else:
            neg = pos = (neg + pos) / 2.0
        valid = max(neg, pos) >= min_snr * noise[i]
        # Only the vertical axis is ever switched off (geometric_gaze_scores); left/right is always used.
        effect = f"{what} ignored" if what == "vertical" else f"{what} unreliable, still used"
        if valid and one_sided:
            # Only one direction was measured: mirroring it gave a tiny range that called most of P06/P08's
            # frames UP or DOWN (fixed 12 Nov 2026). MediaPipe's look-up/down rule still covers that axis.
            valid = False
            warn.append(f"{what}: only one direction measured - {effect}")
        elif not valid:
            warn.append(f"{what}: eye movement too small vs noise - {effect} "
                        "(sit closer, better light, or make the dots further apart)")
        return dict(neg=float(neg), pos=float(pos), neg_label=nl, pos_label=pl, valid=bool(valid))

    ax_x = axis("LEFT", "RIGHT", 0, 4.0, "horizontal")
    ax_y = axis("UP", "DOWN", 1, 3.0, "vertical")
    return dict(
        c_ex=float(cx), c_ey=float(cy), c_hy=c_hy, c_hp=c_hp,
        gx=gx, gy=gy, x=ax_x, y=ax_y,
        noise=[float(noise[0]), float(noise[1])], warnings=warn,
    )


def geometric_gaze_scores(cal, ex, ey, hy, hp):
    """Normalised offsets: 1.0 == exactly on the calibrated LEFT/RIGHT/UP/DOWN target."""
    dx = (ex - cal["gx"] * (hy - cal["c_hy"])) - cal["c_ex"]
    dy = (ey - cal["gy"] * (hp - cal["c_hp"])) - cal["c_ey"]
    nx = dx / (cal["x"]["pos"] if dx >= 0 else cal["x"]["neg"])
    ny = dy / (cal["y"]["pos"] if dy >= 0 else cal["y"]["neg"]) if cal["y"]["valid"] else 0.0
    return float(nx), float(ny)


def _fit_text(frame, text, y, color, scale, thick):
    """putText at x=20, shrinking the font until the line fits inside the frame."""
    w = frame.shape[1]
    while scale > 0.3 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > w - 40:
        scale -= 0.05
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def run_geometric_calibration(cap, landmarker, win="Calibration - press Q to skip", use_head=True):
    """~35s dot calibration: look at 5 on-screen dots (CENTER, LEFT, RIGHT, UP,
    DOWN), then keep your eyes on the centre dot while moving your head. Returns
    a cal dict (fit_geometric_calibration) or None if aborted / face not found.
    """
    READY, MIN_N = 1.5, 20
    plan = [
        ("CENTER", 3.0, (0.50, 0.50), "Look at the CENTRE dot"),
        ("LEFT",   3.0, (0.06, 0.50), "Look at the LEFT dot - move only your eyes"),
        ("RIGHT",  3.0, (0.94, 0.50), "Look at the RIGHT dot - move only your eyes"),
        ("UP",     3.0, (0.50, 0.08), "Look at the TOP dot - move only your eyes"),
        ("DOWN",   3.0, (0.50, 0.92), "Look at the BOTTOM dot - move only your eyes"),
    ]
    if use_head:
        plan.append(("HEAD", 8.0, (0.50, 0.50),
                     "Keep your EYES on the centre dot, slowly turn/tilt your HEAD"))

    print("\n=== Calibration (geometric, dot-based) ===")
    print("Follow the dot and instructions on screen.\n")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    _beep()

    freq = cv2.getTickFrequency()
    samples = {}
    for name, dur, (fx, fy), msg in plan:
        if samples:   # beep on every gaze change after the first step
            _beep()
        buf, t0, aborted = [], cv2.getTickCount(), False
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            el = (cv2.getTickCount() - t0) / freq
            sampling = el >= READY

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect(mp_img)
            f = None
            if result.face_landmarks:
                lm = result.face_landmarks[0]
                f = geometric_features(lm, h, w, result.facial_transformation_matrixes)

            if sampling and f is not None:
                buf.append(f)
            if el >= READY + dur and len(buf) >= MIN_N:
                break
            if el > READY + 3 * dur and len(buf) < MIN_N:
                print(f"Calibration failed: face not seen during {name}. Check light/position.")
                cv2.destroyWindow(win)
                return None

            cv2.circle(frame, (int(fx * w), int(fy * h)), 16, (0, 255, 255), -1)
            if not sampling:   # gaze-change alert: flashing banner during the get-ready gap
                if int(el * 4) % 2 == 0:
                    _fit_text(frame, f"CHANGE GAZE -> {name}", 120, (0, 0, 255), 1.1, 3)
            _fit_text(frame, msg, 40, (0, 220, 255), 0.8, 2)
            status = "get ready..." if not sampling else "hold..."
            _fit_text(frame,
                      f"{status} {name}  {max(0.0, READY + dur - el):.0f}s  face:{'yes' if f else 'NO'}",
                      80, (255, 255, 255), 0.6, 1)
            cv2.imshow(win, frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                aborted = True
                break
        if aborted:
            cv2.destroyWindow(win)
            return None
        samples[name] = buf

    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
    cv2.destroyWindow(win)
    head = samples.pop("HEAD", None)
    cal = fit_geometric_calibration(samples, head, use_head)
    for wmsg in cal["warnings"]:
        print("  WARNING:", wmsg)
    print("Calibration done.\n")
    return cal


# ── Mode 2: L2CS-Net ─────────────────────────────────────────────────────────

def build_l2cs():
    if not L2CS_PATH.exists():
        raise FileNotFoundError(
            f"L2CS weights not found at {L2CS_PATH}\n"
            "Download L2CSNet_gaze360.pkl from:\n"
            "  https://github.com/Ahmednull/L2CS-Net/releases\n"
            f"Place it at: {L2CS_PATH}"
        )
    try:
        from l2cs import Pipeline
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipeline = Pipeline(weights=L2CS_PATH, arch="ResNet50", device=device)
        print(f"L2CS-Net loaded on {device}")
        return pipeline
    except Exception as e:
        raise RuntimeError(f"Failed to load L2CS: {e}")


# ── Mode 4: NITEC (pretrained, real-data eye-contact classifier) ────────────

class _FineTuneResult:
    """Minimal stand-in for nitec's NITECResultContainer -- just enough for
    the call sites that do `if results.results.shape[0] > 0:`, then
    `float(results.results[0])` and `results.bboxes[0]`."""
    def __init__(self, prob, bbox=None):
        import numpy as np
        self.results = np.array([prob]) if prob is not None else np.empty(0)
        self.bboxes = np.array([bbox]) if bbox is not None else np.empty((0, 4))


class FineTunedNitecPipeline:
    """Same predict(frame, landmarks, h, w) -> results.results interface as
    nitec's own NITEC_Classifier, but crops faces with the exact function
    finetune_nitec.py trained against (MediaPipe landmarks, 30% margin)
    instead of NITEC_Classifier's built-in RetinaFace detector.

    Necessary because the two crops disagree: NITEC_Classifier.predict()
    crops straight from RetinaFace's box with no padding, while
    finetune_nitec.py's face_crop() pads a MediaPipe landmark bbox by 30%.
    Feeding the fine-tuned checkpoint a differently-framed face than it was
    trained on is a real train/inference mismatch, not a calibration
    problem -- live testing after fine-tuning showed the contact/away
    probability gap in the wrong direction (contact < away), which this
    fixes by keeping both sides identical.

    Takes landmarks as a parameter rather than running its own detection: an
    earlier version built a second, independent build_face_landmarker()
    instance internally, so every frame was hitting MediaPipe's face mesh
    TWICE per loop iteration (once here, once in the caller for the on-screen
    reference angle). That produced visibly corrupted geometric-angle output
    (calibration offsets around 70 degrees instead of the usual single
    digits) -- two concurrent Tasks instances stepping on each other's
    delegate state. Reusing the landmarks the caller already computed fixes
    both the crash risk and the interference.
    """

    def __init__(self, weights_path, device):
        from nitec.model import ResNet
        from torchvision.models.resnet import BasicBlock
        from finetune_nitec import face_crop, EVAL_TRANSFORM

        self.face_crop = face_crop
        self.transform = EVAL_TRANSFORM
        self.device = device
        self.model = ResNet(BasicBlock, [2, 2, 2, 2], 2)
        state = torch.load(weights_path, map_location="cpu")
        self.model.load_state_dict(state.get("model_state_dict", state))
        self.model.to(device).eval()

    def predict(self, frame, landmarks, h, w):
        if landmarks is None:
            return _FineTuneResult(None)

        # Same bbox math as face_crop() (margin 0.3), computed separately
        # only so the overlay can draw it -- the model input still goes
        # through the real face_crop() below, this is cosmetic only.
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        bw, bh = x2 - x1, y2 - y1
        bbox = (max(0, x1 - bw * 0.3), max(0, y1 - bh * 0.3),
                min(w, x2 + bw * 0.3), min(h, y2 + bh * 0.3))

        crop = self.face_crop(frame, landmarks, h, w)
        if crop is None:
            return _FineTuneResult(None)

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        x = self.transform(crop_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            prob = torch.softmax(self.model(x), dim=1)[0, 1].item()
        return _FineTuneResult(prob, bbox)


def build_columbia(path=None):
    """The student's own classifier: ResNet-18 (ImageNet init) trained by
    columbia_train.py on Columbia Gaze tight eye crops, split by person.

    Returns (model, cutoff). The cutoff comes from the checkpoint's .json --
    fitted on the held-out Columbia val people, and it transferred almost
    unchanged to the recorded webcam captures (0.0274 -> 0.0313), so it is a
    usable default rather than a number that needs re-deriving every session.
    """
    path = Path(path or SCRIPT_DIR / "models" / "columbia_classifier_loose_noblur_eye2.pth")
    if not path.exists():
        raise FileNotFoundError(f"Columbia classifier not found at {path}\n"
                                "(run columbia_prepare.py --crop eye, then columbia_train.py)")
    from torchvision import models as tvm
    model = tvm.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 2)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    # Both eyes are averaged, so use the both-eye cutoff; "cutoff" is the per-eye figure.
    cutoff = float(meta.get("cutoff_both_eyes", meta.get("cutoff", 0.5)))
    print(f"Columbia classifier loaded on {device} (tight eye crop, "
          f"val AUC {meta.get('val_auc', float('nan')):.3f}, cutoff {cutoff:.4f})")
    return model, cutoff


def build_nitec(finetune=False):
    path = NITEC_FINETUNE_PATH if finetune else NITEC_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"NITEC weights not found at {path}\n"
            f"(finetune={finetune})"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if finetune:
        pipeline = FineTunedNitecPipeline(path, device)
        print(f"NITEC fine-tuned (Track A) loaded on {device} "
              f"(MediaPipe-landmark crop, matches training)")
        return pipeline
    try:
        from nitec import NITEC_Classifier
        pipeline = NITEC_Classifier(weights=path, device=device)
        print(f"NITEC zero-shot loaded on {device}")
        return pipeline
    except Exception as e:
        raise RuntimeError(f"Failed to load NITEC: {e}")


# ── Mode 3: Custom trained model ─────────────────────────────────────────────

def build_trained(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Run 3_train.py first."
        )
    import torch.nn as nn
    from torchvision import models
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(1280, 2),
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    print(f"Custom model loaded from {model_path}")
    return model


# crop_eye() / trained_gaze() / TRANSFORM / EYE_WIDTH_FRACTION now live in
# gaze_common.py (imported above) so 4_inference.py, 6_gradcam.py and
# 7_dashboard.py all produce identical numbers on the same frame.


# ── Overlay ───────────────────────────────────────────────────────────────────

def draw_overlay(frame, pitch, yaw, dev, contact, threshold, mode, direction=""):
    h, w   = frame.shape[:2]
    colour = (0, 200, 0) if contact else (0, 0, 220)
    label  = "EYE CONTACT" if contact else "LOOKING AWAY" + (f" - {direction}" if direction else "")
    cv2.putText(frame, label, (12, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 2)
    cv2.putText(frame,
                f"Pitch:{pitch:+.1f}  Yaw:{yaw:+.1f}  Dev:{dev:.1f}/{threshold}  [{mode}]",
                (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
    cv2.putText(frame, "Q = quit",
                (w - 110, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
    cv2.rectangle(frame, (0, h - 6), (w, h),
                  (0, 180, 0) if contact else (0, 0, 180), -1)


# ── Calibration routine ───────────────────────────────────────────────────────

def _optimal_threshold(contact_scores, away_scores, higher_is_contact):
    """Sweep candidate cutoffs between adjacent sorted calibration scores and
    return the one maximizing Youden's J (sensitivity + specificity - 1).

    The previous approach used the midpoint between the two phases' MEAN
    scores. That is a reasonable guess but not what actually maximizes
    agreement -- e.g. if one phase has a long tail, the mean gets dragged
    away from the cutoff that best separates the bulk of both distributions.
    Youden's J is the standard optimal-cutoff criterion for exactly this
    problem, and unlike raw accuracy it isn't skewed by the two calibration
    phases having different sample counts (4 seconds each, but detection
    dropouts mean contact_scores and away_scores are rarely equal length).

    higher_is_contact: True for scores where a higher value means "more
    likely contact" (NITEC probability); False where lower means contact
    (angular deviation).
    """
    if not contact_scores or not away_scores:
        return (contact_scores + away_scores)[0] if (contact_scores or away_scores) else 0.0

    scores = sorted(set(contact_scores) | set(away_scores))
    if len(scores) < 2:
        return scores[0]
    candidates = [(scores[i] + scores[i + 1]) / 2 for i in range(len(scores) - 1)]

    js = []
    for t in candidates:
        if higher_is_contact:
            tp = sum(1 for s in contact_scores if s >= t)
            tn = sum(1 for s in away_scores if s < t)
        else:
            tp = sum(1 for s in contact_scores if s <= t)
            tn = sum(1 for s in away_scores if s > t)
        sens = tp / len(contact_scores)
        spec = tn / len(away_scores)
        js.append(sens + spec - 1)

    # When calibration data is cleanly separable, a WIDE range of cutoffs
    # between the two clusters all score the same maximal J -- e.g. this
    # showed up as a live threshold of exactly 1.000 for a strongly-separated
    # NITEC probability calibration, an extreme edge value that happened to
    # tie for best on ~150 calibration samples but generalized worse to the
    # live session than a threshold nearer the middle of that tied region.
    # Picking the MIDPOINT of all tied best candidates, not just the first
    # one encountered, is the standard fix and is far more robust to which
    # exact samples landed in a small calibration window.
    best_j = max(js)
    tied = [t for t, j in zip(candidates, js) if j >= best_j - 1e-9]
    return (min(tied) + max(tied)) / 2


def _beep(freq=880, dur=150):
    try:
        import winsound
        winsound.Beep(freq, dur)
    except Exception:
        pass


def _get_ready(cap, label, seconds=1.5):
    """Full-screen countdown + beep before a calibration phase starts, so the
    user has time to read the instruction instead of being measured from
    frame 1 of a phase they haven't seen yet."""
    _beep()
    deadline = cv2.getTickCount() + cv2.getTickFrequency() * seconds
    while cv2.getTickCount() < deadline:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame, "GET READY", (w // 2 - 150, h // 2 - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 220, 255), 3)
        cv2.putText(frame, label, (max(10, w // 2 - len(label) * 9), h // 2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.imshow("Calibration - press Q to skip", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def _fullscreen(win):
    """Open `win` filling the screen (live webcam windows), as the dot calibration already does."""
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def calibrate(landmarker, cap, mode, trained_model=None, nitec_pipeline=None):
    """
    Guide the user through 2 steps, each preceded by a beep + 1.5s "get
    ready" screen so the instruction registers before recording starts:
      1. Look at the camera for 4 seconds  -> records raw (pitch, yaw[, nitec_prob])
      2. Look fully away for 4 seconds -> records raw (pitch, yaw[, nitec_prob])

    For trained mode this also computes a (pitch_offset, yaw_offset): the
    trained model has a large but roughly session-consistent bias on real
    webcam images (see debugging notes -- it's a sim-to-real gap, not a
    simple threshold problem), so we re-center its output using the "look at
    camera" phase as the empirical zero point. This doesn't fix the
    underlying generalization gap, just corrects for it per-session. For
    geometric mode the offset comes out near (0, 0) naturally, preserving
    the old behaviour.

    For nitec mode this also computes nitec_threshold: measured with
    compare_modes.py, NITEC's own 0.5 confidence cutoff is way too high for
    typical laptop-webcam distance/framing (it's trained on closer-range
    ego-vision footage) -- probability is real, directionally-correct
    signal (~4x higher when actually making eye contact) but rarely clears
    0.5, so we find the midpoint between the two phases instead of trusting
    NITEC's built-in default.

    Returns (threshold, pitch_offset, yaw_offset, nitec_threshold).
    """
    print("\n=== Calibration ===")
    print("This sets the right threshold for YOUR face and camera.\n")
    _fullscreen("Calibration - press Q to skip")

    contact_samples = []  # (pitch, yaw, nitec_prob_or_None)
    away_samples    = []

    for phase, label, store in [
        ("LOOK AT THE CAMERA",
         "Look at the camera - natural head movement is fine",
         contact_samples),
        ("LOOK AWAY",
         "Turn your head to fully face away from the screen",
         away_samples),
    ]:
        print(f"-> {label}  (4 seconds)")
        _get_ready(cap, label)
        deadline = None
        # Fresh smoothers per phase -- carrying a rolling window across the
        # LOOK AT CAMERA / LOOK AWAY boundary would blend the two phases'
        # scores right when the ground truth changes, biasing the very
        # calibration stats the threshold search depends on.
        pitch_smoother = RollingSmoother(SMOOTH_WINDOW)
        yaw_smoother   = RollingSmoother(SMOOTH_WINDOW)
        prob_smoother  = RollingSmoother(SMOOTH_WINDOW)

        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect(mp_img)

            p = y = None
            lm = result.face_landmarks[0] if result.face_landmarks else None
            if lm is not None:
                if mode == "trained":
                    crop, _ = CROP_FN(frame, lm, h, w)
                    if crop is not None:
                        p, y = trained_gaze(trained_model, cv2.flip(crop, 1))
                else:
                    p, y = geometric_gaze(lm, h, w)

            # Smooth BEFORE storing/thresholding -- calibration must see the
            # same smoothed distribution the live loop will decide against,
            # or the threshold is fit to the wrong (noisier) variance.
            p = pitch_smoother.update(p)
            y = yaw_smoother.update(y)
            dev = math.sqrt(p**2 + y**2) if p is not None else None

            nitec_prob = None
            if mode == "nitec" and nitec_pipeline is not None:
                # NITEC needs a clean frame -- run it before any drawing.
                with torch.no_grad():
                    if isinstance(nitec_pipeline, FineTunedNitecPipeline):
                        nitec_results = nitec_pipeline.predict(frame, lm, h, w)
                    else:
                        nitec_results = nitec_pipeline.predict(frame)
                raw_prob = (float(nitec_results.results[0])
                            if nitec_results.results.shape[0] > 0 else None)
                nitec_prob = prob_smoother.update(raw_prob)

            # Countdown overlay
            if deadline is None:
                deadline = cv2.getTickCount() + cv2.getTickFrequency() * 4
            remaining = (deadline - cv2.getTickCount()) / cv2.getTickFrequency()

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (30, 30, 30), -1)
            cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
            cv2.putText(frame, phase, (w//2 - 200, h//2 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2)
            cv2.putText(frame, f"{max(0, remaining):.1f}s",
                        (w//2 - 30, h//2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
            if dev is not None:
                cv2.putText(frame, f"dev={dev:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            if nitec_prob is not None:
                cv2.putText(frame, f"nitec p={nitec_prob:.3f}", (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

            cv2.imshow("Calibration - press Q to skip", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if remaining <= 0:
                break
            if p is not None and remaining < 3.5:   # skip first 0.5s
                store.append((p, y, nitec_prob))

        print(f"   Collected {len(store)} samples")

    cv2.destroyWindow("Calibration - press Q to skip")

    if not contact_samples or not away_samples:
        print("Calibration incomplete - using default threshold 8.0, no offset")
        return 8.0, 0.0, 0.0, 0.5

    pitch_offset = float(np.mean([p for p, y, _ in contact_samples]))
    yaw_offset   = float(np.mean([y for p, y, _ in contact_samples]))

    def corrected_dev(p, y):
        return math.sqrt((p - pitch_offset) ** 2 + (y - yaw_offset) ** 2)

    c_devs = [corrected_dev(p, y) for p, y, _ in contact_samples]
    a_devs = [corrected_dev(p, y) for p, y, _ in away_samples]
    c_mean, a_mean = np.mean(c_devs), np.mean(a_devs)
    thresh = _optimal_threshold(c_devs, a_devs, higher_is_contact=False)

    print(f"\nCalibration result:")
    print(f"  Pitch/yaw offset  = ({pitch_offset:+.2f}, {yaw_offset:+.2f})")
    print(f"  Looking at camera -> avg corrected deviation = {c_mean:.2f}")
    print(f"  Looking away      -> avg corrected deviation = {a_mean:.2f}")
    print(f"  Threshold set to  = {thresh:.2f}  (Youden's-J-optimal, not the midpoint)")

    nitec_threshold = 0.5
    if mode == "nitec":
        c_probs = [n for _, _, n in contact_samples if n is not None]
        a_probs = [n for _, _, n in away_samples if n is not None]
        if c_probs and a_probs:
            nc_mean, na_mean = np.mean(c_probs), np.mean(a_probs)
            nitec_threshold = _optimal_threshold(c_probs, a_probs, higher_is_contact=True)
            print(f"  NITEC looking at camera -> avg prob = {nc_mean:.3f}")
            print(f"  NITEC looking away      -> avg prob = {na_mean:.3f}")
            print(f"  NITEC threshold set to  = {nitec_threshold:.3f}  "
                  f"(Youden's-J-optimal, not the midpoint)")
    print()

    return thresh, pitch_offset, yaw_offset, nitec_threshold


# ── Sweep test ────────────────────────────────────────────────────────────────

def sweep(landmarker, cap, mode, trained_model=None, l2cs_pipeline=None):
    """Diagnostic pass/fail test for whichever --mode is active: prompts
    LOOK FAR LEFT / LOOK AT CAMERA / LOOK FAR RIGHT, 4 seconds each, and
    prints the mean pitch/yaw per phase. Yaw should swing across a wide
    range between the two extremes -- a near-constant yaw across all three
    phases means the estimator isn't responding to gaze direction at all
    (e.g. the iris-centred-crop bug this test was written to catch).
    """
    print("\n=== Sweep test ===")
    print("Follow the on-screen prompt for each phase.\n")

    phases = [
        ("LOOK FAR LEFT",  "far_left"),
        ("LOOK AT CAMERA", "centre"),
        ("LOOK FAR RIGHT", "far_right"),
    ]
    samples_by_phase = {}

    for phase_label, key in phases:
        print(f"-> {phase_label}  (4 seconds)")
        samples = []
        deadline = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            p = y = None
            if mode in ("geometric", "trained", "nitec"):
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect(mp_img)
                if result.face_landmarks:
                    lm = result.face_landmarks[0]
                    if mode == "trained":
                        crop, _ = CROP_FN(frame, lm, h, w)
                        if crop is not None:
                            p, y = trained_gaze(trained_model, cv2.flip(crop, 1))
                    else:
                        p, y = geometric_gaze(lm, h, w)
            elif mode == "l2cs":
                results = l2cs_pipeline.step(frame)
                if results.pitch is not None and len(results.pitch) > 0:
                    p = math.degrees(float(results.pitch[0]))
                    y = math.degrees(float(results.yaw[0]))

            if deadline is None:
                deadline = cv2.getTickCount() + cv2.getTickFrequency() * 4
            remaining = (deadline - cv2.getTickCount()) / cv2.getTickFrequency()

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (30, 30, 30), -1)
            cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
            cv2.putText(frame, phase_label, (w//2 - 220, h//2 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2)
            cv2.putText(frame, f"{max(0, remaining):.1f}s",
                        (w//2 - 30, h//2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
            if p is not None:
                cv2.putText(frame, f"pitch={p:+.1f}  yaw={y:+.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

            cv2.imshow("Sweep test - press Q to skip", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if remaining <= 0:
                break
            if p is not None and remaining < 3.3:   # skip first 0.7s -- large
                samples.append((p, y))             # eye movements between
                                                     # phases take longer to
                                                     # settle than calibrate()'s
                                                     # small look-at/away shift

        print(f"   Collected {len(samples)} samples")
        samples_by_phase[key] = samples

    cv2.destroyWindow("Sweep test - press Q to skip")

    print("\n=== Sweep results ===")
    print(f"{'Phase':<16}{'Mean Pitch':>12}{'Mean Yaw':>12}")
    means = {}
    for phase_label, key in phases:
        samples = samples_by_phase[key]
        if samples:
            mean_pitch = float(np.mean([p for p, y in samples]))
            mean_yaw   = float(np.mean([y for p, y in samples]))
        else:
            mean_pitch = mean_yaw = float("nan")
        means[key] = (mean_pitch, mean_yaw)
        print(f"{phase_label:<16}{mean_pitch:>12.2f}{mean_yaw:>12.2f}")

    swing = abs(means["far_right"][1] - means["far_left"][1])
    print(f"\nYaw swing (far right - far left) = {swing:.2f} deg")
    if swing < 10:
        print("FAIL: yaw barely moves between extremes -- estimator is not "
              "responding to gaze direction.")
    else:
        print("PASS: yaw swings across a wide range between extremes.")
    print()

    return means


def run_sweep(source, mode, model_path: Path = MODEL_PATH):
    print(f"\nSweep test  |  Mode: {mode}")

    trained_model = None
    l2cs_pipeline = None
    if mode == "trained":
        trained_model = build_trained(model_path)
    elif mode == "l2cs":
        l2cs_pipeline = build_l2cs()
    elif mode == "nitec":
        print("nitec has no angle output of its own -- sweep will report "
              "the geometric MediaPipe estimate run alongside it.")

    landmarker = None
    if mode in ("geometric", "trained", "nitec"):
        landmarker = build_face_landmarker()

    cap = cv2.VideoCapture(int(source) if source == "0" else source)
    if not cap.isOpened():
        raise IOError(f"Cannot open: {source}")

    sweep(landmarker, cap, mode, trained_model, l2cs_pipeline)

    cap.release()
    cv2.destroyAllWindows()
    if landmarker:
        landmarker.close()


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(source, threshold, mode, show_window, do_calibrate=False, model_path: Path = MODEL_PATH,
        tolerance=GEOMETRIC_TOLERANCE_DEFAULT, save_video=None):
    print(f"\nMode: {mode}  |  Threshold: {threshold}°")
    writer = None

    # Build the chosen estimator
    l2cs_pipeline = None
    trained_model = None
    nitec_pipeline = None
    columbia_model = None
    columbia_cutoff = 0.5

    if mode == "l2cs":
        l2cs_pipeline = build_l2cs()
    elif mode == "trained":
        trained_model = build_trained(model_path)
    elif mode == "nitec":
        nitec_pipeline = build_nitec(finetune=args.nitec_finetune)
    elif mode == "columbia":
        columbia_model, columbia_cutoff = build_columbia(args.columbia_path)
        if args.columbia_threshold is not None:
            columbia_cutoff = args.columbia_threshold
            print(f"  cutoff overridden -> {columbia_cutoff:.4f}")
    else:
        print("Using geometric iris gaze.")

    # Face landmarker (needed for geometric + trained modes; also used
    # alongside nitec to supply real pitch/yaw, since NITEC itself is a
    # binary classifier with no angle output)
    landmarker = None
    if mode in ("geometric", "trained", "nitec", "columbia"):
        landmarker = build_face_landmarker()

    cap = cv2.VideoCapture(int(source) if source == "0" else source)
    if not cap.isOpened():
        raise IOError(f"Cannot open: {source}")

    # Run calibration to auto-set threshold (and, for trained mode, a
    # pitch/yaw offset that re-centers the model's session-consistent bias;
    # for nitec mode, a probability threshold since its built-in 0.5 default
    # is calibrated for closer-range ego-vision footage, not laptop webcams)
    pitch_offset = yaw_offset = 0.0
    nitec_threshold = 0.5
    geo_cal = None
    if do_calibrate and mode == "geometric":
        geo_cal = run_geometric_calibration(cap, landmarker)
        if geo_cal is None:
            print("Calibration cancelled - falling back to the fixed "
                  f"{threshold:.1f}° threshold.\n")
    elif do_calibrate and mode in ("trained", "nitec"):
        threshold, pitch_offset, yaw_offset, nitec_threshold = calibrate(
            landmarker, cap, mode, trained_model, nitec_pipeline)
        print(f"Threshold auto-set to {threshold:.2f} - starting session now.\n")

    fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS / f"session_{ts}.csv"
    rows, frame_idx = [], 0

    print(f"Output -> {csv_path}")
    print("Press Q to quit.\n")
    if show_window and source == "0":       # live webcam only; a recorded video keeps its normal window
        _fullscreen("FYP - Eye Contact (Q to quit)")

    # Same smoothing calibrate() already applied when fitting the threshold
    # above -- must match, or the live decision boundary is being tested
    # against a different (raw, noisier) score distribution than it was
    # calibrated on.
    pitch_smoother = RollingSmoother(SMOOTH_WINDOW)
    yaw_smoother   = RollingSmoother(SMOOTH_WINDOW)
    prob_smoother  = RollingSmoother(SMOOTH_WINDOW)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if save_video:   # session frames as captured, one per CSV row; 6_gradcam.py mirrors them as below
            if writer is None:
                writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (frame.shape[1], frame.shape[0]))
            writer.write(frame)

        frame = cv2.flip(frame, 1)  # mirror webcam; remove for real PoV video
        h, w  = frame.shape[:2]

        pitch_deg = yaw_deg = dev = 0.0
        contact = False
        prob = None     # nitec/columbia only; logged so the dashboard can plot it
        nx = ny = None
        direction = ""
        centre  = (w // 2, h // 2)

        # ── Geometric, dot-calibrated: per-axis tolerance + head compensation ──
        if mode == "geometric" and geo_cal is not None:
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            result = landmarker.detect(mp_img)

            if result.face_landmarks:
                lm = result.face_landmarks[0]
                ex, ey, hy, hp = geometric_features(lm, h, w, result.facial_transformation_matrixes)
                raw_nx, raw_ny = geometric_gaze_scores(geo_cal, ex, ey, hy, hp)
                nx = yaw_smoother.update(raw_nx)
                ny = pitch_smoother.update(raw_ny)

                ix = int(np.mean([lm[i].x * w for i in IRIS_LEFT]))
                iy = int(np.mean([lm[i].y * h for i in IRIS_LEFT]))
                centre = (ix, iy)
                cv2.circle(frame, centre, 4, (0, 255, 200), -1)
                rx = int(np.mean([lm[i].x * w for i in IRIS_RIGHT]))
                ry = int(np.mean([lm[i].y * h for i in IRIS_RIGHT]))
                cv2.circle(frame, (rx, ry), 4, (0, 255, 200), -1)

                if nx is not None and ny is not None:
                    dist     = math.hypot(nx, ny)
                    head_far = (abs(hy - geo_cal["c_hy"]) > HEAD_MAX_YAW or
                                abs(hp - geo_cal["c_hp"]) > HEAD_MAX_PITCH)
                    contact  = dist <= tolerance and not head_far
                    # Back-compat CSV columns: same visual scale as the old
                    # formula (yaw*40, pitch*25), but the decision above is
                    # what actually drives `contact`, not this deviation.
                    # ny is image-down-positive (testiris convention); pitch_deg
                    # here follows the OLD geometric_gaze() convention instead
                    # (positive = looking up, matching the arrow math below),
                    # so it needs the opposite sign from ny.
                    yaw_deg   = nx * 40.0
                    pitch_deg = -ny * 25.0
                    dev       = math.sqrt(pitch_deg**2 + yaw_deg**2)

                    if not contact:
                        if head_far:
                            direction = "HEAD TURNED"
                        elif abs(nx) >= abs(ny):
                            direction = geo_cal["x"]["pos_label" if nx > 0 else "neg_label"]
                        else:
                            direction = geo_cal["y"]["pos_label" if ny > 0 else "neg_label"]
                else:
                    pitch_deg = yaw_deg = dev = 0.0
                    contact = False

                arrow = (
                    int(centre[0] + math.sin(math.radians(yaw_deg))   * 70),
                    int(centre[1] - math.sin(math.radians(pitch_deg)) * 70),
                )
                cv2.arrowedLine(frame, centre, arrow,
                                (0, 200, 0) if contact else (0, 0, 220),
                                2, tipLength=0.3)
                if nx is not None and ny is not None:
                    cv2.putText(frame, f"x:{nx:+.2f} y:{ny:+.2f}  (1.0 = calibrated target)",
                                (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # ── Geometric (uncalibrated, fixed threshold) or trained: use MediaPipe face landmarker ──
        elif mode in ("geometric", "trained"):
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            result = landmarker.detect(mp_img)

            if result.face_landmarks:
                lm = result.face_landmarks[0]
                raw_pitch = raw_yaw = None

                if mode == "geometric":
                    raw_pitch, raw_yaw = geometric_gaze(lm, h, w)
                    # draw iris dot
                    ix = int(np.mean([lm[i].x * w for i in IRIS_LEFT]))
                    iy = int(np.mean([lm[i].y * h for i in IRIS_LEFT]))
                    centre = (ix, iy)
                    cv2.circle(frame, centre, 4, (0, 255, 200), -1)

                else:  # trained
                    crop, centre = CROP_FN(frame, lm, h, w)
                    if crop is not None:
                        # The full frame was mirrored above for a natural
                        # display, but the model was trained on UnityEyes
                        # renders that were never mirrored -- eyes aren't
                        # left-right symmetric, so un-mirror just the crop
                        # before feeding it to the model.
                        crop_for_model = cv2.flip(crop, 1)
                        raw_pitch, raw_yaw = trained_gaze(trained_model, crop_for_model)

                # calibrate() fits the threshold on offset-corrected
                # deviations for every mode, so the same correction has to be
                # applied here for every mode -- not just trained. Geometric
                # has its own bias: the iris sits slightly above the midpoint
                # of the eye opening, so pitch comes out systematically
                # positive (~+2 deg). Leaving that uncorrected put the
                # calibrated threshold below the entire live distribution and
                # nothing ever registered as contact.
                if raw_pitch is not None and raw_yaw is not None:
                    raw_pitch -= pitch_offset
                    raw_yaw   -= yaw_offset

                # Smoothed with None-safe updates: when crop extraction fails
                # (raw_pitch/raw_yaw stay None), this must NOT feed a fake
                # 0.0 into the rolling window -- that would read as "perfect
                # contact" and silently corrupt the average.
                pitch_deg = pitch_smoother.update(raw_pitch)
                yaw_deg   = yaw_smoother.update(raw_yaw)
                if pitch_deg is not None and yaw_deg is not None:
                    dev     = math.sqrt(pitch_deg**2 + yaw_deg**2)
                    contact = dev <= threshold
                else:
                    pitch_deg = yaw_deg = dev = 0.0
                    contact = False

                # Gaze arrow
                arrow = (
                    int(centre[0] + math.sin(math.radians(yaw_deg))   * 70),
                    int(centre[1] - math.sin(math.radians(pitch_deg)) * 70),
                )
                cv2.arrowedLine(frame, centre, arrow,
                                (0, 200, 0) if contact else (0, 0, 220),
                                2, tipLength=0.3)

        # ── L2CS: built-in face detection ──
        elif mode == "l2cs":
            results = l2cs_pipeline.step(frame)
            if results.pitch is not None and len(results.pitch) > 0:
                pitch_deg = pitch_smoother.update(math.degrees(float(results.pitch[0])))
                yaw_deg   = yaw_smoother.update(math.degrees(float(results.yaw[0])))
                dev       = math.sqrt(pitch_deg**2 + yaw_deg**2)
                contact   = dev <= threshold

                if results.bboxes is not None and len(results.bboxes) > 0:
                    b = results.bboxes[0]
                    centre = (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2))

        # ── NITEC: direct eye-contact probability, own face detection ──
        # NITEC has no angle output (it's a binary classifier, never trained
        # on pitch/yaw labels), so run the geometric MediaPipe estimator on
        # the same frame purely to supply real pitch/yaw numbers -- the
        # eye-contact DECISION still comes from NITEC, not from thresholding
        # these angles.
        elif mode == "nitec":
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            lm_result = landmarker.detect(mp_img)
            iris_dot = None
            lm = lm_result.face_landmarks[0] if lm_result.face_landmarks else None
            if lm is not None:
                pitch_deg, yaw_deg = geometric_gaze(lm, h, w)
                dev = math.sqrt(pitch_deg**2 + yaw_deg**2)
                iris_dot = (
                    int(np.mean([lm[i].x * w for i in IRIS_LEFT])),
                    int(np.mean([lm[i].y * h for i in IRIS_LEFT])),
                )

            # NITEC must see a clean, undrawn frame -- run its prediction
            # before any overlay drawing touches `frame` in place.
            # v0.0.2's process_frame() also doesn't wrap its forward pass in
            # torch.no_grad(), which crashes calling .numpy() on a tensor
            # that requires grad -- work around it here rather than patch
            # the installed package.
            with torch.no_grad():
                if isinstance(nitec_pipeline, FineTunedNitecPipeline):
                    results = nitec_pipeline.predict(frame, lm, h, w)
                else:
                    results = nitec_pipeline.predict(frame)

            if iris_dot is not None:
                cv2.circle(frame, iris_dot, 4, (0, 255, 200), -1)
            if results.results.shape[0] > 0:
                prob    = prob_smoother.update(float(results.results[0]))
                contact = prob >= nitec_threshold

                b = results.bboxes[0]
                x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                centre = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              (0, 200, 0) if contact else (0, 0, 220), 2)

        # ── Columbia: the student's own classifier on a tight eye crop ──
        # capture_eyecontact.py stores frames mirrored and this loop mirrors
        # the live feed too, but the model trained on un-mirrored Columbia
        # photos with no flip augmentation (the crop is left-eye only). Scoring
        # the mirrored frame reads horizontal gaze BACKWARDS -- on the recorded
        # sessions it drove AUC to 0.27, below chance. So detect and crop on the
        # un-mirrored frame, and draw on the mirrored one.
        elif mode == "columbia":
            clean = cv2.flip(frame, 1)           # undo the display mirror
            result = landmarker.detect(mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)))
            if result.face_landmarks:
                lm = result.face_landmarks[0]
                raw_pitch, raw_yaw = geometric_gaze(lm, h, w)
                # informational only (the decision is the classifier's); negate
                # yaw so the sign matches the mirrored-frame modes in the CSV
                pitch_deg, yaw_deg = raw_pitch, -raw_yaw
                dev = math.sqrt(pitch_deg ** 2 + yaw_deg ** 2)

                # Score BOTH eyes and average. The other eye is the left-eye
                # crop of the mirrored frame, exactly how columbia_prepare.py
                # --crop eye2 built the training data. A one-eye model was
                # lopsided: 0.601 AUC on one head-turn direction vs 0.780 on
                # the other, which is the "can't detect when I look right"
                # failure. Averaging makes the decision symmetric.
                # One detection serves both eyes: crop the other eye with its
                # own landmarks and mirror it, which matches the left-eye crop
                # of a mirrored frame to ~2/255 per pixel (the "Rm" variant
                # columbia_prepare.py --crop eye2 trained on). A second
                # landmarker.detect() on the mirrored frame would be another
                # thing that can independently fail mid-session.
                left = tight_crop_eye(clean, lm, h, w)[0]
                right = tight_crop_eye(clean, lm, h, w, eye="R")[0]
                crops = [c for c in (left, None if right is None else cv2.flip(right, 1))
                         if c is not None]
                if crops:
                    dev_t = next(columbia_model.parameters()).device
                    with torch.no_grad():
                        batch = torch.stack([COLUMBIA_T(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
                                             for c in crops]).to(dev_t)
                        p = torch.softmax(columbia_model(batch), 1)[:, 1].mean().item()
                    prob = prob_smoother.update(p)
                    contact = prob >= columbia_cutoff
                    cv2.putText(frame, f"p={prob:.3f} / {columbia_cutoff:.3f}  ({len(crops)} eyes)",
                                (12, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                    # one dot per eye actually scored, so the overlay matches
                    # the "(N eyes)" readout above it
                    for iris in (IRIS_LEFT, IRIS_RIGHT)[:len(crops)]:
                        ix = w - int(np.mean([lm[i].x * w for i in iris]))   # mirror back for display
                        iy = int(np.mean([lm[i].y * h for i in iris]))
                        cv2.circle(frame, (ix, iy), 4, (0, 255, 200), -1)

        rows.append({
            "frame":         frame_idx,
            "timestamp_s":   round(frame_idx / fps, 3),
            "pitch_deg":     round(pitch_deg, 2),
            "yaw_deg":       round(yaw_deg, 2),
            "deviation_deg": round(dev, 2),
            "eye_contact":   int(contact),
            "prob":          "" if prob is None else round(prob, 4),
            "cutoff":        {"nitec": nitec_threshold, "columbia": columbia_cutoff}.get(mode, ""),
        })

        if show_window:
            # Calibrated geometric mode decides on the tolerance-normalised
            # distance, not degrees, so show that instead of dev/threshold.
            if mode == "geometric" and geo_cal is not None:
                dev_show    = math.hypot(nx, ny) if (nx is not None and ny is not None) else 0.0
                threshold_show = tolerance
            else:
                dev_show, threshold_show = dev, threshold
            draw_overlay(frame, pitch_deg, yaw_deg, dev_show, contact, threshold_show, mode, direction)
            cv2.imshow("FYP - Eye Contact (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"video -> {save_video}")
    cv2.destroyAllWindows()
    if landmarker:
        landmarker.close()

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\nDone - {frame_idx} frames  |  saved -> {csv_path}")
    return csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",    default="0")
    parser.add_argument("--threshold", type=float, default=15.0)
    parser.add_argument("--mode",      default="geometric",
                        choices=["geometric", "l2cs", "trained", "nitec", "columbia"],
                        help="geometric=instant, l2cs=needs weights file, "
                             "trained=needs 3_train.py, nitec=needs pip "
                             "install nitec + weights (--threshold ignored, "
                             "uses its own 0.5 confidence cutoff)")
    parser.add_argument("--calibrate", action="store_true",
                        help="geometric mode: ~35s dot calibration (5 dots + "
                             "a head-movement step) that replaces --threshold "
                             "with a per-direction tolerance; trained/nitec "
                             "mode: 8-second look-at/away calibration that "
                             "auto-sets --threshold instead (trained mode "
                             "also gets a pitch/yaw re-centering offset, "
                             "nitec mode gets its own probability threshold)")
    parser.add_argument("--tolerance", type=float, default=GEOMETRIC_TOLERANCE_DEFAULT,
                        help="geometric --calibrate only: fraction of the "
                             "calibrated LEFT/RIGHT/UP/DOWN distance that "
                             "still counts as eye contact (lower = stricter). "
                             f"default {GEOMETRIC_TOLERANCE_DEFAULT}")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--save-video", type=Path, default=None,
                        help="also save the session's frames (after any calibration) as this .mp4, so "
                             "6_gradcam.py can explain a live session")
    parser.add_argument("--sweep", action="store_true",
                        help="Diagnostic pass/fail test instead of a normal "
                             "session: prompts LOOK FAR LEFT / LOOK AT "
                             "CAMERA / LOOK FAR RIGHT (4s each) and prints "
                             "mean pitch/yaw per phase -- yaw should swing "
                             "widely between the two extremes.")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH,
                        dest="model_path",
                        help="trained-mode checkpoint to load (default: "
                             "models/gaze_model.pth) -- lets you compare "
                             "checkpoints, e.g. models/gaze_model_v1_noaug.pth")
    parser.add_argument("--crop", default="wide", choices=["wide", "tight"],
                        help="eye-crop composition for trained mode: "
                             "wide=UnityEyes framing (default, use with "
                             "gaze_model.pth), tight=MPIIGaze framing (use "
                             "with gaze_model_v3_mpiigaze.pth)")
    parser.add_argument("--columbia-path", type=Path, default=None,
                        help="columbia mode: checkpoint (default "
                             "models/columbia_classifier_loose_noblur_eye2.pth)")
    parser.add_argument("--columbia-threshold", type=float, default=None,
                        help="columbia mode: override the probability cutoff "
                             "(default: the .json's cutoff_both_eyes, 0.187)")
    parser.add_argument("--nitec-finetune", action="store_true",
                        help="use fine-tuned NITEC (Track A) instead of "
                             "zero-shot (default: False); only relevant for "
                             "--mode nitec")
    args = parser.parse_args()
    set_crop_mode(args.crop)
    if args.mode == "nitec" and not args.nitec_finetune:
        # NITEC original's RetinaFace output changes shape with the number of faces, and cuDNN spends 20-30 s on
        # this laptop's GPU setting up each new shape: 93 -> 73 s on a 46 s clip, same decisions on 99.3% of
        # frames. The other modes always send one shape, so they keep cuDNN (no gain measured for them).
        torch.backends.cudnn.enabled = False
    if args.sweep:
        run_sweep(source=args.source, mode=args.mode, model_path=args.model_path)
    else:
        run(source=args.source, threshold=args.threshold,
            mode=args.mode, show_window=not args.no_window,
            do_calibrate=args.calibrate, model_path=args.model_path,
            tolerance=args.tolerance, save_video=args.save_video)
