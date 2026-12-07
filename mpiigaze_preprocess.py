"""
Preprocess MPIIGaze's Normalized data into per-participant .npz files for
fine-tuning the UnityEyes-trained gaze model on real webcam-like eye images.

Uses the official Evaluation Subset sample lists (3,000 curated samples per
participant: 1,500 left eye + 1,500 right eye) rather than every frame in
Data/Normalized/, matching the sampling the MPIIGaze authors themselves used
for their reported results (see MPIIGaze/ReadMe.txt) -- keeps fine-tuning
dataset size manageable (~45k images) instead of ~300k+.

Label convention -- verified against hysts/pytorch_mpiigaze (the standard
open-source MPIIGaze pipeline), NOT guessed:
  MPIIGaze's own convert_gaze():  pitch = arcsin(-y)   yaw = atan2(-x, -z)
  This project's convention:      pitch = arcsin(-y)   yaw = atan2( x, -z)
  (see look_vec_to_angles() in 2_dataset.py)
  These differ only by the sign of x inside atan2, i.e. yaw_ours = -yaw_mpiigaze.
  Consequence: applying THIS project's own look_vec_to_angles() directly to
  the raw MPIIGaze (x, y, z) gaze vector already yields angles in our
  convention -- no separate conversion function needed.

Left/right handling -- also verified against hysts/pytorch_mpiigaze: right-eye
images are mirrored horizontally to look like a left eye, and the gaze
vector's x component is negated before conversion (equivalent to negating
yaw, keeping pitch -- the same rule 2_dataset.py's own flip augmentation
uses). This lets us treat every sample as a left-eye-appearance image,
matching this project's single-eye (IRIS_LEFT) pipeline.

Usage:
    python mpiigaze_preprocess.py
      (expects data/mpiigaze/MPIIGaze/ extracted from MPIIGaze.tar.gz)

Output:
    data/mpiigaze/processed/pXX.npz  -- images (N,36,60) uint8, labels (N,2) float32 [pitch, yaw] radians
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import scipy.io

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
_ds = importlib.import_module("2_dataset")
look_vec_to_angles = _ds.look_vec_to_angles

MPIIGAZE_ROOT = SCRIPT_DIR / "data" / "mpiigaze" / "MPIIGaze"
NORMALIZED_DIR = MPIIGAZE_ROOT / "Data" / "Normalized"
EVAL_LIST_DIR = MPIIGAZE_ROOT / "Evaluation Subset" / "sample list for eye image"
OUT_DIR = SCRIPT_DIR / "data" / "mpiigaze" / "processed"

PARTICIPANTS = [f"p{i:02d}" for i in range(15)]


def load_sample_list(person_id: str):
    """Return list of (day, filename, side) tuples for this participant."""
    path = EVAL_LIST_DIR / f"{person_id}.txt"
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel_path, side = line.split(" ")
            day, filename = rel_path.split("/")
            entries.append((day, filename, side))
    return entries


def process_participant(person_id: str):
    entries = load_sample_list(person_id)

    # Group requested (filename, side) lookups by day so each day's .mat is
    # loaded from disk exactly once.
    by_day = {}
    for day, filename, side in entries:
        by_day.setdefault(day, []).append((filename, side))

    images, labels = [], []
    for day, wants in sorted(by_day.items()):
        mat_path = NORMALIZED_DIR / person_id / f"{day}.mat"
        mat = scipy.io.loadmat(mat_path.as_posix(), struct_as_record=False, squeeze_me=True)
        data = mat["data"]
        filenames = mat["filenames"]
        if not isinstance(filenames, np.ndarray):
            # A day with a single sample: scipy squeezes away the array dim.
            filenames = np.array([filenames])

        for filename, side in wants:
            idx = np.where(filenames == filename)[0][0]
            if side == "left":
                img = data.left.image[idx]
                gaze = data.left.gaze[idx]
            else:
                img = data.right.image[idx][:, ::-1]          # mirror to look like a left eye
                gaze = data.right.gaze[idx] * np.array([-1.0, 1.0, 1.0])  # mirror the gaze vector's x component

            pitch, yaw = look_vec_to_angles(gaze)
            images.append(img.astype(np.uint8))
            labels.append((pitch, yaw))

    images = np.stack(images)
    labels = np.array(labels, dtype=np.float32)
    return images, labels


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not NORMALIZED_DIR.exists():
        raise FileNotFoundError(
            f"{NORMALIZED_DIR} not found -- extract MPIIGaze.tar.gz into data/mpiigaze/ first."
        )

    total = 0
    for person_id in PARTICIPANTS:
        out_path = OUT_DIR / f"{person_id}.npz"
        if out_path.exists():
            print(f"{person_id}: already processed, skipping")
            continue
        images, labels = process_participant(person_id)
        np.savez_compressed(out_path, images=images, labels=labels)
        total += len(images)
        print(f"{person_id}: {len(images)} samples -> {out_path}  "
              f"(mean pitch={np.degrees(labels[:,0]).mean():+.1f}°, "
              f"mean yaw={np.degrees(labels[:,1]).mean():+.1f}°)")

    print(f"\nDone. {total} new samples processed across {len(PARTICIPANTS)} participants.")


if __name__ == "__main__":
    main()
