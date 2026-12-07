"""
Columbia Gaze -> face-crop classifier dataset, split BY PERSON.

Filename: 0056_2m_30P_10V_10H.jpg = person, distance, head pose P, vertical
gaze V, horizontal gaze H (degrees, relative to the camera).

Label rules (both written to the manifest):
  label_loose  contact = V == 0 and |H| <= 5   (840 photos)   -- main rule
  label_strict contact = V == 0 and H == 0     (280 photos)   -- Smith et al. 2013
  everything else = away (Columbia has no in-between: gaze steps are 5 deg
  sideways and 10 deg up/down, so nothing is dropped).

Usage:  python columbia_prepare.py
Output: data/columbia/crops/<person>/<file>.jpg, data/columbia/manifest.csv,
        data/columbia/split.json (44 train / 6 val / 6 test persons, seed 0)
"""
import json
import re
import sys
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from finetune_nitec import face_crop  # same 30% margin the NITEC fine-tune used
from gaze_common import tight_crop_eye

ROOT = SCRIPT_DIR / "data" / "columbia"
ZIP = ROOT / "columbia_gaze_data_set.zip"
RAW = ROOT / "raw"
NAME_RE = re.compile(r"(\d+)_2m_(-?\d+)P_(-?\d+)V_(-?\d+)H\.jpg$")
SEED, N_VAL, N_TEST = 0, 6, 6
DETECT_WIDTH = 1024  # shrink the 5184px photos first: faster, and closer to webcam scale


def extract():
    if RAW.exists() and any(RAW.rglob("*.jpg")):
        return
    print("Extracting zip (skipping __MACOSX)...")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(RAW, [n for n in z.namelist() if "__MACOSX" not in n])


def main(mode):
    # A 224px face crop leaves the eye only ~63px wide, and a 5-10 deg gaze
    # change moves the iris ~1px at that scale -- measured on val, a ResNet-18
    # on face crops (AUC 0.735) barely beat a 4-number landmark probe (0.731).
    # The eye crop puts the eye at ~180px instead.
    crops = ROOT / {"face": "crops", "eye": "crops_eye", "eye2": "crops_eye2"}[mode]
    manifest = ROOT / {"face": "manifest.csv", "eye": "manifest_eye.csv",
                       "eye2": "manifest_eye2.csv"}[mode]
    extract()
    files = sorted(p for p in RAW.rglob("*.jpg") if NAME_RE.search(p.name))
    print(f"{len(files)} photos matched the filename pattern")

    persons = sorted({NAME_RE.search(p.name).group(1) for p in files})
    assert len(persons) == 56, f"expected 56 people, found {len(persons)}"
    rng = np.random.default_rng(SEED)
    shuffled = list(rng.permutation(persons))
    split = {"test": sorted(shuffled[:N_TEST]),
             "val": sorted(shuffled[N_TEST:N_TEST + N_VAL]),
             "train": sorted(shuffled[N_TEST + N_VAL:])}
    (ROOT / "split.json").write_text(json.dumps(split, indent=1))
    who = {p: s for s, ps in split.items() for p in ps}
    print({s: len(ps) for s, ps in split.items()}, "people")

    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(SCRIPT_DIR / "models" / "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    landmarker = vision.FaceLandmarker.create_from_options(opts)

    rows, failed = [], []
    for i, p in enumerate(files):
        person, P, V, H = (int(x) if k else x for k, x in enumerate(NAME_RE.search(p.name).groups()))
        # eye2 also emits the OTHER eye, obtained by mirroring the whole photo
        # and reusing the same left-eye crop -- no new landmark constants, and
        # identical framing logic. Mirroring maps H -> -H, and both label rules
        # are symmetric in H, so the label is unchanged. Trained together this
        # removes the one-sidedness of a single-eye model: with flip
        # augmentation off, a left-eye-only model scored 0.601 on one head-turn
        # direction against 0.780 on the other.
        variants = [("L", out := crops / person / p.name)]
        if mode == "eye2":
            variants.append(("Rm", crops / person / (p.stem + "_Rm.jpg")))

        if not all(o.exists() for _, o in variants):
            img = cv2.imread(str(p))
            if img is None:
                failed.append(p.name); continue
            made = {}
            for tag, o in variants:
                src = img if tag == "L" else cv2.flip(img, 1)
                s = DETECT_WIDTH / src.shape[1]
                small = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                 data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
                # landmarks are normalised, so they apply to the full-res frame too
                if not res.face_landmarks:
                    continue
                lm = res.face_landmarks[0]
                if mode == "face":
                    h, w = small.shape[:2]
                    made[tag] = face_crop(small, lm, h, w)
                else:
                    h, w = src.shape[:2]
                    made[tag] = tight_crop_eye(src, lm, h, w)[0]
            if any(made.get(t) is None for t, _ in variants):
                failed.append(p.name); continue
            for tag, o in variants:
                o.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(o), made[tag])

        for tag, o in variants:
            rows.append({"path": str(o), "person": person, "split": who[person], "eye": tag,
                         "head_pose": P, "v": V, "h": H,
                         "label_loose": int(V == 0 and abs(H) <= 5),
                         "label_strict": int(V == 0 and H == 0)})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(files)}")

    df = pd.DataFrame(rows)
    df.to_csv(manifest, index=False)
    (ROOT / "failed_face_detection.txt").write_text("\n".join(failed))
    print(f"\nkept {len(df)}, face not found in {len(failed)} (listed in failed_face_detection.txt)")
    print("lost photos by head pose:",
          pd.Series([int(NAME_RE.search(n).group(2)) for n in failed], dtype=int).value_counts().sort_index().to_dict())
    print(df.groupby(["split", "label_loose"]).size().unstack(fill_value=0))
    print(df.groupby(["head_pose", "label_loose"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", choices=["face", "eye", "eye2"], default="face")
    main(ap.parse_args().crop)
