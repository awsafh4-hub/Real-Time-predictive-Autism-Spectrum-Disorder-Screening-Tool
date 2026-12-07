"""
Step 1 — Generate synthetic eye images using UnityEyes.

UnityEyes is a Unity rendering app. It opens ONE window and continuously
renders eye images to its imgs/ folder while it is running. This script:
  1. Launches unityeyes.exe once (window stays visible)
  2. Watches the imgs/ folder for new .jpg + .json pairs
  3. Moves them to data/raw/
  4. Kills UnityEyes once the target count is reached

Usage:
    python 1_generate_images.py --n 10000
    python 1_generate_images.py --n 1000    # quick test batch
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

SCRIPT_DIR  = Path(__file__).parent
DEFAULT_ZIP = SCRIPT_DIR.parent / "UnityEyes_Windows.zip"
UNITY_DIR   = SCRIPT_DIR / "unityeyes"
EXE_PATH    = UNITY_DIR / "UnityEyes_Windows" / "unityeyes.exe"
IMGS_DIR    = UNITY_DIR / "UnityEyes_Windows" / "imgs"
DATA_RAW    = SCRIPT_DIR / "data" / "raw"


def _extraction_is_complete(zip_path: Path) -> bool:
    """Compare every extracted file's size against the zip's record — catches
    partial/interrupted extractions that `unityeyes.exe` existing wouldn't."""
    if not EXE_PATH.exists():
        return False
    with zipfile.ZipFile(zip_path, "r") as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            on_disk = UNITY_DIR / info.filename
            if not on_disk.exists() or on_disk.stat().st_size != info.file_size:
                return False
    return True


def extract_zip(zip_path: Path):
    if _extraction_is_complete(zip_path):
        print(f"UnityEyes already extracted → {EXE_PATH.parent}")
        return
    if EXE_PATH.exists():
        print("Existing extraction looks incomplete/corrupted — re-extracting.")
        shutil.rmtree(UNITY_DIR, ignore_errors=True)
    print(f"Extracting {zip_path} …")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(UNITY_DIR)
    print("Done.")


def generate_images(n: int):
    IMGS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    existing = len(list(DATA_RAW.glob("*.jpg")))
    if existing >= n:
        print(f"Already have {existing} images — nothing to do.")
        return

    needed = n - existing
    print(f"\nNeed {needed} more images (have {existing}, target {n}).")
    print("Launching UnityEyes — a window will open and stay open.")
    print("Do NOT close it — this script will close it automatically.\n")

    # Launch UnityEyes once; it renders images continuously.
    # Some machines flag the exe as needing elevation for a direct CreateProcess
    # call (WinError 740) even though it doesn't actually need admin rights —
    # os.startfile (ShellExecute) launches it the same way double-clicking would.
    try:
        proc = subprocess.Popen(
            [str(EXE_PATH)],
            cwd=str(EXE_PATH.parent),
        )
    except OSError as e:
        if getattr(e, "winerror", None) != 740:
            raise
        print("Direct launch needs elevation — launching via ShellExecute instead.")
        os.startfile(str(EXE_PATH))
        proc = None

    # Give it time to start up
    print("Waiting for UnityEyes to start …")
    time.sleep(5)

    seen      = set(f.stem for f in DATA_RAW.glob("*.jpg"))
    generated = 0
    last_print = time.time()
    stall_start = time.time()

    print(f"Monitoring {IMGS_DIR} for new images …\n")

    try:
        while generated < needed:
            # Check for new files in imgs/
            new_pairs = [
                jpg for jpg in IMGS_DIR.glob("*.jpg")
                if jpg.stem not in seen and jpg.with_suffix(".json").exists()
            ]

            for jpg in new_pairs:
                json_f   = jpg.with_suffix(".json")
                dest_jpg  = DATA_RAW / jpg.name
                dest_json = DATA_RAW / json_f.name
                try:
                    shutil.move(str(jpg),    str(dest_jpg))
                    shutil.move(str(json_f), str(dest_json))
                    seen.add(jpg.stem)
                    generated += 1
                    stall_start = time.time()
                except Exception:
                    pass  # file still being written, retry next loop

            # Progress update every 10 seconds
            if time.time() - last_print > 10:
                total = existing + generated
                rate  = generated / max(1, time.time() - stall_start + 1)
                eta   = (needed - generated) / max(rate, 0.1)
                print(f"  {total}/{n} images  |  "
                      f"{generated} new  |  "
                      f"~{eta/60:.1f} min remaining")
                last_print = time.time()

            # Stall detection — if no new image in 30s, something is wrong
            if time.time() - stall_start > 30 and generated == 0:
                print("\nWARNING: No images generated in 30 seconds.")
                print("UnityEyes may need interaction — check the window.")
                print("If the window is open but idle, click on it once.")
                stall_start = time.time()

            time.sleep(0.5)

    except KeyboardInterrupt:
        print(f"\nStopped early — {existing + generated} images saved.")
    finally:
        print("\nClosing UnityEyes …")
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        else:
            # Launched via os.startfile — no process handle to terminate directly.
            subprocess.run(["taskkill", "/IM", "unityeyes.exe", "/F"],
                            capture_output=True)

    total = existing + generated
    print(f"\nDone — {total} images in {DATA_RAW}")
    return total


def verify_labels(sample: int = 5):
    print("\n── Label spot-check ──")
    jsons = list(DATA_RAW.glob("*.json"))
    if not jsons:
        print("No JSON files yet."); return

    ok = 0
    for jf in jsons[:sample]:
        try:
            with open(jf) as f:
                data = json.load(f)
            lv    = list(eval(data["eye_details"]["look_vec"]))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, -lv[1]))))
            yaw   = math.degrees(math.atan2(lv[0], -lv[2]))
            print(f"  {jf.name}: pitch={pitch:+.1f}°  yaw={yaw:+.1f}°")
            ok += 1
        except Exception as e:
            print(f"  {jf.name}: ERROR — {e}")

    print(f"\nImages : {len(list(DATA_RAW.glob('*.jpg')))}")
    print(f"Labels : {len(jsons)}  ({ok}/{min(sample,len(jsons))} valid in sample)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",   type=int,  default=10_000)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    args = parser.parse_args()

    if not args.zip.exists():
        sys.exit(f"ERROR: zip not found at {args.zip}")

    extract_zip(args.zip)
    generate_images(args.n)
    verify_labels()
