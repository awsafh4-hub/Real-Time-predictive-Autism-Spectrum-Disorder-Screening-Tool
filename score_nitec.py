"""
Score a NITEC checkpoint (ResNet-18 binary eye-contact classifier) on saved frames.

Usage:
    python score_nitec.py results/frames_20260727_111012 --model models/nitec_finetune_trackA.pth
    python score_nitec.py results/frames_20260727_111012 --model models/nitec_rs18_e20.pth  # zero-shot
"""

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models.resnet import BasicBlock

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

import checkpoint_meta

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def face_crop(frame, landmarks, h, w, margin=0.3):
    """Extract face bounding box from MediaPipe landmarks."""
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    bw, bh = x2 - x1, y2 - y1
    x1 -= bw * margin
    x2 += bw * margin
    y1 -= bh * margin
    y2 += bh * margin
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


class FaceCropDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        item = self.paths[idx]
        # Callers pass already-extracted crops (np.ndarray); older callers passed
        # a path on disk. Accept both.
        img = item if isinstance(item, np.ndarray) else cv2.imread(str(item))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return TRANSFORM(img), int(self.labels[idx])


def build_model(checkpoint_path):
    """Load NITEC ResNet-18 from checkpoint."""
    from nitec.model import ResNet
    model = ResNet(BasicBlock, [2, 2, 2, 2], 2)
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    return model


def main(args):
    import importlib
    inf = importlib.import_module("4_inference")
    landmarker = inf.build_face_landmarker()

    frames_dir = Path(args.frames_dir)
    labels_csv = frames_dir / "labels.csv"
    if not labels_csv.exists():
        print(f"Error: {labels_csv} not found")
        return

    df = pd.read_csv(labels_csv)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)
    print(f"Scoring {len(df)} frames (binary labels only, ambiguous excluded)")

    print("\nExtracting face crops...")
    crop_paths, keep_labels = [], []
    for idx, (_, r) in enumerate(df.iterrows()):
        if idx % 500 == 0:
            print(f"  {idx}/{len(df)}", flush=True)
        frame = cv2.imread(str(frames_dir / "frames" / r["frame_file"]))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        res = landmarker.detect(
            mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
        )
        if not res.face_landmarks:
            continue
        crop = face_crop(frame, res.face_landmarks[0], h, w)
        if crop is None:
            continue
        crop_paths.append(crop)
        keep_labels.append(int(r["label"]))
    landmarker.close()

    print(f"  {len(crop_paths)} frames with detectable faces")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    print(f"Loading checkpoint: {args.model}")
    print(f"  {checkpoint_meta.describe(args.model)}")
    model = build_model(args.model)
    model.to(device).eval()

    print("\nRunning inference...")
    ds = FaceCropDataset(crop_paths, keep_labels)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    probs, labels = [], []
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(dl):
            if batch_idx % 10 == 0:
                print(f"  batch {batch_idx}/{len(dl)}", flush=True)
            out = torch.softmax(model(x.to(device)), dim=1)[:, 1]
            probs.extend(out.cpu().numpy())
            labels.extend(y.numpy())

    probs = np.array(probs)
    labels = np.array(labels)

    auc = roc_auc_score(labels, probs)
    acc = accuracy_score(labels, (probs >= 0.5).astype(int))

    print(f"\n{'='*60}")
    print(f"Checkpoint: {Path(args.model).name}")
    print(f"AUC:        {auc:.3f}")
    print(f"Accuracy:   {acc:.3f}  (at threshold 0.5)")
    print(f"N frames:   {len(labels)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", help="results/frames_<timestamp> directory")
    ap.add_argument("--model", default="models/nitec_finetune_trackA.pth")
    main(ap.parse_args())
