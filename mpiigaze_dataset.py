"""
PyTorch Dataset over the preprocessed MPIIGaze .npz files (see
mpiigaze_preprocess.py) for fine-tuning the UnityEyes-trained gaze model on
real eye images.

Train/val split is BY PARTICIPANT, not by random frame, to avoid identity
leakage (frames from the same person on nearby days look near-identical) --
p13 and p14 (smallest participants, 3000 samples each same as everyone else
post-eval-subset-sampling, chosen arbitrarily as the held-out pair) are never
seen during training.

Images are already 36x60 grayscale eye crops (MPIIGaze's own normalization,
done by the dataset authors) -- resized up to 224x224 for the EfficientNet-B0
input, same as the UnityEyes pipeline in 2_dataset.py. Note this is a
materially TIGHTER crop composition than UnityEyes' (eye fills ~90% of the
MPIIGaze frame vs ~21% of a UnityEyes frame) -- gaze_common.py's
tight_crop_eye() exists specifically to match this at inference time for
whichever checkpoint was fine-tuned on this data.

Usage (standalone check):
    python mpiigaze_dataset.py
"""

import importlib
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
_ds = importlib.import_module("2_dataset")
_simulate_jpeg_compression = _ds._simulate_jpeg_compression
_add_sensor_noise = _ds._add_sensor_noise

PROCESSED_DIR = SCRIPT_DIR / "data" / "mpiigaze" / "processed"

VAL_PARTICIPANTS = ["p13", "p14"]
TRAIN_PARTICIPANTS = [f"p{i:02d}" for i in range(13)]

TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

AUGMENT_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.3, contrast=0.3)], p=0.6),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
    transforms.RandomApply([transforms.Lambda(_simulate_jpeg_compression)], p=0.4),
    transforms.ToTensor(),
    transforms.Lambda(_add_sensor_noise),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class MPIIGazeDataset(Dataset):
    """Loads one participant's preprocessed .npz (images + pitch/yaw labels)."""

    def __init__(self, person_id: str, augment: bool = False):
        path = PROCESSED_DIR / f"{person_id}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run mpiigaze_preprocess.py first."
            )
        data = np.load(path)
        self.images = data["images"]   # (N, 36, 60) uint8
        self.labels = data["labels"]   # (N, 2) float32 [pitch, yaw] radians
        self.augment = augment
        self.transform = AUGMENT_TRANSFORM if augment else TRANSFORM

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        pitch, yaw = self.labels[idx]

        # Extra flip augmentation on top of the left/right mirroring already
        # baked into preprocessing -- valid for any eye image, same rule as
        # 2_dataset.py: mirror the image, negate yaw, pitch unaffected.
        if self.augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            yaw = -yaw

        img_tensor = self.transform(img)
        label = torch.tensor([pitch, yaw], dtype=torch.float32)
        return img_tensor, label


def get_dataloaders(batch_size=128, num_workers=4, augment=True):
    """Return (train_loader, val_loader) split by participant -- see
    VAL_PARTICIPANTS / TRAIN_PARTICIPANTS above."""
    train_ds = ConcatDataset([
        MPIIGazeDataset(pid, augment=augment) for pid in TRAIN_PARTICIPANTS
    ])
    val_ds = ConcatDataset([
        MPIIGazeDataset(pid, augment=False) for pid in VAL_PARTICIPANTS
    ])

    loader_kwargs = dict(num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)

    print(f"MPIIGaze dataset: {len(train_ds)} train ({len(TRAIN_PARTICIPANTS)} participants) / "
          f"{len(val_ds)} val ({VAL_PARTICIPANTS})  batch_size={batch_size}  augment={augment}")
    return train_loader, val_loader


if __name__ == "__main__":
    train_loader, val_loader = get_dataloaders()
    imgs, labels = next(iter(train_loader))
    print(f"Image batch : {imgs.shape}   dtype={imgs.dtype}")
    print(f"Label batch : {labels.shape}  dtype={labels.dtype}")
    print(f"Sample pitch={math.degrees(labels[0,0].item()):.1f}°  "
          f"yaw={math.degrees(labels[0,1].item()):.1f}°")
