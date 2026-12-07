"""
Step 2 — PyTorch Dataset for UnityEyes synthetic images.

Each sample is a (image_tensor, label_tensor) pair where:
  image_tensor : float32, shape (3, 224, 224), ImageNet-normalised
  label_tensor : float32, shape (2,) = [pitch_rad, yaw_rad]

Look-vec → pitch / yaw conversion (from UnityEyes coordinate system):
  pitch = arcsin(-lv[1])         (positive = looking up)
  yaw   = arctan2(lv[0], -lv[2]) (positive = looking right)

z is consistently negative (eye looking roughly toward camera), so atan2(x, z)
wraps to +-180 deg for small x -- must negate z to center yaw near 0 deg and
avoid MSE loss breaking down at the +-180 deg wraparound during training.

Usage (standalone check):
    python 2_dataset.py
"""

import io
import json
import math
import os
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torchvision import transforms

DATA_RAW = Path(__file__).parent / "data" / "raw"


def _simulate_jpeg_compression(img: Image.Image) -> Image.Image:
    """Re-encode through a random low JPEG quality to mimic webcam
    compression artifacts real inference frames have and UnityEyes
    renders don't."""
    quality = random.randint(35, 75)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _add_sensor_noise(t: torch.Tensor) -> torch.Tensor:
    """Mild Gaussian sensor noise, applied post-ToTensor (still in [0,1])."""
    return (t + torch.randn_like(t) * 0.02).clamp(0.0, 1.0)


def look_vec_to_angles(look_vec):
    """Convert UnityEyes 3-D look vector to (pitch, yaw) in radians."""
    x, y, z = look_vec[0], look_vec[1], look_vec[2]
    pitch = math.asin(max(-1.0, min(1.0, -y)))
    yaw   = math.atan2(x, -z)
    return pitch, yaw


class UnityEyesDataset(Dataset):
    """Loads UnityEyes .jpg + .json pairs from a directory."""

    TRANSFORM = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # eye images are greyscale
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Photometric-only augmentation (safe to live in a plain image transform
    # since none of it needs to touch the label). Left-right flip is NOT
    # here -- it needs to negate yaw in lockstep with mirroring the image,
    # so it's handled in __getitem__ instead, where the label is available.
    AUGMENT_TRANSFORM = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.35, contrast=0.35)], p=0.7),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.4),
        transforms.RandomApply([transforms.Lambda(_simulate_jpeg_compression)], p=0.5),
        transforms.ToTensor(),
        transforms.Lambda(_add_sensor_noise),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, root_dir: Path = DATA_RAW, transform=None, limit=None,
                 augment: bool = False):
        self.root = Path(root_dir)
        self.augment = augment
        self.transform = transform or (self.AUGMENT_TRANSFORM if augment else self.TRANSFORM)

        # Collect all jpg files that have a matching json
        self.samples = [
            p for p in sorted(self.root.glob("*.jpg"))
            if p.with_suffix(".json").exists()
        ]
        if limit is not None:
            self.samples = self.samples[:limit]

        if not self.samples:
            raise FileNotFoundError(
                f"No valid image/label pairs found in {self.root}.\n"
                f"Run 1_generate_images.py first."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path  = self.samples[idx]
        json_path = img_path.with_suffix(".json")

        # Load image
        img = Image.open(img_path).convert("RGB")

        # Parse label (look_vec_to_angles is untouched -- see module docstring)
        with open(json_path) as f:
            data = json.load(f)
        look_vec = list(eval(data["eye_details"]["look_vec"]))
        pitch, yaw = look_vec_to_angles(look_vec)

        # Left-right flip augmentation: must mirror the image AND negate yaw
        # together, so it can't live in a plain image transform (pitch is
        # unaffected by a horizontal flip).
        if self.augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            yaw = -yaw

        img_tensor = self.transform(img)
        label = torch.tensor([pitch, yaw], dtype=torch.float32)

        return img_tensor, label


def get_dataloaders(root_dir=DATA_RAW, batch_size=32, val_frac=0.2, num_workers=4,
                     n=None, augment=True):
    """Return (train_loader, val_loader, dataset). `n` caps the dataset to the
    first n samples, for quick sanity-check runs. `augment` turns on the
    train-side augmentation (flip+relabel, photometric jitter) -- val always
    stays on the clean TRANSFORM so metrics are comparable across runs.

    num_workers=4 by default — image decode/resize on CPU was the bottleneck
    (GPU sat idle), not GPU compute, so parallelizing data loading matters.
    """
    dataset = UnityEyesDataset(root_dir, limit=n)  # just to enumerate/count
    n_val   = int(len(dataset) * val_frac)
    n_train = len(dataset) - n_val
    train_idx, val_idx = random_split(
        range(len(dataset)), [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # A single Dataset object can't give train/val different transforms, so
    # build two instances over the same files and split by index instead.
    train_full = UnityEyesDataset(root_dir, limit=n, augment=augment)
    val_full   = UnityEyesDataset(root_dir, limit=n, augment=False)
    train_ds = Subset(train_full, list(train_idx))
    val_ds   = Subset(val_full,   list(val_idx))

    loader_kwargs = dict(num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, **loader_kwargs)
    print(f"Dataset: {len(dataset)} samples  "
          f"({n_train} train / {n_val} val)  "
          f"batch_size={batch_size}  augment={augment}")
    return train_loader, val_loader, dataset


if __name__ == "__main__":
    train_loader, val_loader, ds = get_dataloaders()
    imgs, labels = next(iter(train_loader))
    print(f"Image batch : {imgs.shape}   dtype={imgs.dtype}")
    print(f"Label batch : {labels.shape}  dtype={labels.dtype}")
    print(f"Sample pitch={math.degrees(labels[0,0].item()):.1f}°  "
          f"yaw={math.degrees(labels[0,1].item()):.1f}°")
