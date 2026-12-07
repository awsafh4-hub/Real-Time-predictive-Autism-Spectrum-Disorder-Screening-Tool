"""
Fine-tune NITEC's ResNet-18 (Hempel et al., WACV 2024) on Track A capture data.

Track A's own comparison (RECOVERY_PLAN.md Track 0) showed NITEC zero-shot
already beats the synthetic-trained gaze-regression path (0.873 vs 0.697 AUC on
one session) without ever seeing this project's footage. This fine-tunes it on
the matched real data collected by capture_eyecontact.py, which should only
widen that gap -- train and test distributions finally match.

Evaluation is leave-one-session-out: for each of the N usable sessions, train
on the rest and hold that one out completely. Report per-session AUC with the
spread, never a single pooled number -- RECOVERY_PLAN.md's own warning, because
holding out 1 of 3 sessions means every headline figure rides on ~3,000 frames
from one lighting condition, and all sessions are the same person. A single
pooled AUC would hide that thinness.

Usage:
    python finetune_nitec.py                          # LOSO-CV + final checkpoint
    python finetune_nitec.py --epochs 10 --unfreeze all
    python finetune_nitec.py --sessions results/capture_A results/capture_B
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
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models.resnet import BasicBlock

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

import checkpoint_meta

NITEC_BASE = SCRIPT_DIR / "models" / "nitec_rs18_e20.pth"
CACHE_DIR = SCRIPT_DIR / "results" / "_nitec_face_cache"

# Sessions that passed validate_capture.py (see RECOVERY_PLAN.md's session
# table). Hardcoded rather than globbed because glob would silently sweep in
# the four FAILed sessions the moment they're left in results/.
DEFAULT_SESSIONS = [
    "results/capture_20260727_125539",
    "results/capture_20260729_083420",
    "results/capture_20260729_162408",
]

# NITEC's own preprocessing (nitec/utils.py): resize(224) + center-crop(224) +
# ImageNet normalization. Reused verbatim so fine-tuning sees exactly the
# distribution the base checkpoint was calibrated on.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EVAL_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Same as eval, plus a horizontal flip. Safe here specifically because the
# label is "looking at the lens vs not" -- mirroring the whole frame preserves
# that judgement, unlike a signed gaze-angle regression target.
TRAIN_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def face_crop(frame, landmarks, h, w, margin=0.3):
    """Bounding box over all face landmarks, padded by `margin` of its own
    size. Stands in for NITEC's own RetinaFace detector -- MediaPipe
    landmarks are already computed for every frame elsewhere in this
    pipeline (validate_capture.py, 4_inference.py), so reusing them avoids
    a second detector dependency and its own failure mode."""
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


def build_cache(session_dir: Path, landmarker) -> pd.DataFrame:
    """Crop each binary-labelled frame to its face box once and cache to
    disk as a jpg, so repeated CV folds and epochs don't re-run face
    detection or re-decode the full-resolution source frame every time."""
    labels_csv = session_dir / "labels.csv"
    df = pd.read_csv(labels_csv)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    out_dir = CACHE_DIR / session_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, r in df.iterrows():
        cache_path = out_dir / r["frame_file"]
        if not cache_path.exists():
            frame = cv2.imread(str(session_dir / "frames" / r["frame_file"]))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            res = landmarker.detect(mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if not res.face_landmarks:
                continue
            crop = face_crop(frame, res.face_landmarks[0], h, w)
            if crop is None:
                continue
            cv2.imwrite(str(cache_path), crop)
        rows.append({"path": str(cache_path), "label": int(r["label"]),
                      "session": session_dir.name})
    return pd.DataFrame(rows)


class FaceCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool):
        self.df = df.reset_index(drop=True)
        self.transform = TRAIN_TRANSFORM if train else EVAL_TRANSFORM

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
        return self.transform(img), int(r["label"])


def build_model(unfreeze: str):
    """NITEC's exact architecture (torchvision BasicBlock ResNet-18, 2-class
    head), loaded from the pretrained checkpoint rather than re-derived --
    see nitec/model.py and nitec/classifier.py in the installed `nitec`
    package for the reference this mirrors."""
    from nitec.model import ResNet
    model = ResNet(BasicBlock, [2, 2, 2, 2], 2)
    state = torch.load(NITEC_BASE, map_location="cpu")
    model.load_state_dict(state.get("model_state_dict", state))

    if unfreeze == "head":
        train_from = ("layer4", "classifier")
    elif unfreeze == "layer4":
        train_from = ("layer4", "classifier")
    elif unfreeze == "all":
        train_from = ("",)
    else:
        raise ValueError(unfreeze)

    for name, p in model.named_parameters():
        p.requires_grad = unfreeze == "all" or any(name.startswith(t) for t in train_from)
    return model


def train(model, train_df, epochs, lr, batch_size, device):
    ds = FaceCropDataset(train_df, train=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)
    model.to(device).train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    crit = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        print(f"    epoch {epoch + 1}/{epochs}  loss {loss_sum / total:.4f}  "
              f"train acc {correct / total:.3f}")
    return model


@torch.no_grad()
def evaluate(model, df, device, batch_size=64):
    ds = FaceCropDataset(df, train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.to(device).eval()
    probs, labels = [], []
    for x, y in dl:
        out = torch.softmax(model(x.to(device)), dim=1)[:, 1]
        probs.extend(out.cpu().numpy())
        labels.extend(y.numpy())
    probs, labels = np.array(probs), np.array(labels)
    auc = roc_auc_score(labels, probs)
    acc = ((probs >= 0.5).astype(int) == labels).mean()
    return auc, acc, len(labels)


def main(args):
    import importlib
    inf = importlib.import_module("4_inference")
    landmarker = inf.build_face_landmarker()

    session_dirs = [Path(s) for s in args.sessions]
    print("Building/loading face-crop cache (once per frame, reused across folds)...")
    per_session = {}
    for sd in session_dirs:
        g = build_cache(sd, landmarker)
        per_session[sd.name] = g
        print(f"  {sd.name}: {len(g)} usable frames "
              f"({int((g.label == 1).sum())} contact / {int((g.label == 0).sum())} away)")
    landmarker.close()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    print(f"\n=== Leave-one-session-out CV (unfreeze={args.unfreeze}, "
          f"{args.epochs} epochs, lr={args.lr}) ===")
    fold_results = []
    names = list(per_session.keys())
    for held_out in names:
        train_df = pd.concat([g for n, g in per_session.items() if n != held_out],
                              ignore_index=True)
        val_df = per_session[held_out]
        print(f"\n-- held out: {held_out} "
              f"(train {len(train_df)} frames from {len(names) - 1} sessions) --")
        model = build_model(args.unfreeze)
        train(model, train_df, args.epochs, args.lr, args.batch_size, device)
        auc, acc, n = evaluate(model, val_df, device)
        print(f"    held-out AUC {auc:.3f}  accuracy {acc:.3f}  (n={n})")
        fold_results.append({"session": held_out, "auc": auc, "acc": acc, "n": n})

    aucs = [f["auc"] for f in fold_results]
    print("\n=== per-session AUC (session-level hold-out, not pooled) ===")
    for f in fold_results:
        print(f"  {f['session']:28s}  AUC {f['auc']:.3f}  acc {f['acc']:.3f}  n={f['n']}")
    print(f"  mean {np.mean(aucs):.3f}   spread [{min(aucs):.3f}, {max(aucs):.3f}]")

    print(f"\n=== Final checkpoint: fine-tuning on all {len(names)} sessions ===")
    full_df = pd.concat(per_session.values(), ignore_index=True)
    final_model = build_model(args.unfreeze)
    train(final_model, full_df, args.epochs, args.lr, args.batch_size, device)

    out_path = SCRIPT_DIR / "models" / "nitec_finetune_trackA.pth"
    torch.save(final_model.state_dict(), out_path)
    checkpoint_meta.save_meta(
        out_path,
        base_checkpoint="nitec_rs18_e20.pth",
        architecture="resnet18 (torchvision BasicBlock, 2-class)",
        fine_tuned_on=names,
        n_frames=len(full_df),
        unfreeze=args.unfreeze,
        epochs=args.epochs,
        lr=args.lr,
        loso_cv_auc_mean=float(np.mean(aucs)),
        loso_cv_auc_per_session={f["session"]: f["auc"] for f in fold_results},
        caveat="single-subject data; per-session hold-out only, not "
               "person-independent -- see RECOVERY_PLAN.md",
    )
    print(f"\nSaved -> {out_path}")
    print("Provenance sidecar written -- see checkpoint_meta.describe() for the full record.")
    print("\nThe LOSO-CV numbers above are the honest estimate of this checkpoint's "
          "generalization; evaluate it further with rescore_frames.py on any new "
          "session before trusting it beyond this data.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", default=DEFAULT_SESSIONS,
                     help="session directories to use (must have passed validate_capture.py)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--unfreeze", choices=["head", "layer4", "all"], default="layer4",
                     help="which layers to fine-tune; 'layer4' unfreezes the last "
                          "residual block + classifier (default, safest for ~10k "
                          "single-subject frames), 'all' fine-tunes the whole network")
    main(ap.parse_args())
