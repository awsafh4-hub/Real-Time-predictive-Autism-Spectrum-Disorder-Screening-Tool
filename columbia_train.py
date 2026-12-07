"""
Train the student's OWN eye-contact classifier on Columbia Gaze face crops
(made by columbia_prepare.py), split by person.

ResNet-18 from ImageNet weights (NOT from NITEC weights, so it is genuinely
the student's own model). Best epoch chosen by validation AUC. Reports AUC,
balanced accuracy and Cohen's kappa on the held-out test people, overall and
by head pose.

Usage:
    python columbia_train.py                  # loose rule (contact = within 5 deg)
    python columbia_train.py --rule strict    # contact = exactly 0/0
    python columbia_train.py --epochs 1 --limit 300   # quick smoke test
    python columbia_train.py --arch vgg16_bn --out-dir results/backbone_comparison ...   # other backbones
        (compare_backbones.py runs these; --out-dir keeps them away from the live model's files)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SCRIPT_DIR = Path(__file__).parent
ROOT = SCRIPT_DIR / "data" / "columbia"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def webcam_degrade(img):
    """Columbia is sharp DSLR studio footage; make it look more like a webcam:
    random down/up-scale blur plus sensor noise."""
    img = np.asarray(img)
    if np.random.rand() < 0.7:
        s = np.random.randint(80, 224)
        img = cv2.resize(cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA),
                         (224, 224), interpolation=cv2.INTER_LINEAR)
    if np.random.rand() < 0.5:
        img = np.clip(img + np.random.normal(0, np.random.uniform(2, 10), img.shape), 0, 255).astype(np.uint8)
    return img


EVAL_T = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224, 224)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
def make_train_t(blur, flip):
    return transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((224, 224)),
        # flip mirrors head and gaze together, so the label survives -- but only
        # on a FACE crop. gaze_common's eye crop is left-eye-only, so flipping it
        # manufactures right eyes that never occur in the data.
        *([transforms.RandomHorizontalFlip()] if flip else []),
        transforms.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.9, 1.1)),
        transforms.ColorJitter(0.4, 0.4, 0.3, 0.03),
        *([transforms.Lambda(webcam_degrade)] if blur else []),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Crops(Dataset):
    def __init__(self, df, label_col, train, blur=True, flip=True):
        self.df, self.col = df.reset_index(drop=True), label_col
        self.t = make_train_t(blur, flip) if train else EVAL_T

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.t(cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)), int(r[self.col])


class SimpleCNN(nn.Module):
    """A plain 4-block CNN with random starting weights: the no-transfer-learning baseline."""

    def __init__(self):
        super().__init__()
        blocks = []
        for cin, cout in [(3, 32), (32, 64), (64, 128), (128, 256)]:
            blocks += [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch="resnet18"):
    """A torchvision ImageNet model with its last layer swapped for 2 classes (away, contact).
    ResNets keep it in .fc; VGG, MobileNetV2 and EfficientNet in .classifier[-1].
    "<model>_scratch" = the same model with random starting weights (no transfer learning);
    "simple_cnn" = SimpleCNN."""
    if arch == "simple_cnn":
        return SimpleCNN()
    scratch = arch.endswith("_scratch")
    m = getattr(models, arch.removesuffix("_scratch"))(weights=None if scratch else "IMAGENET1K_V1")
    if hasattr(m, "fc"):
        m.fc = nn.Linear(m.fc.in_features, 2)
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


@torch.no_grad()
def predict(model, df, col, device):
    model.eval()
    probs = []
    # num_workers=0: on Windows every new worker pool costs ~15-20 s to start
    for x, _ in DataLoader(Crops(df, col, False), batch_size=64, num_workers=0):
        probs.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def summarise(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"n": int(len(y)), "contact": int(y.sum()),
            "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            "bal_acc": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred))}


def main(a):
    col = f"label_{'loose' if a.rule == 'loose' else 'strict'}"
    df = pd.read_csv(ROOT / a.manifest)
    if a.limit:
        df = df.groupby("split", group_keys=False).apply(lambda g: g.sample(min(len(g), a.limit), random_state=0))
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    print(f"rule={a.rule}  train {len(tr)} / val {len(va)} / test {len(te)}  "
          f"(contact: {tr[col].sum()} / {va[col].sum()} / {te[col].sum()})")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(a.arch).to(device)
    n_pos = tr[col].sum()
    w = torch.tensor([1.0, (len(tr) - n_pos) / max(n_pos, 1)], dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loader = DataLoader(Crops(tr, col, True, blur=not a.no_blur, flip=not a.no_flip), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        persistent_workers=a.workers > 0, drop_last=True)

    # suffix from the manifest name: manifest.csv -> "", manifest_eye2.csv ->
    # "_eye2". A substring test ("eye" in name) matched eye2 as well and
    # silently overwrote the single-eye checkpoint with the both-eye one.
    tag = (a.rule + ("_noblur" if a.no_blur else "") + a.manifest[len("manifest"):-len(".csv")]
           + ("" if a.arch == "resnet18" else f"_{a.arch}"))
    model_dir = res_dir = a.out_dir
    if a.out_dir is None:
        model_dir, res_dir = SCRIPT_DIR / "models", SCRIPT_DIR / "results"
    else:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        tag += "_resnet18" if a.arch == "resnet18" else ""
    out = model_dir / f"columbia_classifier_{tag}.pth"
    best_auc, best_ep = -1, -1
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        pv = predict(model, va, col, device)
        auc = roc_auc_score(va[col], pv)
        print(f"epoch {ep}/{a.epochs}  loss {tot / len(loader):.4f}  val AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc, best_ep = auc, ep
            torch.save(model.state_dict(), out)   # checkpoint every improvement

    train_s = round(time.time() - t0)
    model.load_state_dict(torch.load(out, map_location=device))
    pv = predict(model, va, col, device)
    fpr, tpr, thr = roc_curve(va[col], pv)
    cut = float(thr[np.argmax(tpr - fpr)])          # Youden's J, picked on VAL only
    pt = predict(model, te, col, device)
    te = te.assign(prob=pt)

    res = {"arch": a.arch, "rule": a.rule, "no_blur": a.no_blur, "train_seconds": train_s, "best_epoch": best_ep, "val_auc": best_auc, "cutoff_from_val": cut,
           "test_overall": summarise(te[col].values, pt, cut),
           "test_by_head_pose": {str(k): summarise(g[col].values, g.prob.values, cut)
                                 for k, g in te.groupby("head_pose")}}
    (res_dir / f"columbia_{tag}_metrics.json").write_text(json.dumps(res, indent=1))
    te.to_csv(res_dir / f"columbia_{tag}_test_predictions.csv", index=False)
    (model_dir / f"columbia_classifier_{tag}.json").write_text(json.dumps(
        {"arch": f"{a.arch}_imagenet", "rule": a.rule, "best_epoch": best_ep, "val_auc": best_auc,
         "cutoff": cut, "manifest": a.manifest, "flip": not a.no_flip, "blur": not a.no_blur,
         "input": ("gaze_common.tight_crop_eye (left eye)" if "eye" in a.manifest
                   else "finetune_nitec.face_crop (30% margin)") + ", 224x224, ImageNet norm"}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rule", choices=["loose", "strict"], default="loose")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-blur", action="store_true", help="drop the webcam blur/noise augmentation")
    p.add_argument("--no-flip", action="store_true", help="drop horizontal flip (required for eye crops)")
    p.add_argument("--manifest", default="manifest.csv", help="manifest.csv (face) or manifest_eye.csv")
    p.add_argument("--limit", type=int, default=0, help="smoke test: cap rows per split")
    p.add_argument("--arch", default="resnet18", help="torchvision model name, e.g. resnet50, vgg16_bn, "
                   "mobilenet_v2, efficientnet_b0 (not resnet18: the name gets an _<arch> suffix)")
    p.add_argument("--out-dir", type=Path, default=None, help="write the checkpoint and results here instead of "
                   "models/ and results/ (the live model's folders)")
    p.add_argument("--workers", type=int, default=4, help="data-loading processes (fewer = less RAM)")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
