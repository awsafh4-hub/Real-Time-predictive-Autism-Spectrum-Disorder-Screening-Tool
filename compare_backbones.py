"""
compare_backbones.py - the Columbia eye-contact classifier retrained on five ImageNet backbones from the Keras
Applications list (https://keras.io/api/applications/), using their torchvision versions, under one recipe, and
scored the way live `4_inference.py --mode columbia` runs it (both eyes, probabilities averaged).

    python compare_backbones.py            # trains whatever is missing, then scores (hours on the laptop GPU)
    python compare_backbones.py --smoke    # 1 epoch on 300 crops per split -> results/backbone_comparison_smoke/

Recipe for every model, the live model's: manifest_eye2.csv (both-eye crops, split by person 44/6/6), loose
rule, no blur, no flip, 12 epochs, AdamW 3e-4, seed 0, one run each, and batch 32 (the live model used 64;
VGG16 at 64 overflows the laptop's 6 GB GPU into shared memory and ran at 20 min an epoch). The live model
(models/columbia_classifier_loose_noblur_eye2.pth) is only read: it is scored the same way as a reference row
(it was trained with batch 64 and stopped at epoch 9).

Scores: Columbia test people at the cutoff chosen on the val people (Youden's J), per eye and both eyes; the
student's 3 webcam capture sessions at that same cutoff (columbia_eval_eye2.py's numbers); GPU time for one
frame (2 eye crops) on this laptop after a warm-up. Every score set has accuracy, sensitivity, specificity,
precision and F1 (eye contact = positive) besides AUC, balanced accuracy and kappa.

Output in results/backbone_comparison/: each model's checkpoint and training log, comparison.csv,
comparison.md (every column), lecturer_table.md (accuracy, sensitivity, specificity, F1, AUC) and comparison.png.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from columbia_eval_captures import scores, youden
from columbia_eval_eye2 import columbia_split
from columbia_finetune_captures import DEV, build_cache, predict_frames
from columbia_train import build_model
from finetune_nitec import DEFAULT_SESSIONS

LIVE = SCRIPT_DIR / "models" / "columbia_classifier_loose_noblur_eye2.pth"

# ImageNet figures cited from the Keras Applications table (A100 GPU), not measured here.
# ResNet-18 is not in the Keras list: its figures are torchvision's. VGG16 is trained with batch norm
# (vgg16_bn), because plain VGG16 has none and tends not to learn with this recipe; Keras lists plain VGG16.
CITED = {
    "vgg16_bn":        dict(name="VGG16 (BN)",      top1=71.3, params_m=138.4, size_mb=528, source="Keras"),
    "resnet18":        dict(name="ResNet-18",       top1=69.8, params_m=11.7,  size_mb=45,  source="torchvision"),
    "resnet50":        dict(name="ResNet-50",       top1=74.9, params_m=25.6,  size_mb=98,  source="Keras"),
    "mobilenet_v2":    dict(name="MobileNetV2",     top1=71.3, params_m=3.5,   size_mb=14,  source="Keras"),
    "efficientnet_b0": dict(name="EfficientNet-B0", top1=77.1, params_m=5.3,   size_mb=29,  source="Keras"),
}


def train(arch, out, smoke):
    """columbia_train.py for one backbone, unless its checkpoint is already there."""
    ckpt = out / f"columbia_classifier_loose_noblur_eye2_{arch}.pth"
    if ckpt.exists():
        return ckpt
    print(f"training {arch} ...", flush=True)
    with open(out / f"train_{arch}.log", "w", encoding="utf-8") as log:
        p = subprocess.run([sys.executable, str(SCRIPT_DIR / "columbia_train.py"), "--arch", arch,
                            "--manifest", "manifest_eye2.csv", "--no-blur", "--no-flip", "--out-dir", str(out),
                            "--workers", "2", "--batch", "32", *(["--epochs", "1", "--limit", "300"] if smoke else [])],
                           cwd=SCRIPT_DIR, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0 or not ckpt.exists():
        sys.exit(f"{arch} training failed: see {out / f'train_{arch}.log'}")
    return ckpt


@torch.no_grad()
def gpu_ms_per_frame(model):
    """One live frame = a batch of 2 eye crops. Warm-up first: the first calls include cuDNN's setup.
    Median of 5 runs of 100 frames: a single run moved by up to 2x on this laptop."""
    model.eval()
    x = torch.randn(2, 3, 224, 224, device=DEV)
    for _ in range(30):
        model(x)
    runs = []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(100):
            model(x)
        torch.cuda.synchronize()
        runs.append((time.perf_counter() - t) / 100 * 1000)
    return sorted(runs)[2]


def plot(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df.gpu_ms_per_frame.notna()]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    x, w = range(len(d)), 0.38
    ax[0].bar([i - w / 2 for i in x], d.test_auc, w, label="Columbia test people")
    ax[0].bar([i + w / 2 for i in x], d.captures_auc, w, label="Own webcam captures")
    ax[0].axhline(0.5, color="k", lw=0.8, ls="--", label="chance")
    ax[0].set_ylim(0.4, 1.0)
    ax[0].set_ylabel("ROC-AUC (both eyes)")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    ax[1].bar(x, d.gpu_ms_per_frame, 0.6, color="tab:gray")
    ax[1].set_ylabel("GPU ms per frame (2 eye crops, RTX 4050)")
    for a_ in ax:
        a_.set_xticks(list(x))
        a_.set_xticklabels(d.model, rotation=15)
        a_.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=130)


def metrics(y, p, cut):
    """scores() (AUC, balanced accuracy, kappa) plus accuracy, sensitivity (eye contact caught),
    specificity (looking away caught), precision and F1, all at one cutoff. Positive class = eye contact."""
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y, (p >= cut).astype(int), labels=[0, 1]).ravel()
    sens, prec = tp / (tp + fn), (tp / (tp + fp) if tp + fp else 0.0)
    return dict(scores(y, p, cut), accuracy=round((tp + tn) / len(y), 4), sensitivity=round(sens, 4),
                specificity=round(tn / (tn + fp), 4), precision=round(prec, 4),
                f1=round(2 * prec * sens / (prec + sens), 4) if prec + sens else 0.0)


def evaluate(model, man, captures):
    """Both-eye scores the way live mode runs: cutoff chosen on the Columbia val people, then applied unchanged."""
    va = predict_frames(model, columbia_split(man, "val"))
    te = predict_frames(model, columbia_split(man, "test"))
    cut = youden(va.label.values, va.prob.values)
    cap = predict_frames(model, captures)
    row = {"cutoff": round(cut, 4)}
    for name, d in (("test", te), ("captures", cap)):
        row.update({f"{name}_{k}": v for k, v in metrics(d.label.values, d.prob.values, cut).items()
                    if k not in ("n", "contact")})
    return row


LECTURER_COLS = {"accuracy": "Accuracy", "sensitivity": "Sensitivity", "specificity": "Specificity",
                 "f1": "F1 score", "auc": "AUC"}


def lecturer_table(df):
    """The two report tables: Columbia test people and own webcam captures."""
    parts = []
    for name, title in (("test", "Columbia test people (6 unseen people, 630 photos, 90 eye contact)"),
                        ("captures", "Own webcam captures (one person, 9,557 frames)")):
        t = df[["model"] + [f"{name}_{k}" for k in LECTURER_COLS]].copy()
        t.columns = ["Model"] + list(LECTURER_COLS.values())
        parts.append(f"### {title}\n\n" + t.to_markdown(index=False, floatfmt=".3f"))
    return ("\n\n".join(parts) + "\n\nPositive class = eye contact. Sensitivity = eye contact correctly detected; "
            "specificity = looking away correctly detected. Cutoff chosen on the 6 Columbia validation people "
            "(Youden's J) and applied unchanged to both test sets.\n")


def main(a):
    out = SCRIPT_DIR / "results" / ("backbone_comparison_smoke" if a.smoke else "backbone_comparison")
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(SCRIPT_DIR / "data" / "columbia" / "manifest_eye2.csv")
    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(SCRIPT_DIR / "models" / "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.5))
    captures = pd.concat([build_cache(SCRIPT_DIR / s, landmarker) for s in DEFAULT_SESSIONS], ignore_index=True)

    rows = []
    for arch in a.archs:
        ckpt = train(arch, out, a.smoke)
        trained = json.loads((out / f"columbia_loose_noblur_eye2_{arch}_metrics.json").read_text())
        model = build_model(arch).to(DEV)
        model.load_state_dict(torch.load(ckpt, map_location=DEV))
        c = CITED[arch]
        rows.append({"model": c["name"], "imagenet_top1_%": c["top1"], "params_M": c["params_m"],
                     "cited_from": c["source"],
                     "checkpoint_MB": round(ckpt.stat().st_size / 2**20, 1),
                     "train_min": round(trained["train_seconds"] / 60, 1), "best_epoch": trained["best_epoch"],
                     "test_auc_per_eye": round(trained["test_overall"]["auc"], 3),
                     **evaluate(model, man, captures), "gpu_ms_per_frame": round(gpu_ms_per_frame(model), 2)})
        print(rows[-1], flush=True)
        del model
        torch.cuda.empty_cache()

    live = build_model().to(DEV)                    # the live model, only read
    live.load_state_dict(torch.load(LIVE, map_location=DEV))
    rows.append({"model": "ResNet-18 (live model, epoch 9)", "imagenet_top1_%": 69.8, "params_M": 11.7,
                 "cited_from": "torchvision", "best_epoch": 9, **evaluate(live, man, captures)})
    df = pd.DataFrame(rows)
    (out / "lecturer_table.md").write_text(lecturer_table(df), encoding="utf-8")
    df.to_csv(out / "comparison.csv", index=False)
    (out / "comparison.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    print(df.to_string(index=False))

    plot(df, out)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=list(CITED), choices=list(CITED))
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 300 crops per split, separate folder")
    main(ap.parse_args())
