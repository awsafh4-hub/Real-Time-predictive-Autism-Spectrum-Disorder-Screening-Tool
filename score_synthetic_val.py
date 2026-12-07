"""
score_synthetic_val.py - the synthetic-only gaze models scored on held-out UnityEyes images (Research Question 1).

    python score_synthetic_val.py

Rebuilds 3_train.py's validation split exactly (2_dataset.get_dataloaders: the same 10,018 files, 80/20,
random_split seed 42 -> 2,003 images), which no weights were trained on. Two caveats for the report: the best
epoch was picked on this split, and gaze_model.pth's BatchNorm statistics were refitted on it, so the numbers
are a validation score (slightly optimistic), not a separate test set.

Per model: angular error (mean, median), plus the eye-contact decision live mode makes (gaze within 15 deg of
straight ahead) scored against the same rule applied to the true angle: accuracy, Cohen's kappa, ROC-AUC.
Writes results/synthetic_val_metrics.json.
"""
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, roc_auc_score

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
ds = importlib.import_module("2_dataset")
tr = importlib.import_module("3_train")

MODELS = {"gaze_model.pth (synthetic, augmented, BN refitted; the live default)": "gaze_model.pth",
          "gaze_model_v1_noaug.pth (synthetic, first run, no augmentation)": "gaze_model_v1_noaug.pth"}
THRESHOLD = 15.0                                   # 4_inference.py --threshold default


def deviation_deg(pitch_yaw):
    """Angle between the gaze and straight ahead (pitch = yaw = 0), in degrees."""
    p, y = pitch_yaw[:, 0], pitch_yaw[:, 1]
    return np.degrees(np.arccos(np.clip(np.cos(p) * np.cos(y), -1, 1)))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader, full = ds.get_dataloaders(batch_size=128, num_workers=0, augment=False)
    labels = torch.cat([y for _, y in val_loader]).numpy()
    true_dev = deviation_deg(labels)
    true_contact = (true_dev <= THRESHOLD).astype(int)
    out = {"n_val": len(labels), "n_total": len(full), "split": "3_train.py val split (80/20, seed 42)",
           "threshold_deg": THRESHOLD, "true_contact_share": round(float(true_contact.mean()), 3),
           "true_deviation_deg_median": round(float(np.median(true_dev)), 1), "models": {}}
    for name, file in MODELS.items():
        model = tr.load_model(SCRIPT_DIR / "models" / file, device).to(device)
        with torch.no_grad():
            pred = torch.cat([model(x.to(device)).cpu() for x, _ in val_loader]).numpy()
        pv, tv = tr.angles_to_vec(*torch.tensor(pred).T), tr.angles_to_vec(*torch.tensor(labels).T)
        err = np.degrees(np.arccos((pv * tv).sum(-1).clamp(-1, 1).numpy()))
        pred_dev = deviation_deg(pred)
        pred_contact = (pred_dev <= THRESHOLD).astype(int)
        out["models"][name] = dict(
            angular_error_mean_deg=round(float(err.mean()), 2),
            angular_error_median_deg=round(float(np.median(err)), 2),
            contact_accuracy=round(float((pred_contact == true_contact).mean()), 3),
            contact_kappa=round(float(cohen_kappa_score(true_contact, pred_contact)), 3),
            contact_auc=round(float(roc_auc_score(true_contact, -pred_dev)), 3))
        print(name, out["models"][name], flush=True)
    path = SCRIPT_DIR / "results" / "synthetic_val_metrics.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
