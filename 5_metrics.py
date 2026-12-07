"""
Step 5 — Compute eye-contact behavioural metrics from inference CSV.

Metrics 
  ec_frequency       : eye-contact events (bouts) per minute
  ec_duration_rate   : % of session time with eye contact
  ec_mean_bout_s     : mean bout length in seconds
  ec_total_s         : total eye-contact seconds

Optional: if a manual-label CSV is provided, compute Cohen's κ for validation.

Usage:
    python 5_metrics.py results/session_20250101_120000.csv
    python 5_metrics.py results/session_*.csv --labels manual_labels.csv
"""

import argparse
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score, accuracy_score

RESULTS = Path(__file__).parent / "results"


# ── Bout detection ────────────────────────────────────────────────────────────

def detect_bouts(df: pd.DataFrame, gap_tolerance_frames: int = 3, min_bout_s: float = 0.2) -> list[dict]:
    """
    Group consecutive eye_contact=1 frames into bouts.
    gap_tolerance_frames: short gaps (≤ N frames) are bridged into one bout.
    min_bout_s: bouts shorter than this (first to last contact frame) are dropped.
    Returns list of dicts: {start_s, end_s, duration_s}
    """
    contacts = df["eye_contact"].values
    times    = df["timestamp_s"].values
    bouts    = []
    in_bout  = False
    gap_count = 0
    start_s  = 0.0

    for i, (c, t) in enumerate(zip(contacts, times)):
        if c == 1:
            if not in_bout:
                start_s  = t
                in_bout  = True
            gap_count = 0
        else:
            if in_bout:
                gap_count += 1
                if gap_count > gap_tolerance_frames:
                    bouts.append({"start_s": start_s,
                                  "end_s": times[i - gap_count],
                                  "duration_s": times[i - gap_count] - start_s})
                    in_bout   = False
                    gap_count = 0

    if in_bout:
        # end at the last contact frame, not the last frame: the session may stop mid-gap
        end_s = times[len(times) - 1 - gap_count]
        bouts.append({"start_s": start_s,
                      "end_s":  end_s,
                      "duration_s": end_s - start_s})
    # a blip of a frame or two is not a look at the eyes (rounded: 0.3 - 0.1 is 0.19999 in floating point)
    return [b for b in bouts if round(b["duration_s"], 3) >= min_bout_s]


def compute_metrics(df: pd.DataFrame, gap_tolerance: int = 3) -> dict:
    """Return all metrics for one session DataFrame."""
    session_duration_s = df["timestamp_s"].max()
    if session_duration_s == 0:
        return {}

    bouts = detect_bouts(df, gap_tolerance_frames=gap_tolerance)

    ec_total_s       = sum(b["duration_s"] for b in bouts)
    ec_frequency     = len(bouts) / (session_duration_s / 60.0)
    ec_duration_rate = (ec_total_s / session_duration_s) * 100.0
    ec_mean_bout_s   = (ec_total_s / len(bouts)) if bouts else 0.0

    return {
        "session_duration_s": round(session_duration_s, 2),
        "n_frames":           len(df),
        "n_bouts":            len(bouts),
        "ec_frequency":       round(ec_frequency,     2),
        "ec_duration_rate":   round(ec_duration_rate, 2),
        "ec_mean_bout_s":     round(ec_mean_bout_s,   2),
        "ec_total_s":         round(ec_total_s,       2),
        "bouts":              bouts,
    }


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_timeline(df: pd.DataFrame, metrics: dict, title: str = "Session", save_path=None):
    """Eye-contact timeline bar + metrics panel."""
    fig, (ax_bar, ax_met) = plt.subplots(
        2, 1, figsize=(14, 4), gridspec_kw={"height_ratios": [3, 1]}
    )

    # ── Timeline strip ──
    times    = df["timestamp_s"].values
    contacts = df["eye_contact"].values

    for b in metrics.get("bouts", []):
        ax_bar.barh(0, b["duration_s"], left=b["start_s"],
                    height=0.6, color="#22c55e", alpha=0.85)

    ax_bar.set_xlim(0, times[-1])
    ax_bar.set_ylim(-0.5, 0.5)
    ax_bar.set_yticks([])
    ax_bar.set_xlabel("Time (s)")
    ax_bar.set_title(f"{title}  —  Eye-Contact Timeline", fontsize=11)
    ax_bar.axhline(0, color="#374151", linewidth=0.5)

    # ── Metrics text ──
    m = metrics
    text = (f"Frequency: {m['ec_frequency']} bouts/min    "
            f"Duration rate: {m['ec_duration_rate']}%    "
            f"Mean bout: {m['ec_mean_bout_s']}s    "
            f"Total contact: {m['ec_total_s']}s / {m['session_duration_s']}s")
    ax_met.text(0.5, 0.5, text, ha="center", va="center",
                fontsize=10, transform=ax_met.transAxes)
    ax_met.axis("off")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"Timeline saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_summary_bars(all_metrics: list[dict], labels: list[str], save_path=None):
    """Bar chart comparing metrics across sessions."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    keys   = ["ec_frequency", "ec_duration_rate", "ec_mean_bout_s"]
    titles = ["Frequency (bouts/min)", "Duration Rate (%)", "Mean Bout Length (s)"]
    cols   = ["#3b82f6", "#22c55e", "#f59e0b"]

    for ax, key, title, col in zip(axes, keys, titles, cols):
        vals = [m.get(key, 0) for m in all_metrics]
        ax.bar(labels, vals, color=col, alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)

    plt.suptitle("Eye-Contact Metrics Summary", fontsize=12)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"Summary chart saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ── Cohen's kappa validation ──────────────────────────────────────────────────

def validate_against_manual(session_csv: Path, manual_csv: Path):
    """
    Compare model predictions to manual labels.

    manual_csv format (CSV):
      frame,eye_contact
      0,1
      1,0
      ...
    """
    df_model  = pd.read_csv(session_csv)[["frame", "eye_contact"]]
    df_manual = pd.read_csv(manual_csv)[["frame", "eye_contact"]]
    df_manual = df_manual.rename(columns={"eye_contact": "manual"})

    merged = df_model.merge(df_manual, on="frame")
    kappa  = cohen_kappa_score(merged["manual"], merged["eye_contact"])
    acc    = accuracy_score(merged["manual"],    merged["eye_contact"])

    print(f"\n── Validation against manual labels ──")
    print(f"  Frames compared : {len(merged)}")
    print(f"  Accuracy        : {acc:.3f}")
    print(f"  Cohen's κ       : {kappa:.3f}  "
          f"({'✓ Meets the 0.8 target' if kappa >= 0.8 else '✗ Below the 0.8 target'})")
    return kappa, acc


# ── Main ──────────────────────────────────────────────────────────────────────

def process_csv(path: Path) -> dict:
    df = pd.read_csv(path)
    m  = compute_metrics(df)
    print(f"\n── {path.name} ──")
    for k, v in m.items():
        if k != "bouts":
            print(f"  {k:<25}: {v}")

    tl_path = RESULTS / (path.stem + "_timeline.png")
    plot_timeline(df, m, title=path.stem, save_path=tl_path)
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csvs",   nargs="+", type=Path,
                        help="One or more session CSVs from 4_inference.py")
    parser.add_argument("--labels", type=Path, default=None,
                        help="Optional manual-label CSV for Cohen's κ validation")
    args = parser.parse_args()

    all_metrics, all_names = [], []
    for p in args.csvs:
        m = process_csv(p)
        all_metrics.append(m)
        all_names.append(p.stem)

    if len(args.csvs) > 1:
        plot_summary_bars(all_metrics, all_names,
                          save_path=RESULTS / "summary_bars.png")

    if args.labels:
        if len(args.csvs) != 1:
            print("WARNING: --labels only works with a single CSV")
        else:
            validate_against_manual(args.csvs[0], args.labels)
