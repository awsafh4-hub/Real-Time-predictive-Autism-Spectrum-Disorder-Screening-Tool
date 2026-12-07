"""
final_results.py - the glasses study's results tables, from the saved per-participant outputs and hand labels.

    python final_results.py

Reads results/participants/<P>/{summary.json, <method>.csv}, results/labels_<P>_glasses.csv and
results/participants/<P>/questions_features.csv. Changes nothing; writes results/final/final_results.md and
results/final/per_participant.csv.

Ranges: per person, 2,000 resamples of that person's labelled frames; for a group mean, 2,000 resamples of the
PEOPLE (frames from one person are not independent, so resampling frames would give a range that is too narrow).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import sys
sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).parent
RES = HERE / "results"
OUT = RES / "final"
METHODS = {"calibrated": "Calibrated MediaPipe", "nitec": "NITEC (published)", "nitec_ft": "NITEC fine-tuned",
           "columbia": "Columbia (own ResNet-18)", "geometric_uncal": "MediaPipe, uncalibrated"}
SESSION = {**{f"P0{i}": "1 (31 Oct)" for i in range(1, 5)}, **{f"P0{i}": "2 (10 Nov)" for i in range(5, 9)},
           "P09": "3 (12 Nov)", "P10": "3 (12 Nov)", "P11": "3 (12 Nov)"}
GROUP = lambda p: "designed on" if p in ("P01", "P02", "P03", "P04") else "new people"
RNG = np.random.default_rng(0)
LOSO = RES / "columbia_glasses_loso" / "predictions.csv"
LOSO_NAME = "Columbia fine-tuned on glasses*"
LOSO_NOTE = ("*A separate experiment (`columbia_glasses_loso.py`), not part of the system. The Columbia model was "
             "fine-tuned on the hand labels of 8 other people; 2 more people set the epoch and the cutoff; the person "
             "scored was never seen. Unlike every other method here it needed hand labels from the glasses. "
             "One run, labelled frames only, no 5-frame smoothing.")


def kappa(y, p):
    return cohen_kappa_score(y, p) if len(set(y)) > 1 else np.nan


def stats(y, p):
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    fp, fn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    return dict(kappa=kappa(y, p), accuracy=(tp + tn) / len(y), sensitivity=tp / max(tp + fn, 1),
                specificity=tn / max(tn + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1))


def boot_kappa(y, p, n=2000):
    i = RNG.integers(0, len(y), (n, len(y)))
    ks = [kappa(y[r], p[r]) for r in i]
    return np.nanpercentile(ks, [2.5, 97.5])


def boot_mean(v, n=2000):
    v = np.asarray(v)
    return np.percentile(v[RNG.integers(0, len(v), (n, len(v)))].mean(axis=1), [2.5, 97.5])


def main():
    pids = sorted(p.name.split("_")[1] for p in RES.glob("labels_P*_glasses.csv"))
    rows, frames = [], []
    for pid in pids:
        s = json.loads((RES / "participants" / pid / "summary.json").read_text())
        lab = pd.read_csv(RES / f"labels_{pid}_glasses.csv")
        y = lab.eye_contact.values
        face = pd.read_csv(RES / "participants" / pid / "questions_features.csv").set_index("frame").loc[lab.frame, "face"].values
        k = {}
        for m in METHODS:
            f = RES / "participants" / pid / f"{m}.csv"
            if f.exists():
                pred = pd.read_csv(f).set_index("frame").loc[lab.frame, "eye_contact"].astype(int).values
                k[m] = kappa(y, pred)
                if m == s["chosen"]:
                    pick = pred
        best = max(("calibrated", "nitec"), key=lambda m: k[m])
        lo, hi = boot_kappa(y, pick)
        rows.append(dict(participant=pid, session=SESSION.get(pid, "?"), group=GROUP(pid), labels=len(y),
                         labels_contact=y.mean(), nitec_on_eyes_step=s["nitec_contact_on_eyes_step"],
                         picked=s["chosen"], kappa_picked=k[s["chosen"]], kappa_lo=lo, kappa_hi=hi,
                         kappa_picked_face_frames_only=kappa(y[face == 1], pick[face == 1]),
                         best_of_two=best, rule_right=s["chosen"] == best,
                         **{f"kappa_{m}": k.get(m, np.nan) for m in METHODS},
                         **{f"{key}_picked": v for key, v in stats(y, pick).items() if key != "kappa"}))
        frames.append(pd.DataFrame(dict(pid=pid, y=y, pick=pick)))
    d = pd.DataFrame(rows)
    # Separate experiment (columbia_glasses_loso.py): the Columbia model fine-tuned on the glasses labels, each person
    # scored by a model that never saw them. It used the labels for training, so it is shown apart from the rule.
    loso = pd.read_csv(LOSO) if LOSO.exists() else None
    if loso is not None:
        loso["pred"] = (loso.prob >= loso.cutoff).astype(int)
        d["kappa_columbia_glasses_loso"] = [kappa(g.y.values, g.pred.values) for g in (loso[loso.pid == p] for p in d.participant)]
    OUT.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(OUT / "per_participant.csv", index=False)

    f2 = lambda x: "" if pd.isna(x) else f"{x:.2f}"
    per = pd.DataFrame({
        "Participant": d.participant, "Session": d.session, "Group": d.group, "Labels": d.labels,
        "Contact (labels)": (d.labels_contact * 100).round(0).astype(int).astype(str) + "%",
        "NITEC on eyes step": (d.nitec_on_eyes_step * 100).round(0).astype(int).astype(str) + "%",
        "Picked": d.picked.map({"calibrated": "Calibrated", "nitec": "NITEC"}),
        "κ picked (95% range)": [f"{k:.2f} ({lo:.2f}–{hi:.2f})" for k, lo, hi in zip(d.kappa_picked, d.kappa_lo, d.kappa_hi)],
        "Accuracy": (d.accuracy_picked * 100).round(1),
        "Rule right": d.rule_right.map({True: "yes", False: "no"})})
    methods = d[["participant"] + [f"kappa_{m}" for m in METHODS]].rename(
        columns={"participant": "Participant", **{f"kappa_{m}": n for m, n in METHODS.items()}})
    if loso is not None:
        methods[LOSO_NAME] = d.kappa_columbia_glasses_loso
    methods.loc[len(methods)] = ["Mean"] + [d[c].mean() for c in d.columns if c in
                                            [f"kappa_{m}" for m in METHODS] + ["kappa_columbia_glasses_loso"]]
    methods = methods.map(lambda x: f2(x) if isinstance(x, float) else x)

    summary = []
    for name, sub in [("All", d), ("Designed on (P01–P04)", d[d.group == "designed on"]),
                      ("New people (P05 onward)", d[d.group == "new people"])]:
        lo, hi = boot_mean(sub.kappa_picked)
        oracle = sub[["kappa_calibrated", "kappa_nitec"]].max(axis=1)
        summary.append({"Group": name, "People": len(sub),
                        "Rule (mean κ, 95% range by person)": f"{sub.kappa_picked.mean():.2f} ({lo:.2f}–{hi:.2f})",
                        "Always calibrated": f2(sub.kappa_calibrated.mean()), "Always NITEC": f2(sub.kappa_nitec.mean()),
                        "Better of the two, chosen with labels": f2(oracle.mean()),
                        "Rule right": f"{int(sub.rule_right.sum())}/{len(sub)}",
                        "People with κ ≥ 0.8": int((sub.kappa_picked >= 0.8).sum())})
    allf = pd.concat(frames)
    def pooled_row(name, y, p):
        st = stats(y, p)
        return {"Method": name, "Frames": len(y), "Accuracy %": round(st["accuracy"] * 100, 1),
                "Sensitivity %": round(st["sensitivity"] * 100, 1), "Specificity %": round(st["specificity"] * 100, 1),
                "F1 %": round(st["f1"] * 100, 1), "κ": round(st["kappa"], 2)}
    pooled = [pooled_row("Picked by the rule", allf.y.values, allf.pick.values)]
    if loso is not None:
        pooled.append(pooled_row(LOSO_NAME, loso.y.values, loso.pred.values))

    md = ["# Glasses study: final results", "",
          f"{len(d)} participants, {int(d.labels.sum())} hand-labelled frames. The method for each person is picked by the "
          "rule (NITEC if it calls ≥70% of the calibration 'eyes' step contact, else calibrated MediaPipe), "
          "using the calibration clip only, never the labels.", "",
          "## Summary", "", pd.DataFrame(summary).to_markdown(index=False), "",
          "## All labelled frames pooled", "", pd.DataFrame(pooled).to_markdown(index=False), "",
          "## Per participant", "", per.to_markdown(index=False), "",
          "## Every method, κ per participant", "", methods.to_markdown(index=False), "",
          *([LOSO_NOTE, ""] if loso is not None else []),
          "Labelled frames with no face in the picture (should have been skipped): dropping them changes the "
          f"picked κ by at most {np.nanmax(np.abs(d.kappa_picked - d.kappa_picked_face_frames_only)):.2f}.", ""]
    (OUT / "final_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
