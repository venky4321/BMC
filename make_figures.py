"""
make_figures.py - figures from run outputs (results.json written by main.py), PNG under results/figures/.

  fig_sens_vs_fa.png        event sensitivity vs realised FA/24h at the three budgets, per method (95% patient-bootstrap CI)
  fig_fa_reduction.png      FA/24h per method and budget (bars with CI) and FA reduction of `ours` vs the baselines
  fig_calibration.png       reliability diagrams (test, after temperature scaling)
  fig_per_patient.png       per-patient FA/24h of `ours` vs fixed late fusion and vs the confidence-only TTA filter
  fig_coupling_lag.png      lag distribution of usable ictal-tachycardia coupling (annotation-based, coupling_coverage.json)
  fig_gate_weights.png      distribution of the quality-gate modality weights of the `ours` source network

Usage: python code/make_figures.py --results results/official_seed0 [results/loco_seed0] \
           [--coverage results/coupling_coverage.json] [--out results/figures]
Figures built from results/smoke (synthetic) are refused unless --allow-smoke is given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import bootstrap_patient_counts, pooled_from_counts

MAIN_METHODS = ["ours", "ours_no_tta", "fixed_late_fusion", "foundation", "tta_confidence_only",
                "tta_quality_only", "tta_coupling_only"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def load_run(d: str) -> dict:
    """Merge all folds of a run: per method -> counts per budget, window info."""
    with open(os.path.join(d, "results.json"), encoding="utf-8") as f:
        res = json.load(f)
    out = {"methods": {}, "gate": None, "folds": list(res)}
    for fold, r in res.items():
        for m, v in r.items():
            if m.startswith("_"):
                continue
            t = out["methods"].setdefault(m, {"counts": {}, "rel": [], "auprc": []})
            for b, o in v["ops"].items():
                t["counts"].setdefault(float(b), {}).update(o["test"]["per_patient"])
            t["rel"].append(v["window"].get("reliability"))
            t["auprc"].append(v["window"]["auprc"])
        g = r.get("_info", {}).get("gate")
        if g and out["gate"] is None:
            out["gate"] = g
    return out


def _summary(counts: dict, n_boot: int = 500) -> dict:
    s = pooled_from_counts(counts)
    s.update(bootstrap_patient_counts(counts, n_boot))
    return s


def fig_sens_vs_fa(run, path, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for m in MAIN_METHODS:
        if m not in run["methods"]:
            continue
        pts = [(b, _summary(c)) for b, c in sorted(run["methods"][m]["counts"].items())]
        x = [p[1]["fa_per_24h"] for p in pts]
        y = [100 * p[1]["sensitivity"] for p in pts]
        lo = [100 * (p[1]["sensitivity"] - p[1]["sensitivity_ci95"][0]) for p in pts]
        hi = [100 * (p[1]["sensitivity_ci95"][1] - p[1]["sensitivity"]) for p in pts]
        ax.errorbar(x, y, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], marker="o", capsize=2, label=m,
                    lw=2 if m == "ours" else 1)
    ax.set_xlabel("realised false alarms / 24 h (test)")
    ax.set_ylabel("event-level sensitivity (%)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_fa_reduction(run, path, title):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    meths = [m for m in MAIN_METHODS if m in run["methods"]]
    budgets = sorted(run["methods"][meths[0]]["counts"])
    w = 0.8 / len(meths)
    for i, m in enumerate(meths):
        v = [_summary(run["methods"][m]["counts"][b]) for b in budgets]
        fa = [s["fa_per_24h"] for s in v]
        err = [[max(0, s["fa_per_24h"] - s["fa_per_24h_ci95"][0]) for s in v],
               [max(0, s["fa_per_24h_ci95"][1] - s["fa_per_24h"]) for s in v]]
        ax[0].bar(np.arange(len(budgets)) + i * w, fa, w, yerr=err, capsize=1, label=m)
    ax[0].set_xticks(np.arange(len(budgets)) + 0.4 - w / 2)
    ax[0].set_xticklabels([f"budget {b:g}/24 h" for b in budgets])
    ax[0].set_ylabel("realised FA / 24 h (test)")
    ax[0].legend(fontsize=6)
    ax[0].set_title(title, fontsize=9)
    if "ours" in run["methods"]:
        for ref in ("fixed_late_fusion", "foundation", "ours_no_tta", "tta_confidence_only"):
            if ref not in run["methods"]:
                continue
            red = []
            for b in budgets:
                fb = pooled_from_counts(run["methods"][ref]["counts"][b])["fa_per_24h"]
                fo = pooled_from_counts(run["methods"]["ours"]["counts"][b])["fa_per_24h"]
                red.append(100 * (fb - fo) / fb if fb > 0 else np.nan)
            ax[1].plot(budgets, red, marker="o", label=f"vs {ref}")
        ax[1].axhline(0, color="k", lw=0.5)
        ax[1].set_xlabel("FA budget / 24 h")
        ax[1].set_ylabel("FA reduction of ours (%) (negative = ours has more FA)")
        ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_calibration(run, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    for m in ("ours", "ours_no_tta", "fixed_late_fusion", "foundation"):
        if m not in run["methods"]:
            continue
        mp, fp, ct = [], [], []
        for rel in run["methods"][m]["rel"]:
            if rel:
                mp.append(rel["mean_prob"]); fp.append(rel["frac_pos"]); ct.append(rel["count"])
        if not mp:
            continue
        ct = np.array(ct, float)
        mpv = np.array([[np.nan if v is None else v for v in r] for r in mp], float)
        fpv = np.array([[np.nan if v is None else v for v in r] for r in fp], float)
        wt = np.where(np.isfinite(mpv), ct, 0)
        x = np.nansum(np.nan_to_num(mpv) * wt, 0) / np.maximum(wt.sum(0), 1)
        y = np.nansum(np.nan_to_num(fpv) * wt, 0) / np.maximum(wt.sum(0), 1)
        ok = wt.sum(0) > 0
        ax.plot(x[ok], y[ok], marker="o", ms=3, label=m)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("mean predicted P(seizure)")
    ax.set_ylabel("observed ictal fraction")
    ax.set_title("Reliability (test windows)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_per_patient(run, path, budget=1.0):
    plt = _plt()
    if "ours" not in run["methods"]:
        return
    refs = [m for m in ("fixed_late_fusion", "tta_confidence_only") if m in run["methods"]]
    if not refs:
        return
    fig, ax = plt.subplots(1, len(refs), figsize=(5 * len(refs), 4.5), squeeze=False)
    co = run["methods"]["ours"]["counts"][budget]
    for a, m in zip(ax[0], refs):
        cm = run["methods"][m]["counts"][budget]
        pids = [p for p in co if p in cm and co[p]["hours"] > 0 and cm[p]["hours"] > 0]
        x = [cm[p]["n_fa"] / cm[p]["hours"] * 24 for p in pids]
        y = [co[p]["n_fa"] / co[p]["hours"] * 24 for p in pids]
        a.scatter(x, y, s=14)
        top = max([1.0] + x + y) * 1.05
        a.plot([0, top], [0, top], "k--", lw=0.8)
        a.set_xlabel(f"{m}: FA/24 h per patient")
        a.set_ylabel("ours: FA/24 h per patient")
        a.set_title(f"Per-patient FA/24 h at budget {budget:g} (below diagonal = ours better)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_coupling_lag(cov, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    lags = cov["lag_distribution_flat_usable_0.2"]
    for s, c in (("train", "tab:blue"), ("test", "tab:orange")):
        d = lags.get(s, {})
        if d.get("n"):
            ax.hist(d["lags_s"], bins=np.arange(0, 61, 5), alpha=0.6, color=c, label=f"{s} (n={d['n']})")
    ax.set_xlabel("EEG-onset to heart-rate-rise lag (s)")
    ax.set_ylabel("seizures with usable coupling")
    ax.set_title("Coupling lag distribution (annotation-based)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_gate(gate, path):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    edges = np.linspace(0, 1, 21)
    ctr = (edges[:-1] + edges[1:]) / 2
    ax[0].bar(ctr, gate["w_eeg_hist"], width=0.045, label="EEG weight", alpha=0.7)
    ax[0].bar(ctr, gate["w_ecg_hist"], width=0.045, label="ECG weight", alpha=0.7)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("modality weight in the quality-gated fusion")
    ax[0].set_ylabel("test windows")
    ax[0].legend(fontsize=7)
    names = ["EEG w | low EEG SQI", "EEG w | high EEG SQI", "ECG w | low ECG SQI", "ECG w | high ECG SQI"]
    vals = [gate.get(k) for k in ("mean_w_eeg_low_eeg_sqi", "mean_w_eeg_high_eeg_sqi",
                                  "mean_w_ecg_low_ecg_sqi", "mean_w_ecg_high_ecg_sqi")]
    ax[1].bar(names, [np.nan if v is None else v for v in vals], color=["tab:red", "tab:green"] * 2)
    ax[1].set_ylabel("mean weight (SQI cut 0.6)")
    ax[1].tick_params(axis="x", labelrotation=20, labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--coverage", default=None)
    ap.add_argument("--out", default=os.path.join(here, "..", "results", "figures"))
    ap.add_argument("--allow-smoke", action="store_true")
    args = ap.parse_args(argv)
    norm = [os.path.normpath(r).replace("\\", "/") for r in args.results]
    if not args.allow_smoke and any(p.rstrip("/").endswith("results/smoke") for p in norm):
        print("refusing: results/smoke is synthetic and must never be cited (use --allow-smoke for a pipeline test)")
        return 2
    os.makedirs(args.out, exist_ok=True)
    for d in args.results:
        tag = os.path.basename(os.path.normpath(d))
        run = load_run(d)
        sfx = f"_{tag}" if len(args.results) > 1 else ""
        title = f"{tag}: test patients, folds={','.join(run['folds'])}"
        fig_sens_vs_fa(run, os.path.join(args.out, f"fig_sens_vs_fa{sfx}.png"), title)
        fig_fa_reduction(run, os.path.join(args.out, f"fig_fa_reduction{sfx}.png"), title)
        fig_calibration(run, os.path.join(args.out, f"fig_calibration{sfx}.png"))
        fig_per_patient(run, os.path.join(args.out, f"fig_per_patient{sfx}.png"))
        if run["gate"]:
            fig_gate(run["gate"], os.path.join(args.out, f"fig_gate_weights{sfx}.png"))
    cov = args.coverage
    if cov is None:
        cand = os.path.join(args.results[0], "coupling_coverage.json")
        cov = cand if os.path.exists(cand) else None
    if cov and os.path.exists(cov):
        with open(cov, encoding="utf-8") as f:
            fig_coupling_lag(json.load(f), os.path.join(args.out, "fig_coupling_lag.png"))
    print("wrote figures to", os.path.abspath(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
