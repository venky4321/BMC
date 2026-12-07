"""
coupling_coverage.py - N4: how many annotated seizures show usable ictal-tachycardia coupling?

ANNOTATION-BASED analysis. For every annotated seizure of the processed subjects, the heart-rate trace of its
cached segment is scored with `CouplingScorer.score_event(hr, onset)` at the annotated onset. The scorer is the
same one used at test time, but at test time the onset is the label-free EEG detection, so this analysis
describes how often the physiological signal the filter relies on EXISTS, not detector performance.

A seizure has "usable coupling" when score > 0.2 and the posterior lag is finite (the criterion that
`main.estimate_population_prior` uses to build the lag prior); the same is reported at score > 0.5 (the
`tta.coupling_thr` used for positive pseudo-labels). Two scorings are given:
  flat     : default flat lag prior (primary; no fitted quantity involved)
  fitted   : population lag prior fitted on the usable TRAINING lags only
Reported splits: official train (sub-001..096) / test (sub-097..125), seizure type (eventType and coarse awareness
class), vigilance, proxy group, patient level (share of patients with >= 1 usable seizure) and the lag distribution.

Outputs (in --out): coupling_coverage.json, coupling_coverage.csv (one row per seizure),
figures/coupling_coverage.png.

Usage: python code/coupling_coverage.py --processed-root data/processed --out results [--subjects sub-001,...]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from coupling_score import CouplingScorer, fit_population_prior
from data_loader import iter_cached_refs, official_split_ids, patient_group
from feature_extraction import hr_trace

THR_USABLE, THR_STRICT = 0.2, 0.5


def coarse_type(event_type: str) -> str:
    """sz_foc_a_* -> aware, sz_foc_ia_* -> impaired awareness, sz_foc_ua_* -> unknown awareness, others by token."""
    parts = event_type.split("_")
    if len(parts) >= 3 and parts[1] == "foc":
        tok = parts[2]
        return {"a": "focal aware", "ia": "focal impaired-awareness", "ua": "focal unknown-awareness",
                "f2b": "focal to bilateral"}.get(tok, "focal other")
    return "other/unclassified"


def _segment_hr(ref, cache_dir):
    path = None
    if cache_dir:
        key = f"{os.path.basename(ref.meta['path'])[:-4]}_{int(round(ref.meta['start_s']))}"
        path = os.path.join(cache_dir, f"{key}_hr.npz")   # same cache file as main.py
        if os.path.exists(path):
            try:
                with np.load(path) as z:
                    return z["hr"]
            except Exception:
                pass
    hr = hr_trace(ref.ecg, ref.fs).astype(np.float32)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez(tmp, hr=hr)
        os.replace(tmp, path)
    return hr


def collect(processed_root: str, subjects, scorer_kw: dict, cache_dir) -> list[dict]:
    flat = CouplingScorer(**scorer_kw)
    ids = official_split_ids()
    train_set = set(ids["train"])
    rows = []
    refs = [r for r in iter_cached_refs(processed_root, subjects, bg_keep_override=0.0) if r.seizures]
    for i, ref in enumerate(refs):
        hr = _segment_hr(ref, cache_dir)
        for (on, off), ev in zip(ref.seizures, ref.meta["seizure_events"]):
            base, sd = flat.baseline(hr, float(on))
            r = flat.score_event(hr, float(on))
            peak = np.nan
            if np.isfinite(base):
                a, b = int(on), int(min(off + 60.0, on + flat.max_lag_s + 60.0))
                seg = hr[max(a, 0):max(b, a + 1)]
                seg = seg[np.isfinite(seg)]
                peak = float(seg.max() - base) if len(seg) else np.nan
            rows.append({
                "subject": ref.patient_id, "run": ref.meta["run"], "onset_s_in_run": float(ev["onset"]),
                "duration_s": float(ev["offset"] - ev["onset"]),
                "split": "train" if ref.patient_id in train_set else "test",
                "group": patient_group(ref.patient_id), "eventType": ev["eventType"],
                "type_coarse": coarse_type(ev["eventType"]), "vigilance": ev.get("vigilance", "n/a"),
                "baseline_available": bool(np.isfinite(base)), "hr_peak_delta_bpm": peak,
                "score_flat": r.score, "lag_flat": r.lag_mean, "_on": float(on), "_hr": hr, "_ref": ref})
        if (i + 1) % 20 == 0 or i + 1 == len(refs):
            print(f"scored {i + 1}/{len(refs)} segments", flush=True)
    return rows


def _usable(score, lag, thr):
    return bool(np.isfinite(score) and score > thr and np.isfinite(lag))


def analyse(rows: list[dict], scorer_kw: dict) -> dict:
    for r in rows:
        r["usable_0.2_flat"] = _usable(r["score_flat"], r["lag_flat"], THR_USABLE)
        r["usable_0.5_flat"] = _usable(r["score_flat"], r["lag_flat"], THR_STRICT)
    train_lags = [r["lag_flat"] for r in rows if r["split"] == "train" and r["usable_0.2_flat"]]
    fitted = None
    if len(train_lags) >= 3:
        fitted = fit_population_prior(train_lags)
        sc = CouplingScorer(prior=fitted, **scorer_kw)
        for r in rows:
            res = sc.score_event(r["_hr"], r["_on"])
            r["score_fitted"], r["lag_fitted"] = res.score, res.lag_mean
            r["usable_0.2_fitted"] = _usable(res.score, res.lag_mean, THR_USABLE)
            r["usable_0.5_fitted"] = _usable(res.score, res.lag_mean, THR_STRICT)
    else:
        for r in rows:
            r.update(score_fitted=np.nan, lag_fitted=np.nan, **{"usable_0.2_fitted": False, "usable_0.5_fitted": False})

    keys = ["usable_0.2_flat", "usable_0.5_flat", "usable_0.2_fitted", "usable_0.5_fitted"]

    def frac(sub):
        n = len(sub)
        d = {"n_seizures": n}
        for k in keys:
            d[k] = {"n": int(sum(r[k] for r in sub)), "fraction": (sum(r[k] for r in sub) / n) if n else None}
        d["n_baseline_unavailable"] = int(sum(not r["baseline_available"] for r in sub))
        return d

    def group_by(field):
        out = {}
        for v in sorted({r[field] for r in rows}):
            out[v] = frac([r for r in rows if r[field] == v])
        return out

    def patients(sub):
        by = {}
        for r in sub:
            by.setdefault(r["subject"], []).append(r)
        d = {"n_patients_with_seizures": len(by)}
        for k in keys:
            ok = [p for p, rs in by.items() if any(r[k] for r in rs)]
            half = [p for p, rs in by.items() if np.mean([r[k] for r in rs]) >= 0.5]
            d[k] = {"patients_with_any_usable": len(ok),
                    "fraction_any": len(ok) / len(by) if by else None,
                    "patients_majority_usable": len(half),
                    "fraction_majority": len(half) / len(by) if by else None}
        return d

    def lag_stats(key_use, key_lag, sub):
        v = np.array([r[key_lag] for r in sub if r[key_use]], float)
        if not len(v):
            return {"n": 0}
        return {"n": int(len(v)), "median_s": float(np.median(v)), "mean_s": float(v.mean()), "sd_s": float(v.std()),
                "q05_s": float(np.percentile(v, 5)), "q25_s": float(np.percentile(v, 25)),
                "q75_s": float(np.percentile(v, 75)), "q95_s": float(np.percentile(v, 95)),
                "hist_0_60s_5s_bins": np.histogram(v, bins=12, range=(0, 60))[0].tolist(), "lags_s": v.tolist()}

    peak = np.array([r["hr_peak_delta_bpm"] for r in rows], float)
    out = {
        "analysis": "annotation-based: scorer evaluated at the ANNOTATED onset; the test-time scorer is label-free",
        "definition": {"usable": f"score > {THR_USABLE} and finite posterior lag (as in estimate_population_prior)",
                       "strict": f"score > {THR_STRICT} (tta.coupling_thr)", "max_lag_s": scorer_kw.get("max_lag_s", 60.0),
                       "flat": "default flat lag prior (primary)",
                       "fitted": f"population prior fitted on {len(train_lags)} usable TRAINING lags only",
                       "fitted_prior": None if fitted is None else {"mu_s": fitted.mu, "sigma_s": fitted.sigma}},
        "overall": frac(rows), "by_split": group_by("split"), "by_type": group_by("eventType"),
        "by_type_coarse": group_by("type_coarse"), "by_vigilance": group_by("vigilance"), "by_group": group_by("group"),
        "patients_overall": patients(rows),
        "patients_by_split": {s: patients([r for r in rows if r["split"] == s]) for s in ("train", "test")
                              if any(r["split"] == s for r in rows)},
        "lag_distribution_flat_usable_0.2": {"all": lag_stats("usable_0.2_flat", "lag_flat", rows),
                                             **{s: lag_stats("usable_0.2_flat", "lag_flat", [r for r in rows if r["split"] == s])
                                                for s in ("train", "test")}},
        "lag_distribution_fitted_usable_0.2": lag_stats("usable_0.2_fitted", "lag_fitted", rows),
        "hr_peak_delta_bpm": {"n": int(np.isfinite(peak).sum()),
                              "median": float(np.nanmedian(peak)) if np.isfinite(peak).any() else None},
    }
    return out


def write_outputs(rows, summary: dict, out_dir: str) -> None:
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    with open(os.path.join(out_dir, "coupling_coverage.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    cols = ["subject", "run", "onset_s_in_run", "duration_s", "split", "group", "eventType", "type_coarse",
            "vigilance", "baseline_available", "hr_peak_delta_bpm", "score_flat", "lag_flat", "usable_0.2_flat",
            "usable_0.5_flat", "score_fitted", "lag_fitted", "usable_0.2_fitted", "usable_0.5_fitted"]
    with open(os.path.join(out_dir, "coupling_coverage.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    plot(summary, os.path.join(out_dir, "figures", "coupling_coverage.png"))


def plot(summary: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    def bars(a, groups, title, min_n=3):
        names = [k for k, v in groups.items() if v["n_seizures"] >= min_n]
        f2 = [100 * groups[k]["usable_0.2_flat"]["fraction"] for k in names]
        f5 = [100 * groups[k]["usable_0.5_flat"]["fraction"] for k in names]
        x = np.arange(len(names))
        a.bar(x - 0.2, f2, 0.4, label="score > 0.2")
        a.bar(x + 0.2, f5, 0.4, label="score > 0.5")
        a.set_xticks(x)
        a.set_xticklabels([f"{k}\n(n={groups[k]['n_seizures']})" for k in names], rotation=45, ha="right", fontsize=7)
        a.set_ylabel("% seizures with usable coupling")
        a.set_title(title, fontsize=9)
        a.set_ylim(0, 100)

    g = {"all": summary["overall"], **summary["by_split"]}
    g.update({f"vig:{k}": v for k, v in summary["by_vigilance"].items()})
    bars(ax[0], g, "Coverage by split / vigilance (annotation-based)")
    ax[0].legend(fontsize=7)
    bars(ax[1], summary["by_type_coarse"], "Coverage by seizure type")
    lags = summary["lag_distribution_flat_usable_0.2"]
    for s, c in (("train", "tab:blue"), ("test", "tab:orange")):
        d = lags.get(s, {})
        if d.get("n"):
            ax[2].hist(d["lags_s"], bins=np.arange(0, 61, 5), alpha=0.6, color=c, label=f"{s} (n={d['n']})")
    ax[2].set_xlabel("EEG-onset to heart-rate-rise lag (s)")
    ax[2].set_ylabel("seizures")
    ax[2].set_title("Lag distribution of usable seizures", fontsize=9)
    ax[2].legend(fontsize=7)
    fig.suptitle("Ictal-tachycardia coupling coverage (scored at annotated onsets)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-root", default=os.path.join(root, "data", "processed"))
    ap.add_argument("--out", default=os.path.join(root, "results"))
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--config", default=os.path.join(root, "configs", "experiment_config.yaml"))
    args = ap.parse_args(argv)
    import yaml
    with open(args.config, encoding="utf-8") as f:
        scorer_kw = yaml.safe_load(f)["coupling"]["scorer"]
    subjects = args.subjects.split(",") if args.subjects else None
    rows = collect(args.processed_root, subjects, scorer_kw, os.path.join(args.processed_root, "_feat"))
    if not rows:
        print("no annotated seizures found")
        return 1
    summary = analyse(rows, scorer_kw)
    write_outputs(rows, summary, args.out)
    o = summary["overall"]
    print(f"{o['n_seizures']} seizures; usable(>0.2, flat) {o['usable_0.2_flat']['fraction']:.3f}; "
          f"usable(>0.5, flat) {o['usable_0.5_flat']['fraction']:.3f}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
