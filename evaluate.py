"""
evaluate.py - event-level and window-level evaluation for wearable seizure detection.

Metrics reported (all computed on continuous streams, never on shuffled windows):
  * event-level sensitivity   : fraction of seizures with >= 1 alarm in [onset-pre, offset+post]
  * false alarms per 24 h     : alarms outside every seizure interval, per 24 h of recording
  * median detection latency  : first alarm time minus seizure onset (s)
  * AUPRC                     : window-level average precision (threshold free)

Conventions (SzCORE-style any-overlap scoring, simplified; defaults in configs/experiment_config.yaml):
  * an alarm in [onset - pre_s, offset + post_s] (pre_s=30, post_s=60) detects that seizure; every other alarm is false;
    several alarms inside one tolerance interval count once (first alarm = latency); alarms are separated by a
    refractory period (300 s); no 90 s merging of predictions is applied.
  * FA/24h = false alarms / retained NON-ICTAL hours * 24 (ictal time is excluded from the denominator; cached
    background chunks are a random subset, so the rate is unbiased with the retained hours as denominator).
  * a seizure is never split across cached segments (data_loader.plan_segments keeps +-10 min around it), and
    seizures shorter than half a window produce no ictal window (affects AUPRC only, not event metrics).
  * confidence intervals resample whole PATIENTS from per-patient counts. No sample-based (per-sample) metric is
    reported; AUPRC/AUROC are window-level.

The alarm machinery itself lives in uncertainty_calibration.py; this module wraps it with
fixed-budget operating points, a patient-level bootstrap and a false-alarm-reduction helper.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from uncertainty_calibration import (FA_BUDGETS, Stream, evaluate_streams,
                                     fixed_budget_operating_points)


def auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (area under the precision-recall step curve). NaN if no positives."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels).astype(int)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    # AP = mean precision at each positive (standard step-wise definition)
    return float(precision[y == 1].sum() / n_pos)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U); NaN if one class is missing."""
    from scipy.stats import rankdata
    labels = np.asarray(labels).astype(int)
    n1, n0 = int(labels.sum()), int((1 - labels).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def window_metrics(scores_list: Sequence[np.ndarray], labels_list: Sequence[np.ndarray]) -> dict:
    """Pooled window-level AUPRC / AUROC across recordings."""
    s = np.concatenate(scores_list)
    y = np.concatenate(labels_list)
    a, prev = auprc(s, y), float(y.mean())
    # AUPRC of a random scorer equals the prevalence, so lift = AUPRC / prevalence is comparable across splits
    return {"auprc": a, "auroc": auroc(s, y), "prevalence": prev, "auprc_lift": a / prev if prev > 0 else float("nan")}


def patient_counts(streams: Sequence[Stream], patient_ids: Sequence[str], threshold: float, **kw) -> dict:
    """
    Per-patient event counts at a frozen threshold: {pid: {n_sz, n_det, n_fa, hours, latencies_s}}.
    `hours` is retained non-ictal time (the FA/24h denominator). Every recording (segment) of a patient
    is summed, so a seizure is counted once (segments never split a seizure, see data_loader.plan_segments).
    """
    out: dict = {}
    for s, pid in zip(streams, patient_ids):
        m = evaluate_streams([s], threshold, **kw)
        d = out.setdefault(pid, {"n_sz": 0, "n_det": 0, "n_fa": 0, "hours": 0.0, "latencies_s": []})
        d["n_sz"] += m["n_seizures"]
        d["n_det"] += m["n_detected"]
        d["n_fa"] += m["n_false_alarms"]
        d["hours"] += m["hours"]
        d["latencies_s"] += m["latencies_s"]
    return out


def pooled_from_counts(counts: dict, pids: Sequence[str] | None = None) -> dict:
    """Pooled sensitivity / FA per 24 h / median latency from per-patient counts."""
    pids = list(counts) if pids is None else list(pids)
    n_sz = sum(counts[p]["n_sz"] for p in pids)
    n_det = sum(counts[p]["n_det"] for p in pids)
    n_fa = sum(counts[p]["n_fa"] for p in pids)
    hours = sum(counts[p]["hours"] for p in pids)
    lats = [x for p in pids for x in counts[p]["latencies_s"]]
    return {"sensitivity": n_det / n_sz if n_sz else float("nan"),
            "fa_per_24h": n_fa / hours * 24.0 if hours > 0 else float("nan"),
            "median_latency_s": float(np.median(lats)) if lats else float("nan"),
            "n_seizures": n_sz, "n_detected": n_det, "n_false_alarms": n_fa, "hours": hours}


def bootstrap_patient_counts(counts: dict, n_boot: int = 200, seed: int = 0) -> dict:
    """
    Patient-level bootstrap 95% CI of pooled sensitivity, FA/24h and median latency: whole patients are
    resampled with replacement from per-patient counts (fast; no stream re-evaluation).
    """
    rng = np.random.default_rng(seed)
    pids = list(counts)
    sens, fa, lat = [], [], []
    for _ in range(n_boot):
        pick = [pids[i] for i in rng.integers(0, len(pids), len(pids))]
        n_sz = sum(counts[p]["n_sz"] for p in pick)
        hours = sum(counts[p]["hours"] for p in pick)
        sens.append(sum(counts[p]["n_det"] for p in pick) / n_sz if n_sz else np.nan)
        fa.append(sum(counts[p]["n_fa"] for p in pick) / hours * 24.0 if hours > 0 else np.nan)
        ls = [x for p in pick for x in counts[p]["latencies_s"]]
        lat.append(np.median(ls) if ls else np.nan)
    ci = lambda v: ([float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
                    if np.isfinite(v).any() else [float("nan"), float("nan")])
    return {"sensitivity_ci95": ci(sens), "fa_per_24h_ci95": ci(fa), "median_latency_s_ci95": ci(lat)}


def per_patient_auprc(scores_list: Sequence[np.ndarray], labels_list: Sequence[np.ndarray],
                      patient_ids: Sequence[str]) -> dict:
    """Window-level AUPRC per patient (NaN for patients without ictal windows)."""
    grp: dict = {}
    for s, y, p in zip(scores_list, labels_list, patient_ids):
        g = grp.setdefault(p, ([], []))
        g[0].append(s)
        g[1].append(y)
    return {p: auprc(np.concatenate(s), np.concatenate(y)) for p, (s, y) in grp.items()}


def reliability_bins(prob: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict:
    """Equal-width reliability-diagram bins: mean predicted probability, observed ictal fraction, count."""
    prob, labels = np.asarray(prob), np.asarray(labels)
    b = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    return {"mean_prob": [float(prob[b == k].mean()) if (b == k).any() else None for k in range(n_bins)],
            "frac_pos": [float(labels[b == k].mean()) if (b == k).any() else None for k in range(n_bins)],
            "count": [int((b == k).sum()) for k in range(n_bins)]}


def bootstrap_event_metrics(streams: Sequence[Stream], threshold: float, n_boot: int = 200,
                            seed: int = 0, patient_ids: Sequence[str] | None = None, **kw) -> dict:
    """
    Bootstrap 95% CI of sensitivity and FA/24h at a frozen threshold, resampling whole PATIENTS
    (`patient_ids` per stream; recordings are the unit if omitted).
    """
    pids = list(patient_ids) if patient_ids is not None else [str(i) for i in range(len(streams))]
    return bootstrap_patient_counts(patient_counts(streams, pids, threshold, **kw), n_boot, seed)


def operating_points(val_streams: Sequence[Stream], test_streams: Sequence[Stream],
                     budgets: Sequence[float] = FA_BUDGETS, n_boot: int = 0,
                     test_patient_ids: Sequence[str] | None = None, **kw) -> dict:
    """
    Fixed-budget operating points: threshold chosen on validation only, frozen for test.
    Returns {budget: {"val": metrics, "test": metrics(+CI, +per-patient counts)}}.
    """
    ops = fixed_budget_operating_points(val_streams, test_streams, budgets, **kw)
    pids = list(test_patient_ids) if test_patient_ids is not None else [str(i) for i in range(len(test_streams))]
    for b, v in ops.items():
        counts = patient_counts(test_streams, pids, v["test"]["threshold"], **kw)
        v["test"]["per_patient"] = counts
        if n_boot > 0:
            v["test"].update(bootstrap_patient_counts(counts, n_boot))
    return ops


def fa_reduction_pct(fa_baseline: float, fa_ours: float) -> float:
    """Relative false-alarm reduction (%) of `ours` versus a baseline at equal-or-better settings."""
    if not np.isfinite(fa_baseline) or fa_baseline <= 0:
        return float("nan")
    return float(100.0 * (fa_baseline - fa_ours) / fa_baseline)


def fa_at_matched_sensitivity(streams: Sequence[Stream], target_sens: float, **kw) -> float:
    """
    FA/24h of the lowest-FA threshold whose sensitivity >= target_sens on `streams`
    (descriptive, uses the evaluated streams; for the paper's W% use the test-set value
    with thresholds chosen on validation to match val sensitivity).
    """
    allsc = np.concatenate([s.scores for s in streams])
    cand = np.unique(np.quantile(allsc, np.linspace(0, 1, 200)))
    best = float("nan")
    for thr in cand[::-1]:  # high threshold -> low FA first
        m = evaluate_streams(streams, thr, **kw)
        if m["sensitivity"] >= target_sens:
            return m["fa_per_24h"]
    return best


def format_table(results: dict[str, dict], budgets: Sequence[float] = FA_BUDGETS) -> str:
    """Markdown table: rows = methods, columns = sensitivity / FA / latency per budget (test split)."""
    head = "| Method | AUPRC | Prev. | Lift | " + " | ".join(f"Sens@{b:g} | FA@{b:g} | Lat@{b:g}(s)" for b in budgets) + " |"
    sep = "|" + "---|" * (4 + 3 * len(budgets))
    rows = [head, sep]
    for name, r in results.items():
        cells = [name, f"{r['window']['auprc']:.4f}", f"{r['window'].get('prevalence', float('nan')):.5f}",
                 f"{r['window'].get('auprc_lift', float('nan')):.1f}x"]
        for b in budgets:
            t = r["ops"][b]["test"]
            cells += [f"{100 * t['sensitivity']:.1f}%", f"{t['fa_per_24h']:.2f}", f"{t['median_latency_s']:.1f}"]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.1).astype(int)
    s = y * 0.5 + rng.random(1000)
    print("AUPRC %.3f AUROC %.3f" % (auprc(s, y), auroc(s, y)))
