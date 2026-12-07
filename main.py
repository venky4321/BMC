"""
main.py - full pipeline for "Brain-Heart Coupling as a Self-Supervisory Signal":
physiology-gated self-training, i.e. EEG-to-ECG lag consistency (coupling score) as the
pseudo-label filter of test-time adaptation.

Components
  1. per-window signal quality indices (signal_quality.py)
  2. quality-gated multimodal fusion (quality_gated_fusion.SeizureClassifier)
  3. brain->heart lag model + coupling-consistency score with causal per-patient lag
     personalisation (coupling_score.py)
  4. test-time adaptation from pseudo-labels selected by a switchable filter (tta_module.py)
  5. MC-dropout + temperature-scaled scores, alarms at fixed false-alarm budgets
     (uncertainty_calibration.py)
Baselines: fixed late fusion and a foundation-style masked-patch Transformer (baselines.py).
No embedded/real-time hardware evaluation is performed; everything runs offline on CPU.

Memory model (real data)
  The cohort never sits in RAM. Records are `data_loader.LazyRecord`s (30-min..multi-hour cached
  segments). Training stacks all ictal windows plus a seeded interictal subsample (`neg_pool_ratio`);
  validation/test are processed one record at a time, keeping only per-window scores, quality,
  coupling and labels. Per-segment SQI / EEG score / HR are cached in <processed_root>/_feat.

Methods (config `methods`)
  ours                 quality+coupling-gated TTA (alias: tta_quality_coupling)
  ours_no_tta          same source network, no adaptation (alias: no_tta)
  fixed_late_fusion, foundation
  tta_confidence_only / tta_quality_only / tta_coupling_only   TTA filter ablations (N3)
  no_uncertainty       `ours` with lam=0 (MC std not used); temperature scaling stays on
  no_temperature       `ours` with T=1 (no temperature scaling); lam as chosen on validation
  no_quality_gate      inference-time ablation: SQI inputs forced to 1 (gate bypassed)

Usage
  python code/main.py --synthetic                                  # smoke test, never cited
  python code/main.py --split official --out results/official_seed0
  python code/main.py --split loco --out results/loco_seed0        # leave-one-patient-GROUP-out (proxy groups)
  python code/main.py --processed-root data/processed --subjects sub-098,sub-001 --out results/smoke_real \
         --epochs-override 1
Partial results are written to <out>/partial_*; re-running the same command resumes (per-epoch training
checkpoints, per-pass logits, per-method json). <out>/run_status.json is {"status": "RUNNING"} until every
method json exists, then {"status": "DONE"}. The v2 multi-seed driver is code/run_v2.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from baselines import FixedLateFusion, FoundationStyleModel
from coupling_score import CouplingScorer, fit_population_prior
from data_loader import (iter_cached_refs, leave_one_centre_out, make_synthetic_cohort, n_windows,
                         official_split, official_split_ids, window_record)
from evaluate import (auprc, auroc, format_table, fa_reduction_pct, operating_points, per_patient_auprc,
                      reliability_bins, window_metrics)
from feature_extraction import extract_eeg_features, hr_trace, ictal_eeg_score
from quality_gated_fusion import SeizureClassifier
from signal_quality import compute_window_sqi
from train import TrainConfig, normalise_windows, pretrain_masked, set_seed, train_model
from tta_module import TTAConfig, TestTimeAdapter
from uncertainty_calibration import (Stream, TemperatureScaling, alarm_score, expected_calibration_error,
                                     forward_with_mc)

# name -> spec. base: which trained network; tta: TTA filter (None = frozen); derive: reuse another
# method's logits; lam: uncertainty weight (None = config value); ts: temperature scaling on/off;
# sqi_one: force SQI inputs to 1 at inference.
METHOD_SPECS = {
    "ours": dict(base="ours", tta="quality_coupling"),
    "ours_no_tta": dict(base="ours"),
    "fixed_late_fusion": dict(base="fixed_late_fusion"),
    "foundation": dict(base="foundation"),
    "tta_confidence_only": dict(base="ours", tta="confidence_only"),
    "tta_quality_only": dict(base="ours", tta="quality_only"),
    "tta_coupling_only": dict(base="ours", tta="coupling_only"),
    "no_uncertainty": dict(base="ours", derive="ours", lam=0.0),            # lam=0 vs the validation-chosen lam of ours
    "no_temperature": dict(base="ours", derive="ours", ts=False),           # T=1, validation-chosen lam
    "no_quality_gate": dict(base="ours", sqi_one=True),
}
ALIASES = {"tta_quality_coupling": "ours", "no_tta": "ours_no_tta"}


# ---------------------------------------------------------------------------
# Per-record features (cached) and windows
# ---------------------------------------------------------------------------

@dataclass
class Prepared:
    """Everything the models need for one recording (all window arrays share axis 0)."""
    rec: object
    w: object                     # data_loader.WindowedRecord (raw window arrays released)
    eeg: np.ndarray               # normalised (N,2,L)
    ecg: np.ndarray               # normalised (N,1,L)
    qe: np.ndarray                # EEG SQI (computed on raw signal)
    qc: np.ndarray                # ECG SQI
    ictal_score: np.ndarray       # label-free EEG ictal-likeness
    hr: np.ndarray                # 1 Hz causal heart-rate trace
    coupling: np.ndarray | None = None
    y: np.ndarray | None = None


@dataclass
class Idx:
    """Small per-record arrays kept for validation/test (no signals)."""
    pid: str
    y: np.ndarray
    starts: np.ndarray
    qe: np.ndarray
    qc: np.ndarray
    coupling: np.ndarray
    seizures: list
    duration_s: float
    window_s: float
    meta: dict


def _cache_file(rec, dcfg, stride_s: float, kind: str, cache_dir):
    m = getattr(rec, "meta", {}) or {}
    if not cache_dir or "path" not in m:
        return None
    key = f"{os.path.basename(m['path'])[:-4]}_{int(round(m['start_s']))}"
    suffix = "hr" if kind == "hr" else f"w{dcfg['window_s']:g}_s{stride_s:g}_{kind}"
    return os.path.join(cache_dir, f"{key}_{suffix}.npz")


def _cached(path, compute):
    if path and os.path.exists(path):
        try:
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
        except Exception:
            pass
    out = compute()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, path)
    return out


def segment_hr(rec, cache_dir=None, dcfg=None) -> np.ndarray:
    d = _cached(_cache_file(rec, dcfg or {"window_s": 0}, 0.0, "hr", cache_dir),
                lambda: {"hr": hr_trace(rec.ecg, rec.fs).astype(np.float32)})
    return d["hr"]


def prepare(rec, dcfg: dict, stride_s: float, cache_dir=None) -> Prepared:
    """Window one record, compute (or load) SQI, EEG ictal score and HR trace. Labels are only stored as y."""
    w = window_record(rec, dcfg["window_s"], stride_s, dcfg["min_overlap"])

    def feats():
        qe, qc = compute_window_sqi(w.eeg, w.ecg, w.fs)
        sc = ictal_eeg_score(extract_eeg_features(w.eeg, w.fs))
        return {"qe": qe.astype(np.float32), "qc": qc.astype(np.float32), "score": np.asarray(sc, np.float32)}

    f = _cached(_cache_file(rec, dcfg, stride_s, "feat", cache_dir), feats)
    hr = segment_hr(rec, cache_dir, dcfg)
    eeg, ecg = normalise_windows(w.eeg), normalise_windows(w.ecg)
    w.eeg = w.ecg = None   # release raw windows
    return Prepared(rec, w, eeg, ecg, f["qe"], f["qc"], f["score"], hr, None, w.labels.astype(int))


def norm_windows(rec, dcfg: dict, stride_s: float):
    """Normalised (eeg, ecg) windows of one record only (features come from the Idx)."""
    w = window_record(rec, dcfg["window_s"], stride_s, dcfg["min_overlap"])
    return normalise_windows(w.eeg), normalise_windows(w.ecg)


def estimate_population_prior(train_refs, scorer_kw: dict, cache_dir=None, dcfg=None):
    """
    Fit the population lag prior from TRAINING seizures only: for each annotated onset we measure the
    heart-rate response lag with the scorer (flat prior for this measurement). Only segments that
    contain a seizure are read. Falls back to the default prior if fewer than 3 usable events exist.
    Returns (prior, n_usable_lags, lags).
    """
    scorer = CouplingScorer(**scorer_kw)
    lags = []
    for r in train_refs:
        if not r.seizures:
            continue
        hr = segment_hr(r, cache_dir, dcfg)
        for on, _ in r.seizures:
            res = scorer.score_event(hr, float(on))
            if res.score > 0.2 and np.isfinite(res.lag_mean):
                lags.append(res.lag_mean)
    return (fit_population_prior(lags) if len(lags) >= 3 else CouplingScorer(**scorer_kw).prior), len(lags), lags


def compute_coupling(p: Prepared, scorer: CouplingScorer, ccfg: dict) -> np.ndarray:
    """
    Causal per-window coupling score. With `personalise`, the patient's lag prior (kept in `scorer`
    across the patient's consecutive records) is updated after every block from events that already
    scored highly (no labels), so a block's scores only depend on data observed up to that block.
    """
    w = p.w
    n = len(p.ictal_score)
    if not ccfg["personalise"]:
        return scorer.window_scores(p.ictal_score, w.starts, w.window_s, p.hr,
                                    ccfg["eeg_thr"], ccfg["max_gap"])[0]
    out = np.zeros(n)
    B, ctx = int(ccfg["personalise_block"]), 20
    for a in range(0, n, B):
        b = min(a + B, n)
        a0 = max(0, a - ctx)       # context windows so an event spanning blocks is not cut
        sc, lg = scorer.window_scores(p.ictal_score[a0:b], w.starts[a0:b], w.window_s, p.hr,
                                      ccfg["eeg_thr"], ccfg["max_gap"])
        out[a:b] = sc[a - a0:]
        k = int(np.argmax(sc[a - a0:]))
        if sc[a - a0:][k] >= ccfg["personalise_min_score"] and np.isfinite(lg[a - a0:][k]):
            scorer.prior.update(float(lg[a - a0:][k]))
    return out


def index_split(refs, dcfg, stride_s, cache_dir, prior, ccfg, tag: str) -> list[Idx]:
    """One pass over records: features (cached), causal coupling scores, labels. Signals are dropped."""
    out, scorers, t0 = [], {}, time.time()
    for i, ref in enumerate(refs):
        p = prepare(ref, dcfg, stride_s, cache_dir)
        sc = scorers.setdefault(ref.patient_id, CouplingScorer(prior=prior.copy(), **ccfg["scorer"]))
        if len(scorers) > 1:  # records are patient-ordered: keep only the current patient's scorer
            scorers = {ref.patient_id: sc}
        p.coupling = compute_coupling(p, sc, ccfg)
        out.append(Idx(ref.patient_id, p.y, p.w.starts, p.qe, p.qc, p.coupling.astype(np.float32),
                       list(ref.seizures), float(ref.duration_s), float(p.w.window_s),
                       {k: ref.meta[k] for k in ("run", "start_s", "kind") if k in ref.meta}))
        if (i + 1) % 25 == 0 or i + 1 == len(refs):
            print(f"[{tag}] indexed {i + 1}/{len(refs)} records ({time.time() - t0:.0f}s)", flush=True)
        del p
    return out


# ---------------------------------------------------------------------------
# Training arrays (bounded memory)
# ---------------------------------------------------------------------------

def _count_windows(refs, dcfg, stride_s) -> tuple[int, int]:
    """(n_pos, n_total) windows of `refs` without reading signals."""
    L = dcfg["window_s"]
    n_pos = n_tot = 0
    for r in refs:
        n = n_windows(int(round(r.duration_s * r.fs)), r.fs, L, stride_s)
        starts = np.arange(n) * stride_s
        hit = np.zeros(n, bool)
        for on, off in r.seizures:
            ov = np.clip(np.minimum(starts + L, off) - np.maximum(starts, on), 0, None)
            hit |= ov >= dcfg["min_overlap"] * L
        n_pos += int(hit.sum())
        n_tot += n
    return n_pos, n_tot


def build_arrays(refs, dcfg, stride_s, cache_dir, max_neg: int, seed: int) -> dict:
    """
    Stack all ictal windows plus a seeded subsample of at most ~`max_neg` interictal windows.
    SQI is computed only for the kept windows (never for the whole cohort).
    """
    n_pos, n_tot = _count_windows(refs, dcfg, stride_s)
    q = min(1.0, max_neg / max(n_tot - n_pos, 1))
    rng = np.random.default_rng(seed)
    parts = {k: [] for k in ("eeg", "ecg", "qe", "qc", "y")}
    for r in refs:
        w = window_record(r, dcfg["window_s"], stride_s, dcfg["min_overlap"])
        keep = (w.labels == 1) | (rng.random(len(w.labels)) < q)
        if not keep.any():
            continue
        qe, qc = compute_window_sqi(w.eeg[keep], w.ecg[keep], w.fs)
        parts["eeg"].append(normalise_windows(w.eeg[keep]))
        parts["ecg"].append(normalise_windows(w.ecg[keep]))
        parts["qe"].append(qe.astype(np.float32))
        parts["qc"].append(qc.astype(np.float32))
        parts["y"].append(w.labels[keep].astype(int))
    if not parts["y"]:
        raise RuntimeError("no windows to stack")
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["_counts"] = {"n_pos_all": n_pos, "n_windows_all": n_tot, "neg_keep_prob": q,
                      "n_stacked": int(len(out["y"])), "n_pos_stacked": int(out["y"].sum())}
    return out


def build_model(name: str):
    if name in ("ours", "ours_no_tta"):
        return SeizureClassifier()
    if name == "fixed_late_fusion":
        return FixedLateFusion()
    if name == "foundation":
        return FoundationStyleModel()
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Streaming inference
# ---------------------------------------------------------------------------

def frozen_pass(model, refs, idxs, dcfg, stride_s, n_mc, device, sqi_one=False, tag=""):
    """Deterministic logits, MC-dropout std and gate attention for every record (frozen source model)."""
    out = []
    for ref, ix in zip(refs, idxs):
        eeg, ecg = norm_windows(ref, dcfg, stride_s)
        qe, qc = (np.ones_like(ix.qe), np.ones_like(ix.qc)) if sqi_one else (ix.qe, ix.qc)
        out.append(forward_with_mc(model, eeg, ecg, qe, qc, n_mc, device=device))
    return out


def tta_pass(model, refs, idxs, dcfg, stride_s, tta_cfg: TTAConfig, device):
    """
    Causal TTA over each patient's records in time order (one adapter per patient, state carried
    across the patient's records). Returns (logits per record, aggregate stats dict).
    """
    logits, cur, ad = [], None, None
    agg = {k: 0 for k in ("n_chunks", "n_updates", "n_resets", "n_pos", "n_neg", "n_eligible", "n_windows",
                          "n_pos_true", "n_neg_true", "n_patients")}
    agg["max_drift"] = 0.0

    def flush():
        if ad is None:
            return
        for k in agg:
            if hasattr(ad.stats, k):
                agg[k] += getattr(ad.stats, k)
        agg["n_patients"] += 1
        agg["max_drift"] = max(agg["max_drift"], max(ad.stats.drift) if ad.stats.drift else 0.0)

    for ref, ix in zip(refs, idxs):
        if ref.patient_id != cur:
            flush()
            cur, ad = ref.patient_id, TestTimeAdapter(model, tta_cfg, device)
        eeg, ecg = norm_windows(ref, dcfg, stride_s)
        logits.append(ad.adapt_stream(eeg, ecg, ix.qe, ix.qc, ix.coupling, y_diag=ix.y))
    flush()
    agg["pos_pseudo_precision"] = agg["n_pos_true"] / agg["n_pos"] if agg["n_pos"] else None
    agg["neg_pseudo_precision"] = agg["n_neg_true"] / agg["n_neg"] if agg["n_neg"] else None
    return logits, agg


def tune_tta_params(model, frozen_ours, val_refs, val_idx, dcfg, stride_s, cfg, device, path, max_cfgs=None) -> dict:
    """
    Choose TTA lr, steps_per_chunk and p_pos on the VALIDATION TTA pass only (filter = quality_coupling).
    Criterion: pooled validation-stream AUPRC of the logit margin after TTA. The frozen source model's value is
    stored for reference; a grid point is chosen even if none beats it (a null result is then reported, not hidden).
    Each grid point is saved as soon as it finishes, so a re-launch resumes.
    """
    import itertools
    tg = cfg["tta_tuning"]
    grid = [dict(lr=a, steps_per_chunk=b, p_pos=c)
            for a, b, c in itertools.product(tg["lr"], tg["steps_per_chunk"], tg["p_pos"])]
    if max_cfgs:
        grid = grid[:max_cfgs]
    y = np.concatenate([ix.y for ix in val_idx])
    margin = lambda lg: np.concatenate([l[:, 1] - l[:, 0] for l in lg])
    done = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                done = json.load(fh).get("grid", {})
        except Exception:
            done = {}
    out = {"frozen_val_auprc": auprc(margin([t[0] for t in frozen_ours["val"]]), y),
           "val_prevalence": float(y.mean()), "grid": done}
    for g in grid:
        key = json.dumps(g, sort_keys=True)
        if key in done:
            continue
        t1 = time.time()
        tc = TTAConfig(**{**cfg["tta"], **g, "filter": "quality_coupling"})
        lv, sv = tta_pass(model, val_refs, val_idx, dcfg, stride_s, tc, device)
        m = margin(lv)
        done[key] = {"params": g, "val_auprc": auprc(m, y), "val_auroc": auroc(m, y),
                     "n_updates": sv["n_updates"], "n_chunks": sv["n_chunks"], "n_pos": sv["n_pos"],
                     "pos_pseudo_precision": sv["pos_pseudo_precision"], "max_drift": sv["max_drift"]}
        print(f"  TTA tuning {g}: val AUPRC {done[key]['val_auprc']:.5f} (frozen {out['frozen_val_auprc']:.5f}), "
              f"updates {sv['n_updates']}/{sv['n_chunks']}, pos precision {sv['pos_pseudo_precision']} "
              f"({time.time() - t1:.0f}s)", flush=True)
        out["grid"] = done
        _json_dump(path, out)
    best_key = max(done, key=lambda k: (done[k]["val_auprc"] if np.isfinite(done[k]["val_auprc"]) else -1))
    out.update(best=done[best_key]["params"], beats_frozen=bool(done[best_key]["val_auprc"] > out["frozen_val_auprc"]))
    _json_dump(path, out)
    print(f"  TTA tuning best on validation: {out['best']} (beats frozen: {out['beats_frozen']})", flush=True)
    return out["best"]


def make_streams(idxs, scores) -> list[Stream]:
    return [Stream(np.asarray(s, float), ix.starts, ix.window_s, list(ix.seizures), ix.duration_s)
            for ix, s in zip(idxs, scores)]


def score_method(lg_val, sd_val, lg_test, sd_test, val_idx, test_idx, cfg, lam, use_ts: bool) -> dict:
    """
    Temperature, lam and thresholds come from validation only; metrics on test.
    lam=None: pick lam from cfg uncertainty.lam_grid by full-validation-stream AUPRC (ties -> smaller lam).
    """
    acfg = cfg["alarms"]
    akw = dict(min_consecutive=acfg["min_consecutive"], refractory_s=acfg["refractory_s"],
               pre_s=acfg["pre_s"], post_s=acfg["post_s"])
    ts = TemperatureScaling()
    y_val = [ix.y for ix in val_idx]
    if use_ts:
        ts.fit(np.concatenate(lg_val), np.concatenate(y_val))
    pv = [ts.prob(l) for l in lg_val]
    pt = [ts.prob(l) for l in lg_test]
    lam_table = None
    if lam is None:
        lam_table = {}
        for g in cfg["uncertainty"]["lam_grid"]:
            wmv = window_metrics([alarm_score(p, s, g) for p, s in zip(pv, sd_val)], y_val)
            lam_table[float(g)] = {"auprc": wmv["auprc"], "auroc": wmv["auroc"]}
        lam = max(lam_table, key=lambda g: (lam_table[g]["auprc"], -g))
        print(f"  lam chosen on validation: {lam} {lam_table}", flush=True)
    val_scores = [alarm_score(p, s, lam) for p, s in zip(pv, sd_val)]
    te_scores = [alarm_score(p, s, lam) for p, s in zip(pt, sd_test)]
    te_pids = [ix.pid for ix in test_idx]
    ops = operating_points(make_streams(val_idx, val_scores), make_streams(test_idx, te_scores),
                           acfg["budgets_fa_per_24h"], n_boot=acfg["bootstrap"], test_patient_ids=te_pids, **akw)
    y_te = [ix.y for ix in test_idx]
    wm = window_metrics(te_scores, y_te)
    prob = np.concatenate(pt)
    ycat = np.concatenate(y_te)
    wm["ece"] = expected_calibration_error(prob, ycat)
    wm["temperature"] = ts.temperature
    wm["lam"] = float(lam)
    wm["auprc_per_patient"] = per_patient_auprc(te_scores, y_te, te_pids)
    wm["reliability"] = reliability_bins(prob, ycat)
    return {"window": wm, "ops": ops, "val_window": window_metrics(val_scores, y_val),
            "selection": {"lam": float(lam), "lam_grid_val": lam_table, "temperature": ts.temperature,
                          "thresholds": {b: ops[b]["val"]["threshold"] for b in ops},
                          "val_fa_at_threshold": {b: ops[b]["val"]["fa_per_24h"] for b in ops},
                          "val_sens_at_threshold": {b: ops[b]["val"]["sensitivity"] for b in ops},
                          "thresholds_distinct": all(o.get("thresholds_distinct", True) for o in ops.values())}}

# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _pickle_dump(path, obj):
    """Atomic write: a kill mid-write never leaves a truncated file under the final name."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, path)


def _pickle_load(path):
    """Return the unpickled object, or None if missing or corrupt (caller recomputes)."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception as e:
        print(f"corrupt checkpoint {path} ({type(e).__name__}); recomputing", flush=True)
        return None


def _json_dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=1)
    os.replace(tmp, path)


def _restore(res: dict) -> dict:
    """Undo JSON key stringification of budgets and None->nan for metrics."""
    res["ops"] = {float(b): v for b, v in res["ops"].items()}
    nan = float("nan")
    for o in res["ops"].values():
        for part in ("val", "test"):
            for k, v in list(o[part].items()):
                if v is None:
                    o[part][k] = nan
    for k, v in list(res["window"].items()):
        if v is None:
            res["window"][k] = nan
    return res


# ---------------------------------------------------------------------------
# One train/val/test fold
# ---------------------------------------------------------------------------

def run_fold(train_refs, val_refs, test_refs, cfg: dict, device, tag: str, out_dir: str,
             cache_dir=None, resume: bool = True, tta_from: str | None = None, tune_tta: bool = True,
             tta_tune_max: int | None = None) -> dict:
    t0 = time.time()
    dcfg, ccfg, acfg = cfg["data"], cfg["coupling"], cfg["alarms"]
    train_stride, eval_stride = dcfg["stride_s"], dcfg.get("eval_stride_s", dcfg["stride_s"])
    tcfg = TrainConfig(**cfg["training"])
    n_mc = cfg["uncertainty"]["mc_samples"]
    pp = lambda name, ext: os.path.join(out_dir, f"partial_{tag}_{name}.{ext}")

    print(f"[{tag}] records train/val/test = {len(train_refs)}/{len(val_refs)}/{len(test_refs)}; "
          f"patients {len({r.patient_id for r in train_refs})}/{len({r.patient_id for r in val_refs})}/"
          f"{len({r.patient_id for r in test_refs})}", flush=True)

    prior, n_lag, _ = estimate_population_prior(train_refs, ccfg["scorer"], cache_dir, dcfg)
    print(f"[{tag}] population lag prior mu={prior.mu:.1f}s sigma={prior.sigma:.1f}s from {n_lag} train events",
          flush=True)

    # --- validation / test index pass (features, coupling, labels)
    val_idx = index_split(val_refs, dcfg, eval_stride, cache_dir, prior, ccfg, f"{tag}/val")
    te_idx = index_split(test_refs, dcfg, eval_stride, cache_dir, prior, ccfg, f"{tag}/test")

    methods = list(cfg["methods"])
    need_bases = sorted({METHOD_SPECS[m]["base"] for m in methods} | {
        METHOD_SPECS[METHOD_SPECS[m]["derive"]]["base"] for m in methods if "derive" in METHOD_SPECS[m]})
    for m in methods:
        if m not in METHOD_SPECS:
            raise ValueError(f"unknown method {m!r}; known: {sorted(METHOD_SPECS)}")

    # --- train each distinct source network once (weights checkpointed)
    models, train_info = {}, {}
    trd = vad = None
    for base in need_bases:
        wpath = pp(f"model_{base}", "pt")
        m = build_model(base)
        loaded = False
        if resume and os.path.exists(wpath):
            try:
                m.load_state_dict(torch.load(wpath, map_location="cpu"))
                m.to(device).eval()
                loaded = True
                print(f"[{tag}] loaded trained {base} from {wpath}", flush=True)
            except Exception as e:   # truncated or corrupt checkpoint: retrain
                print(f"[{tag}] corrupt {wpath} ({type(e).__name__}); retraining {base}", flush=True)
                m = build_model(base)
        if not loaded:
            if trd is None:
                trd = build_arrays(train_refs, dcfg, train_stride, cache_dir,
                                   int(tcfg.neg_pool_ratio * max(_count_windows(train_refs, dcfg, train_stride)[0], 1)),
                                   cfg["seed"])
                vad = build_arrays(val_refs, dcfg, train_stride, cache_dir, int(tcfg.val_neg_cap), cfg["seed"] + 1)
                print(f"[{tag}] train arrays {trd['_counts']}; val arrays {vad['_counts']}", flush=True)
            set_seed(cfg["seed"])
            ckpt = pp(f"trainckpt_{base}", "pt")
            if base == "foundation" and not (resume and os.path.exists(ckpt)):   # an epoch checkpoint already holds the pre-trained weights
                pretrain_masked(m, trd["eeg"], trd["ecg"], tcfg, device)   # label-free pre-training
            print(f"[{tag}] training {base}", flush=True)
            hist = train_model(m, trd, vad, tcfg, device, ckpt_path=ckpt if resume else None)
            torch.save(m.state_dict(), wpath + ".tmp")
            os.replace(wpath + ".tmp", wpath)
            ti = {"best_val_auprc": hist["best_val_auprc"], "epochs_run": len(hist["history"]),
                  "best_epoch": int(np.argmax([h["val_auprc"] for h in hist["history"]])) if hist["history"] else None,
                  "history": hist["history"]}
            _json_dump(pp(f"train_{base}", "json"), ti)
            train_info[base] = ti
        elif os.path.exists(pp(f"train_{base}", "json")):
            with open(pp(f"train_{base}", "json"), encoding="utf-8") as fh:
                train_info[base] = json.load(fh)
        models[base] = m
    trd = vad = None

    # --- frozen passes (deterministic logits, MC std, gate weights), one per (base, sqi_one)
    frozen: dict = {}

    def get_frozen(base, sqi_one):
        key = (base, sqi_one)
        if key in frozen:
            return frozen[key]
        path = pp(f"frozen_{base}{'_sqi1' if sqi_one else ''}", "pkl")
        obj = _pickle_load(path) if resume else None
        if obj is not None:
            frozen[key] = obj
            return obj
        t1 = time.time()
        out = {"val": frozen_pass(models[base], val_refs, val_idx, dcfg, eval_stride, n_mc, device, sqi_one),
               "test": frozen_pass(models[base], test_refs, te_idx, dcfg, eval_stride, n_mc, device, sqi_one)}
        print(f"[{tag}] frozen pass {base}{' sqi=1' if sqi_one else ''} done in {time.time() - t1:.0f}s", flush=True)
        _pickle_dump(path, out)
        frozen[key] = out
        return out

    tta_params: dict = {}

    def get_tta_params() -> dict:
        """TTA hyper-parameters: config defaults, replaced by the best validation-pass grid point (tuned once)."""
        if tta_params:
            return tta_params
        base_cfg = dict(cfg["tta"])
        if tta_from and os.path.exists(tta_from):
            with open(tta_from, encoding="utf-8") as fh:
                best = json.load(fh)["best"]
            print(f"[{tag}] TTA params taken from {tta_from}: {best}", flush=True)
        elif tune_tta and cfg.get("tta_tuning", {}).get("enabled", False):
            best = tune_tta_params(models["ours"], get_frozen("ours", False), val_refs, val_idx, dcfg, eval_stride,
                                   cfg, device, pp("tta_tuning", "json"), tta_tune_max)
        else:
            best = {}
        tta_params.update({**base_cfg, **best})
        return tta_params

    logit_cache: dict = {}

    def get_logits(name):
        """(val logits list, test logits list, tta stats or None) for a method, memoised and checkpointed."""
        if name in logit_cache:
            return logit_cache[name]
        spec = METHOD_SPECS[name]
        if "derive" in spec:
            logit_cache[name] = get_logits(spec["derive"])
            return logit_cache[name]
        if "tta" in spec:
            path = pp(f"{name}_logits", "pkl")
            obj = _pickle_load(path) if resume else None
            if obj is not None:
                logit_cache[name] = obj
                return obj
            tc = TTAConfig(**{**get_tta_params(), "filter": spec["tta"]})
            t1 = time.time()
            part = {}
            for nm, rr, ii in (("val", val_refs, val_idx), ("test", test_refs, te_idx)):
                ppath = pp(f"{name}_tta{nm}", "pkl")
                part[nm] = _pickle_load(ppath) if resume else None
                if part[nm] is None:
                    part[nm] = tta_pass(models[spec["base"]], rr, ii, dcfg, eval_stride, tc, device)
                    _pickle_dump(ppath, part[nm])
            (lv, sv), (lt, st) = part["val"], part["test"]
            print(f"[{tag}] TTA pass {name} (filter={spec['tta']}) in {time.time() - t1:.0f}s; test stats {st}", flush=True)
            _pickle_dump(path, (lv, lt, {"val": sv, "test": st}))
            logit_cache[name] = (lv, lt, {"val": sv, "test": st})
            return logit_cache[name]
        fz = get_frozen(spec["base"], spec.get("sqi_one", False))
        logit_cache[name] = ([t[0] for t in fz["val"]], [t[0] for t in fz["test"]], None)
        return logit_cache[name]

    results = {}
    for name in methods:
        jpath = pp(name, "json")
        if resume and os.path.exists(jpath):
            with open(jpath, encoding="utf-8") as f:
                results[name] = _restore(json.load(f))
            print(f"[{tag}] {name}: loaded finished partial", flush=True)
            continue
        spec = METHOD_SPECS[name]
        lv, lt, tstats = get_logits(name)
        fz = get_frozen(spec["base"], spec.get("sqi_one", False))      # MC std from the frozen source network
        sv, st_ = [t[1] for t in fz["val"]], [t[1] for t in fz["test"]]
        r = score_method(lv, sv, lt, st_, val_idx, te_idx, cfg, spec.get("lam"), spec.get("ts", True))
        if tstats:
            r["tta"] = tstats
        wm, ops = r["window"], r["ops"]
        print(f"[{tag}] {name}: AUPRC={wm['auprc']:.4f} (prev {wm['prevalence']:.5f}, lift {wm['auprc_lift']:.1f}x) AUROC={wm['auroc']:.3f} lam={wm['lam']:g} ECE={wm['ece']:.3f} " + " ".join(
            f"@{b:g}FA: sens={ops[b]['test']['sensitivity']:.2f} fa={ops[b]['test']['fa_per_24h']:.2f}"
            for b in acfg["budgets_fa_per_24h"]), flush=True)
        _json_dump(jpath, r)
        results[name] = r

    # quality-gate weight summary of the frozen `ours` network on the test set
    gate = {}
    if ("ours", False) in frozen:
        att = np.concatenate([t[2] for t in frozen[("ours", False)]["test"]])
        qe = np.concatenate([ix.qe for ix in te_idx])
        qc = np.concatenate([ix.qc for ix in te_idx])
        h = lambda v: np.histogram(v, bins=20, range=(0, 1))[0].tolist()
        gate = {"w_eeg_hist": h(att[:, 0]), "w_ecg_hist": h(att[:, 1]),
                "mean_w_eeg_low_eeg_sqi": float(att[qe < 0.6, 0].mean()) if (qe < 0.6).any() else None,
                "mean_w_eeg_high_eeg_sqi": float(att[qe >= 0.6, 0].mean()) if (qe >= 0.6).any() else None,
                "mean_w_ecg_low_ecg_sqi": float(att[qc < 0.6, 1].mean()) if (qc < 0.6).any() else None,
                "mean_w_ecg_high_ecg_sqi": float(att[qc >= 0.6, 1].mean()) if (qc >= 0.6).any() else None}

    red = {}
    if "ours" in results:
        for base in ("fixed_late_fusion", "foundation", "ours_no_tta", "tta_confidence_only"):
            if base in results:
                red[base] = {b: fa_reduction_pct(results[base]["ops"][b]["test"]["fa_per_24h"],
                                                 results["ours"]["ops"][b]["test"]["fa_per_24h"])
                             for b in acfg["budgets_fa_per_24h"]}
    results["_fa_reduction_pct_vs"] = red
    vdur = [off - on for ix in val_idx for on, off in ix.seizures]
    results["_aliases"] = {a: t for a, t in ALIASES.items() if t in results}
    results["_info"] = {
        "n_train_records": len(train_refs), "n_val_records": len(val_refs), "n_test_records": len(test_refs),
        "train_patients": sorted({r.patient_id for r in train_refs}),
        "val_patients": sorted({r.patient_id for r in val_refs}),
        "test_patients": sorted({r.patient_id for r in test_refs}),
        "test_seizures": int(sum(len(ix.seizures) for ix in te_idx)),
        "test_nonictal_hours": float(sum(ix.duration_s - sum(b - a for a, b in ix.seizures) for ix in te_idx) / 3600),
        "val_seizures": int(sum(len(ix.seizures) for ix in val_idx)),
        "n_prior_events": n_lag, "prior_mu_s": prior.mu, "prior_sigma_s": prior.sigma,
        "val_seizure_durations_s": {"n": len(vdur), "median": float(np.median(vdur)) if vdur else None,
                                    "frac_le_10s": float(np.mean([d <= 10 for d in vdur])) if vdur else None},
        "val_n_patients": len({ix.pid for ix in val_idx}),
        "prevalence": {"val_stream": float(np.concatenate([ix.y for ix in val_idx]).mean()),
                       "test_stream": float(np.concatenate([ix.y for ix in te_idx]).mean()),
                       "bg_keep_train_cfg": dcfg.get("bg_keep_train"), "bg_keep_test_cfg": dcfg.get("bg_keep_test")},
        "tta_params_used": dict(tta_params) if tta_params else None,
        "validation_note": "validation = held-out patients carved from the official training patients (proxy groups, not centres)",
        "mc_samples": n_mc, "eval_stride_s": eval_stride, "train_info": train_info, "gate": gate,
        "seconds": time.time() - t0, "device": str(device)}
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def load_config(path: str, synthetic: bool) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if synthetic:  # shrink everything for a fast smoke test
        s = cfg["synthetic"]
        cfg["training"].update(epochs=s["epochs"], pretrain_epochs=s["pretrain_epochs"], patience=2)
        cfg["uncertainty"]["mc_samples"] = s["mc_samples"]
        cfg["alarms"]["bootstrap"] = s["bootstrap"]
        cfg["tta"]["chunk"] = s["tta_chunk"]
    return cfg


def split_val(train_recs, frac: float, seed: int):
    """Hold out whole patients for validation (never windows of the same patient)."""
    ids = sorted({r.patient_id for r in train_recs}, key=str)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(frac * len(ids))))
    val_ids = set(ids[:n_val])
    return [r for r in train_recs if r.patient_id not in val_ids], [r for r in train_recs if r.patient_id in val_ids]


def load_real_refs(root: str, dcfg: dict, subjects=None):
    """Lazy records: official-train subjects with bg_keep_train, official-test subjects with bg_keep_test."""
    ids = official_split_ids()
    sel = lambda ss: [s for s in ss if subjects is None or s in subjects]
    tr = iter_cached_refs(root, sel(ids["train"]), dcfg.get("bg_keep_train"))
    te = iter_cached_refs(root, sel(ids["test"]), dcfg.get("bg_keep_test"))
    return tr + te


def write_tables(out_dir: str, all_results: dict, budgets) -> None:
    with open(os.path.join(out_dir, "results_tables.md"), "w", encoding="utf-8") as f:
        for k, res in all_results.items():
            meth = {m: res[m] for m in res if not m.startswith("_")}
            f.write(f"### {k}\n\n{format_table(meth, budgets)}\n\n")
            if res.get("_aliases"):
                f.write("Aliases: " + ", ".join(f"{a} = {t}" for a, t in res["_aliases"].items()) + "\n\n")
    with open(os.path.join(out_dir, "results_tables.md"), "a", encoding="utf-8") as f:
        for k, res in all_results.items():
            f.write(f"### {k}: TTA statistics (TEST pass; validation-pass values are in results.json under tta.val)\n\n"
                    "| Method | chunks | updates | resets | pos pseudo-labels | pos precision | neg precision | max drift |\n"
                    "|---|---|---|---|---|---|---|---|\n")
            for m, r in res.items():
                if m.startswith("_") or not r.get("tta"):
                    continue
                s = r["tta"]["test"]
                fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
                f.write(f"| {m} | {s['n_chunks']} | {s['n_updates']} | {s['n_resets']} | {s['n_pos']} | "
                        f"{fmt(s['pos_pseudo_precision'])} | {fmt(s['neg_pseudo_precision'])} | {s['max_drift']:.3f} |\n")
            f.write("\n")
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["fold", "method", "budget_fa_per_24h", "sensitivity", "sens_ci_lo", "sens_ci_hi", "fa_per_24h",
                     "fa_ci_lo", "fa_ci_hi", "median_latency_s", "n_seizures", "n_detected", "n_false_alarms",
                     "hours", "auprc", "auroc", "ece"])
        for k, res in all_results.items():
            for m, r in res.items():
                if m.startswith("_"):
                    continue
                for b, o in r["ops"].items():
                    t = o["test"]
                    sc, fc = t.get("sensitivity_ci95", [None, None]), t.get("fa_per_24h_ci95", [None, None])
                    wr.writerow([k, m, b, t["sensitivity"], sc[0], sc[1], t["fa_per_24h"], fc[0], fc[1],
                                 t["median_latency_s"], t["n_seizures"], t["n_detected"], t["n_false_alarms"],
                                 t["hours"], r["window"]["auprc"], r["window"]["auroc"], r["window"]["ece"]])
    with open(os.path.join(out_dir, "per_patient.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["fold", "method", "budget_fa_per_24h", "patient", "n_seizures", "n_detected", "n_false_alarms",
                     "nonictal_hours", "auprc"])
        for k, res in all_results.items():
            for m, r in res.items():
                if m.startswith("_"):
                    continue
                for b, o in r["ops"].items():
                    for pid, c in o["test"]["per_patient"].items():
                        wr.writerow([k, m, b, pid, c["n_sz"], c["n_det"], c["n_fa"], c["hours"],
                                     r["window"]["auprc_per_patient"].get(pid)])


def write_status(out_dir: str, status: str, **extra) -> None:
    _json_dump(os.path.join(out_dir, "run_status.json"),
               {"status": status, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(root, "configs", "experiment_config.yaml"))
    ap.add_argument("--processed-root", "--data-root", dest="processed_root", default=None)
    ap.add_argument("--split", choices=["official", "loco"], default=None)
    ap.add_argument("--out", default=None, help="output directory (default: results/ or results/smoke)")
    ap.add_argument("--synthetic", action="store_true", help="use simulated data (smoke test only, never cited)")
    ap.add_argument("--epochs-override", type=int, default=None, help="cap training epochs (smoke runs)")
    ap.add_argument("--mc-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--subjects", default=None, help="comma-separated subject ids to use (smoke runs)")
    ap.add_argument("--bg-keep-train", type=float, default=None)
    ap.add_argument("--bg-keep-test", type=float, default=None)
    ap.add_argument("--methods", default=None, help="comma-separated subset of methods")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--tta-from", default=None, help="json written by a previous run (tta_tuning) whose `best` TTA params are reused")
    ap.add_argument("--no-tta-tune", action="store_true", help="skip the validation grid for TTA lr/steps/p_pos (use config)")
    ap.add_argument("--tta-tune-max", type=int, default=None, help="evaluate only the first N TTA grid points (smoke runs)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None,
                    help="override config device (use cpu to force CPU even if a GPU is visible)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.synthetic)
    if args.device:
        cfg["device"] = args.device
    d = cfg["data"]
    if args.processed_root:
        d["processed_root"] = args.processed_root
    if args.split:
        d["split"] = args.split
    if args.bg_keep_train is not None:
        d["bg_keep_train"] = args.bg_keep_train
    if args.bg_keep_test is not None:
        d["bg_keep_test"] = args.bg_keep_test
    if args.epochs_override is not None:
        cfg["training"]["epochs"] = args.epochs_override
        cfg["training"]["pretrain_epochs"] = min(cfg["training"]["pretrain_epochs"], args.epochs_override)
    if args.mc_samples is not None:
        cfg["uncertainty"]["mc_samples"] = args.mc_samples
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.methods:
        cfg["methods"] = [m.strip() for m in args.methods.split(",")]
    proot = d.get("processed_root") or d.get("root")
    if not os.path.isabs(proot):
        cand = os.path.abspath(os.path.join(root, proot))
        proot = cand if os.path.exists(cand) else os.path.abspath(proot)
    out_dir = args.out or os.path.join(root, "results", "smoke" if args.synthetic else "run")
    os.makedirs(out_dir, exist_ok=True)
    write_status(out_dir, "RUNNING", stage="starting", seed=cfg["seed"], methods=list(cfg["methods"]))
    device = torch.device("cuda" if (cfg["device"] == "auto" and torch.cuda.is_available())
                          else ("cpu" if cfg["device"] == "auto" else cfg["device"]))
    set_seed(cfg["seed"])
    resume = not args.no_resume
    print(f"device={device} synthetic={args.synthetic} split={d['split']} seed={cfg['seed']} out={out_dir}", flush=True)

    cache_dir = None
    if args.synthetic:
        s = cfg["synthetic"]
        records = make_synthetic_cohort(s["n_patients"], s["n_centres"], s["duration_s"], d["fs"], cfg["seed"])
        resume = False
    else:
        subjects = set(args.subjects.split(",")) if args.subjects else None
        records = load_real_refs(proot, d, subjects)
        if d.get("feature_cache", True):
            cache_dir = os.path.join(proot, "_feat")
    print(f"{len(records)} records, {sum(len(r.seizures) for r in records)} seizures, "
          f"{sum(r.duration_s for r in records) / 3600:.1f} h retained", flush=True)

    all_results = {}
    if d["split"] == "official":
        sp = official_split(records, None, seed=cfg["seed"])
        tr, va, te = sp["train"], sp["val"], sp["test"]
        if not va:  # SeizeIT2: the repository "validation" list equals the test list -> carve it from train
            tr, va = split_val(tr, d["val_frac"], d.get("split_seed", cfg["seed"]))
        print(f"official split source: {getattr(official_split, 'source', 'n/a')}", flush=True)
        all_results["official"] = run_fold(tr, va, te, cfg, device, "official", out_dir, cache_dir, resume,
                                         args.tta_from, not args.no_tta_tune, args.tta_tune_max)
    else:
        for centre, tr_all, te in leave_one_centre_out(records):
            tr, va = split_val(tr_all, d["val_frac"], d.get("split_seed", cfg["seed"]))
            all_results[f"loco_{centre}"] = run_fold(tr, va, te, cfg, device, f"loco_{centre}", out_dir,
                                                      cache_dir, resume, args.tta_from, not args.no_tta_tune,
                                                      args.tta_tune_max)

    _json_dump(os.path.join(out_dir, "results.json"), all_results)
    write_tables(out_dir, all_results, cfg["alarms"]["budgets_fa_per_24h"])
    _json_dump(os.path.join(out_dir, "run_config.json"), {"config": cfg, "args": vars(args),
                                                          "processed_root": proot, "synthetic": args.synthetic})
    missing = [f"partial_{k}_{m}.json" for k in all_results for m in cfg["methods"]
               if not os.path.exists(os.path.join(out_dir, f"partial_{k}_{m}.json"))]
    write_status(out_dir, "DONE" if not missing else "RUNNING", seed=cfg["seed"], methods=list(cfg["methods"]),
                 missing=missing)
    print("wrote", os.path.abspath(out_dir), "status", "DONE" if not missing else "RUNNING", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
