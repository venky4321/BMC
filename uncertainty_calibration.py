"""
uncertainty_calibration.py
==========================
MC-dropout uncertainty, temperature scaling, and alarm thresholds fixed to
false-alarm budgets (1, 2, 3 FA/24 h) for the SeizureClassifier.

Review note: the earlier version of this file crashed in its own demo (MC-dropout
tiling assumed a single-tensor model), used an online threshold that drifts to
hit a target FA rate (so the budget was not actually fixed and could use test
data), and did not match the 4-input SeizureClassifier API. It is rewritten here.

Pipeline
--------
1. ``predict_logits`` / ``MCDropoutUncertainty.predict``: deterministic logits, or T stochastic
   passes through the dropout head (``model.enable_mc_dropout()``).
2. ``TemperatureScaling.fit`` on validation logits (NLL), then calibrated probabilities.
3. ``alarm_score``: calibrated probability minus ``lam`` times the MC std, so that
   uncertain windows rank lower.
4. ``threshold_for_budget`` picks, on VALIDATION streams only, the lowest threshold whose
   false-alarm rate is <= budget. The threshold is then frozen and applied to test streams;
   ``evaluate_streams`` reports the realised FA/24h, sensitivity and latency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FA_BUDGETS = (1.0, 2.0, 3.0)  # false alarms per 24 h


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _to_t(x, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


@torch.no_grad()
def predict_logits(model: nn.Module, eeg, ecg, eeg_sqi, ecg_sqi,
                   batch_size: int = 256, device: str | torch.device = "cpu") -> np.ndarray:
    """Deterministic logits (N, 2). eeg (N,2,L), ecg (N,1,L), sqi (N,)."""
    model.eval()
    if hasattr(model, "disable_mc_dropout"):
        model.disable_mc_dropout()
    out = []
    for i in range(0, len(eeg), batch_size):
        sl = slice(i, i + batch_size)
        logits, _, _ = model(_to_t(eeg[sl], device), _to_t(ecg[sl], device),
                             _to_t(eeg_sqi[sl], device), _to_t(ecg_sqi[sl], device))
        out.append(logits.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


# ---------------------------------------------------------------------------
# MC dropout
# ---------------------------------------------------------------------------

@dataclass
class MCOutput:
    logits_mean: np.ndarray   # (N, 2) mean logits over T passes
    prob_mean: np.ndarray     # (N,) mean P(seizure) (uncalibrated unless temperature given)
    prob_std: np.ndarray      # (N,) std of P(seizure) over passes (epistemic proxy)
    entropy: np.ndarray       # (N,) predictive entropy of the mean (nats)
    mutual_info: np.ndarray   # (N,) BALD: entropy of mean - mean entropy
    samples: np.ndarray       # (T, N) per-pass P(seizure)


class MCDropoutUncertainty:
    """T stochastic forward passes with only the head dropout active (BatchNorm stays in eval)."""

    def __init__(self, n_samples: int = 20):
        if n_samples < 2:
            raise ValueError("n_samples must be >= 2")
        self.n_samples = n_samples

    @torch.no_grad()
    def predict(self, model: nn.Module, eeg, ecg, eeg_sqi, ecg_sqi, batch_size: int = 256,
                device: str | torch.device = "cpu", temperature: float = 1.0) -> MCOutput:
        model.eval()
        model.enable_mc_dropout()
        try:
            samples, lmeans = [], []
            for i in range(0, len(eeg), batch_size):
                sl = slice(i, i + batch_size)
                args = [_to_t(a[sl], device) for a in (eeg, ecg, eeg_sqi, ecg_sqi)]
                lg = torch.stack([model(*args)[0] for _ in range(self.n_samples)])  # (T,B,2)
                samples.append(F.softmax(lg / temperature, -1).cpu().numpy())
                lmeans.append(lg.mean(0).cpu().numpy())
        finally:
            model.disable_mc_dropout()
        if not samples:
            z = np.zeros(0)
            return MCOutput(np.zeros((0, 2)), z, z, z, z, np.zeros((self.n_samples, 0)))
        P = np.concatenate(samples, axis=1)                  # (T, N, 2)
        pm = P.mean(0)                                       # (N, 2)
        eps = 1e-12
        ent = -(pm * np.log(pm + eps)).sum(-1)
        mi = ent + (P * np.log(P + eps)).sum(-1).mean(0)
        return MCOutput(np.concatenate(lmeans), pm[:, 1], P[..., 1].std(0), ent, mi, P[..., 1])


def _head_from_feats(model: nn.Module, feats: torch.Tensor, stochastic: bool) -> torch.Tensor:
    """
    Apply a model's classifier head to the backbone features returned by `model(...)[1]`, with
    optional MC dropout (same dropout probabilities as the modules in the head).  Supports
    SeizureClassifier, FoundationStyleModel and FixedLateFusion; raises for other models.
    """
    if hasattr(model, "mc_drop1"):                                    # SeizureClassifier
        x = F.relu(F.dropout(model.head_fc1(feats), model.mc_drop1.p, stochastic))
        x = F.relu(F.dropout(model.head_fc2(x), model.mc_drop2.p, stochastic))
        return model.head_fc3(x)
    if hasattr(model, "head_drop"):                                   # FoundationStyleModel
        h = F.dropout(F.relu(model.head_fc1(feats)), model.head_drop.p, stochastic)
        return model.head_fc2(h)
    if hasattr(model, "head_eeg"):                                    # FixedLateFusion
        d = model.head_eeg[0].in_features

        def sub(seq, z):
            h = F.dropout(F.relu(seq[0](z)), seq[2].p, stochastic)
            return seq[3](h)
        return model.w[0] * sub(model.head_eeg, feats[:, :d]) + model.w[1] * sub(model.head_ecg, feats[:, d:])
    raise TypeError(type(model))


@torch.no_grad()
def forward_with_mc(model: nn.Module, eeg, ecg, eeg_sqi, ecg_sqi, n_samples: int = 5,
                    batch_size: int = 256, device: str | torch.device = "cpu"):
    """
    One deterministic backbone pass per batch, then `n_samples` stochastic passes through the
    dropout head only (the encoders contain no active MC dropout, so this equals
    `MCDropoutUncertainty.predict` at a fraction of the cost).
    Returns (det_logits (N,2), prob_std (N,), attention weights (N,2)).
    """
    model.eval()
    if hasattr(model, "disable_mc_dropout"):
        model.disable_mc_dropout()
    det, std, att = [], [], []
    for i in range(0, len(eeg), batch_size):
        sl = slice(i, i + batch_size)
        lg, feats, w = model(_to_t(eeg[sl], device), _to_t(ecg[sl], device),
                             _to_t(eeg_sqi[sl], device), _to_t(ecg_sqi[sl], device))
        det.append(lg.cpu().numpy())
        att.append(w.cpu().numpy())
        if n_samples >= 2:
            ps = torch.stack([F.softmax(_head_from_feats(model, feats, True), -1)[:, 1]
                              for _ in range(n_samples)])
            std.append(ps.std(0).cpu().numpy())
        else:
            std.append(np.zeros(len(lg), np.float32))
    if not det:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros((0, 2), np.float32)
    return np.concatenate(det), np.concatenate(std), np.concatenate(att)


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------

class TemperatureScaling(nn.Module):
    """Single global temperature T > 0, fit by minimising NLL on held-out logits."""

    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(self.log_t.exp().item())

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 100) -> float:
        """Fit on validation data (never on test). Returns the fitted T."""
        lg = torch.as_tensor(logits, dtype=torch.float32)
        y = torch.as_tensor(labels, dtype=torch.long)
        if len(y) == 0 or len(torch.unique(y)) < 2:
            return self.temperature  # cannot fit; keep T
        with torch.no_grad():
            self.log_t.zero_()
        opt = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=max_iter)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(lg / self.log_t.exp(), y)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            self.log_t.clamp_(-3.0, 3.0)  # T in [0.05, 20]
        return self.temperature

    @torch.no_grad()
    def prob(self, logits: np.ndarray) -> np.ndarray:
        """Calibrated P(seizure), (N,)."""
        lg = torch.as_tensor(np.asarray(logits), dtype=torch.float64)   # float64: no saturation to 1.0 in the tail
        return F.softmax(lg / self.log_t.double().exp(), -1)[:, 1].numpy()


def expected_calibration_error(prob: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """ECE of P(seizure) with equal-width bins."""
    prob, labels = np.asarray(prob), np.asarray(labels)
    if len(prob) == 0:
        return float("nan")
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(prob[m].mean() - labels[m].mean())
    return float(ece)


def brier_score(prob: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((np.asarray(prob) - np.asarray(labels)) ** 2)) if len(prob) else float("nan")


def alarm_score(prob: np.ndarray, prob_std: np.ndarray | None = None, lam: float = 1.0) -> np.ndarray:
    """Ranking score for alarms: calibrated probability minus lam * MC std (lam=0 disables)."""
    p = np.asarray(prob, dtype=float)
    return p if prob_std is None else p - lam * np.asarray(prob_std, dtype=float)


# ---------------------------------------------------------------------------
# Alarm generation and event-level evaluation
# ---------------------------------------------------------------------------

@dataclass
class Stream:
    """Scores for one continuous recording."""
    scores: np.ndarray                 # (N,) alarm score per window
    starts: np.ndarray                 # (N,) window start (s)
    window_s: float
    seizures: Sequence[tuple[float, float]]
    duration_s: float                  # total recording length (s)


def make_stream(scores, windowed, duration_s: float | None = None) -> Stream:
    """Build a Stream from a data_loader.WindowedRecord and per-window scores."""
    dur = duration_s if duration_s is not None else float(windowed.starts[-1] + windowed.window_s)
    return Stream(np.asarray(scores, float), np.asarray(windowed.starts, float),
                  float(windowed.window_s), list(windowed.seizures), dur)


def generate_alarms(stream: Stream, threshold: float, min_consecutive: int = 1,
                    refractory_s: float = 300.0) -> np.ndarray:
    """
    Alarm times (s): the end of the window that completes `min_consecutive` consecutive windows
    with score >= threshold. After an alarm, further alarms are suppressed for `refractory_s`.
    """
    above = stream.scores >= threshold
    n = len(above)
    # run length of consecutive above-threshold windows ending at i (vectorised)
    idx = np.arange(n)
    last_false = np.maximum.accumulate(np.where(above, -1, idx)) if n else idx
    run = np.where(above, idx - last_false, 0)
    cand = np.flatnonzero(run >= min_consecutive)
    alarms, last = [], -np.inf
    for i in cand:               # only candidate windows are visited
        t = stream.starts[i] + stream.window_s
        if t - last >= refractory_s:
            alarms.append(t)
            last = t
    return np.asarray(alarms, float)


def _classify_alarms(alarms: np.ndarray, seizures, pre_s: float, post_s: float):
    """Return (n_false, detected flags per seizure, first alarm time per seizure or NaN)."""
    false = 0
    first = np.full(len(seizures), np.nan)
    for t in alarms:
        hit = False
        for k, (on, off) in enumerate(seizures):
            if on - pre_s <= t <= off + post_s:
                hit = True
                if np.isnan(first[k]):
                    first[k] = t
        false += (not hit)
    return false, ~np.isnan(first), first


def evaluate_streams(streams: Sequence[Stream], threshold: float, min_consecutive: int = 1,
                     refractory_s: float = 300.0, pre_s: float = 30.0, post_s: float = 60.0) -> dict:
    """
    Event-level metrics at a fixed threshold. An alarm within [onset - pre_s, offset + post_s] of a
    seizure counts as a detection of it; other alarms are false. Latency = first alarm - onset (s,
    negative if early). Returns sensitivity, fa_per_24h, median_latency_s, counts.
    """
    n_sz = n_det = n_fa = 0
    hours = 0.0
    lats = []
    for s in streams:
        al = generate_alarms(s, threshold, min_consecutive, refractory_s)
        f, det, first = _classify_alarms(al, s.seizures, pre_s, post_s)
        n_fa += f
        n_sz += len(s.seizures)
        n_det += int(det.sum())
        hours += stream_nonictal_hours(s)
        lats += [first[k] - s.seizures[k][0] for k in range(len(first)) if det[k]]
    return {
        "threshold": float(threshold),
        "sensitivity": n_det / n_sz if n_sz else float("nan"),
        "fa_per_24h": n_fa / hours * 24.0 if hours > 0 else float("nan"),
        "median_latency_s": float(np.median(lats)) if lats else float("nan"),
        "n_seizures": n_sz, "n_detected": n_det, "n_false_alarms": n_fa, "hours": hours,
        "latencies_s": [float(x) for x in lats],
    }


def stream_nonictal_hours(s: Stream) -> float:
    """Retained non-ictal hours of a stream (duration minus annotated seizure time): the FA/24h denominator."""
    ictal = 0.0
    for on, off in sorted(s.seizures):
        a, b = max(on, 0.0), min(off, s.duration_s)
        if b > a:
            ictal += b - a
    return max(s.duration_s - ictal, 0.0) / 3600.0


def tail_candidates(scores: np.ndarray, n_tail: int = 600, min_frac: float = 1e-6) -> np.ndarray:
    """
    Threshold candidates that resolve the upper tail. The rank-spaced grid used before left a gap
    holding hundreds of windows between the top candidates, so every budget picked the same
    threshold. Here: quantiles at 1 - 10^u with u log-spaced from 0 to log10(min_frac), plus the
    exact top 200 scores.
    """
    s = np.asarray(scores, float)
    q = 1.0 - np.logspace(0.0, np.log10(min_frac), n_tail)
    top = np.sort(s)[-200:]
    return np.unique(np.concatenate([np.quantile(s, np.clip(q, 0.0, 1.0)), top]))


def threshold_for_budget(streams: Sequence[Stream], budget_fa_per_24h: float, min_consecutive: int = 1,
                         refractory_s: float = 300.0, pre_s: float = 30.0, post_s: float = 60.0,
                         max_candidates: int = 300) -> float:
    """
    Lowest threshold whose FA rate on `streams` is <= budget (so sensitivity is as high as the
    budget allows). Use VALIDATION streams only; freeze the result for test. If no threshold
    meets the budget, returns a value above every score (no alarms).
    """
    all_scores = np.concatenate([s.scores for s in streams]) if streams else np.zeros(0)
    if len(all_scores) == 0:
        return float("inf")
    cand = np.unique(np.concatenate([np.quantile(all_scores, np.linspace(0, 1, max_candidates)),
                                     tail_candidates(all_scores)]))
    cand = np.append(cand, np.nextafter(all_scores.max(), np.inf))
    best = cand[-1]
    # FA rate is non-increasing in threshold, so binary-search the smallest feasible one.
    lo, hi = 0, len(cand) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        fa = evaluate_streams(streams, cand[mid], min_consecutive, refractory_s, pre_s, post_s)["fa_per_24h"]
        if fa <= budget_fa_per_24h:
            hi = mid
        else:
            lo = mid + 1
    best = cand[lo]
    return float(best)


def fixed_budget_operating_points(val_streams: Sequence[Stream], test_streams: Sequence[Stream],
                                  budgets: Sequence[float] = FA_BUDGETS, **kw) -> dict[float, dict]:
    """For each budget: threshold from validation, metrics on test (and on validation)."""
    out = {}
    for b in budgets:
        thr = threshold_for_budget(val_streams, b, **kw)
        out[b] = {"val": evaluate_streams(val_streams, thr, **kw),
                  "test": evaluate_streams(test_streams, thr, **kw)}
    thr_all = [out[b]["val"]["threshold"] for b in budgets]
    distinct = len(set(thr_all)) == len(thr_all)
    print("  budget thresholds:", {b: (round(out[b]["val"]["threshold"], 8), round(out[b]["val"]["fa_per_24h"], 3),
                                      out[b]["val"]["sensitivity"]) for b in budgets},
          "(threshold, val FA/24h, val sens)", flush=True)
    if not distinct:
        print("  WARNING: thresholds for different FA budgets are identical (grid still saturated or tied scores)", flush=True)
    for b in budgets:
        out[b]["thresholds_distinct"] = distinct
    return out


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_loader import make_synthetic_cohort, window_record
    from quality_gated_fusion import SeizureClassifier
    from signal_quality import compute_window_sqi

    torch.manual_seed(0)
    recs = make_synthetic_cohort(n_patients=2, n_centres=2, duration_s=600, seed=3)
    wrs = [window_record(r) for r in recs]
    model = SeizureClassifier()
    mc = MCDropoutUncertainty(n_samples=5)
    ts = TemperatureScaling()
    streams, lg_all, y_all = [], [], []
    for r, w in zip(recs, wrs):
        qe, qc = compute_window_sqi(w.eeg, w.ecg, w.fs)
        out = mc.predict(model, w.eeg, w.ecg, qe, qc)
        streams.append(make_stream(alarm_score(out.prob_mean, out.prob_std), w, r.duration_s))
        lg_all.append(out.logits_mean)
        y_all.append(w.labels)
    T = ts.fit(np.concatenate(lg_all), np.concatenate(y_all))
    p = ts.prob(np.concatenate(lg_all))
    print("T=%.3f ECE=%.3f Brier=%.3f" % (T, expected_calibration_error(p, np.concatenate(y_all)),
                                          brier_score(p, np.concatenate(y_all))))
    for b, v in fixed_budget_operating_points(streams, streams).items():
        print(b, {k: round(x, 3) for k, x in v["test"].items() if k in ("sensitivity", "fa_per_24h")})
