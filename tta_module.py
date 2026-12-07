"""
tta_module.py
=============
Quality- and coupling-gated test-time adaptation (TTA) of a SeizureClassifier to one
unlabelled patient.

How it works
------------
The patient's recording is processed in time order in chunks of ``chunk`` windows. For each chunk:
  1. PREDICT with the current weights (this is the output used for alarms; causal, because the
     update below only affects later chunks).
  2. SELECT pseudo-labels from that chunk. A window is eligible only if both modalities have
     SQI >= ``sqi_thr``. Then
       positive : coupling score >= ``coupling_thr`` and P(seizure) >= ``p_pos``
       negative : coupling score <  ``coupling_neg`` and P(seizure) <= ``p_neg``
     An EEG pattern with a high model score but no coupled heart-rate response (typical of
     artifacts) is in neither set, so it never drives adaptation.
  3. UPDATE a small parameter subset by minimising class-balanced
        entropy + ce_weight * CE(pseudo-label) + anchor_weight * ||theta - theta_source||^2.
Drift protection: BatchNorm statistics stay frozen (eval mode); only normalisation affine
parameters and the last head layer adapt; per-step update-norm clipping; a hard cap on the total
distance from the source weights (projection); no update when too few pseudo-labels are selected;
and an automatic reset to the source weights if the predicted-positive rate over a recent window
exceeds ``max_pos_rate`` (collapse to "always seizure") or the update is non-finite.
No ground-truth labels are used anywhere in this module.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TTAConfig:
    sqi_thr: float = 0.6          # min SQI of BOTH modalities for a window to be eligible
    coupling_thr: float = 0.5     # coupling score for a positive pseudo-label
    coupling_neg: float = 0.1     # coupling score below which a negative pseudo-label is allowed
    p_pos: float = 0.3            # min model P(seizure) for a positive pseudo-label
    p_neg: float = 0.1            # max model P(seizure) for a negative pseudo-label
    lr: float = 1e-4
    steps_per_chunk: int = 1
    chunk: int = 60               # windows per chunk (60 x 5 s stride = 5 min)
    ce_weight: float = 1.0
    entropy_weight: float = 0.5
    anchor_weight: float = 1.0    # L2 pull toward source weights
    max_step_norm: float = 0.05   # clip on the per-step update (global L2 of parameter delta)
    max_total_drift: float = 1.0  # cap on ||theta - theta_source|| (global L2)
    min_selected: int = 4         # minimum pseudo-labelled windows to update
    min_selected_pos: int = 1     # at least this many positives, else no update
    max_pos_rate: float = 0.25    # reset if predicted-positive rate over recent chunks exceeds this
    rate_chunks: int = 3          # how many recent chunks form the monitor window
    adapt_modules: tuple[str, ...] = ("norm", "head_fc3")  # "norm" = BN/LayerNorm affine params
    # Pseudo-label filter (ablation switch). One of FILTERS. "quality_coupling" is the proposed method.
    filter: str = "quality_coupling"
    conf_pos: float = 0.5         # positive threshold on model P(seizure) for the filters without coupling
    # --- v3 "background_only" filter (negatives only; defaults leave every v2 filter unchanged)
    p_alert: float = 0.3          # windows with P(seizure) >= p_alert are "alert" windows (unlabelled, consistency term)
    w_cons: float = 0.0           # weight of mean squared logit change on alert windows vs the source model
    alert_shift_reset: float = -0.5   # reset if the mean margin shift on alert windows falls below this
    guard_s: float = 60.0         # a negative needs no window with P >= 0.5 within +-guard_s (stream seen so far)


FILTERS = ("quality_coupling", "coupling_only", "quality_only", "confidence_only", "background_only")


@dataclass
class TTAStats:
    n_chunks: int = 0
    n_updates: int = 0
    n_resets: int = 0
    n_pos: int = 0
    n_neg: int = 0
    n_pos_true: int = 0           # diagnostics: positive pseudo-labels that are truly ictal windows
    n_neg_true: int = 0           # diagnostics: negative pseudo-labels that are truly interictal windows
    n_eligible: int = 0
    n_windows: int = 0
    n_alert_resets: int = 0       # v3: resets caused by a negative mean margin shift on alert windows
    n_alert_windows: int = 0      # v3: alert windows seen (consistency term, unlabelled)
    drift: list[float] = field(default_factory=list)  # ||theta - theta_source|| after each chunk


def _select_params(model: nn.Module, modules: tuple[str, ...]) -> list[tuple[str, nn.Parameter]]:
    """Parameters to adapt: affine params of norm layers ("norm") and/or named submodules."""
    chosen: dict[str, nn.Parameter] = {}
    for mname, m in model.named_modules():
        if "norm" in modules and isinstance(m, (nn.BatchNorm1d, nn.LayerNorm, nn.GroupNorm)):
            for pn, p in m.named_parameters(recurse=False):
                chosen[f"{mname}.{pn}"] = p
        for key in modules:
            if key != "norm" and mname == key:
                for pn, p in m.named_parameters(recurse=False):
                    chosen[f"{mname}.{pn}"] = p
    return list(chosen.items())


def select_pseudo_labels(prob: np.ndarray, eeg_sqi: np.ndarray, ecg_sqi: np.ndarray,
                         coupling: np.ndarray, cfg: TTAConfig,
                         near_alert: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (mask (N,) bool, pseudo_label (N,) int). Windows outside the mask have label -1.
    Pure function of model output, quality and coupling (no ground truth).

    `cfg.filter` selects which evidence gates a pseudo-label:
      quality_coupling : SQI of both modalities AND coupling score (proposed; positives also need prob >= p_pos)
      coupling_only    : coupling score only (no SQI requirement)
      quality_only     : SQI only; positives by model confidence (prob >= conf_pos)
      confidence_only  : model confidence only (prob >= conf_pos / prob <= p_neg), no SQI, no coupling
    """
    if cfg.filter not in FILTERS:
        raise ValueError(f"unknown TTA filter {cfg.filter!r}; expected one of {FILTERS}")
    q = (np.nan_to_num(eeg_sqi) >= cfg.sqi_thr) & (np.nan_to_num(ecg_sqi) >= cfg.sqi_thr)
    c = np.nan_to_num(coupling)
    ok = np.ones(len(prob), bool)
    if cfg.filter == "quality_coupling":
        pos = q & (c >= cfg.coupling_thr) & (prob >= cfg.p_pos)
        neg = q & (c < cfg.coupling_neg) & (prob <= cfg.p_neg)
    elif cfg.filter == "coupling_only":
        pos = ok & (c >= cfg.coupling_thr) & (prob >= cfg.p_pos)
        neg = ok & (c < cfg.coupling_neg) & (prob <= cfg.p_neg)
    elif cfg.filter == "background_only":      # v3: reliable negatives only, never a positive pseudo-label
        pos = np.zeros(len(prob), bool)
        neg = q & (prob <= cfg.p_neg)
        if near_alert is not None:
            neg &= ~np.asarray(near_alert, bool)
    elif cfg.filter == "quality_only":
        pos = q & (prob >= cfg.conf_pos)
        neg = q & (prob <= cfg.p_neg)
    else:  # confidence_only
        pos = ok & (prob >= cfg.conf_pos)
        neg = ok & (prob <= cfg.p_neg)
    lab = np.full(len(prob), -1, dtype=np.int64)
    lab[neg] = 0
    lab[pos] = 1
    return lab >= 0, lab


class TestTimeAdapter:
    """Per-patient adapter. Create one per patient from the SAME frozen source model."""

    __test__ = False  # not a pytest class

    def __init__(self, source_model: nn.Module, cfg: TTAConfig | None = None,
                 device: str | torch.device = "cpu"):
        self.cfg = cfg or TTAConfig()
        self.device = torch.device(device)
        self.source = copy.deepcopy(source_model).to(self.device).eval()
        self.model = copy.deepcopy(self.source)
        for p in self.source.parameters():
            p.requires_grad_(False)
        self.stats = TTAStats()
        self._init_adaptation()

    def _init_adaptation(self) -> None:
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.params = _select_params(self.model, self.cfg.adapt_modules)
        if not self.params:
            raise ValueError(f"No parameters matched adapt_modules={self.cfg.adapt_modules}")
        for _, p in self.params:
            p.requires_grad_(True)
        src = dict(self.source.named_parameters())
        self.anchor = {n: src[n].detach().clone() for n, _ in self.params}
        self.opt = torch.optim.Adam([p for _, p in self.params], lr=self.cfg.lr)
        self._recent_pos: list[float] = []

    # -- utilities --------------------------------------------------------
    def reset(self) -> None:
        """Restore source weights and clear the optimiser (drift guard / new patient)."""
        self.model.load_state_dict(self.source.state_dict())
        self.opt = torch.optim.Adam([p for _, p in self.params], lr=self.cfg.lr)
        self._recent_pos = []
        self.stats.n_resets += 1

    def drift(self) -> float:
        """Global L2 distance of adapted parameters from the source weights."""
        with torch.no_grad():
            return float(torch.sqrt(sum(((p - self.anchor[n]) ** 2).sum() for n, p in self.params)))

    def _forward(self, eeg, ecg, qe, qc) -> torch.Tensor:
        if hasattr(self.model, "disable_mc_dropout"):
            self.model.disable_mc_dropout()
        self.model.eval()  # BN running stats frozen, dropout off
        logits, _, _ = self.model(eeg, ecg, qe, qc)
        return logits

    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    # -- one update -------------------------------------------------------
    def _update(self, eeg, ecg, qe, qc, labels: np.ndarray, mask: np.ndarray, alert: np.ndarray | None = None) -> bool:
        cfg = self.cfg
        if cfg.filter == "background_only":
            return self._update_background(eeg, ecg, qe, qc, mask, alert)
        idx = np.flatnonzero(mask)
        n_pos = int((labels[idx] == 1).sum())
        if len(idx) < cfg.min_selected or n_pos < cfg.min_selected_pos:
            return False
        x = [eeg[idx], ecg[idx], qe[idx], qc[idx]]
        y = torch.as_tensor(labels[idx], dtype=torch.long, device=self.device)
        # class-balanced weights so the (rare) positives are not swamped by negatives
        w = torch.zeros(len(idx), device=self.device)
        for c in (0, 1):
            m = y == c
            if m.any():
                w[m] = 0.5 / m.sum()
        for _ in range(cfg.steps_per_chunk):
            before = {n: p.detach().clone() for n, p in self.params}
            # cuDNN RNN backward is not allowed in eval mode (BN statistics must stay frozen): use the native kernel
            with torch.backends.cudnn.flags(enabled=False):
                logits = self._forward(*x)
                logp = F.log_softmax(logits, -1)
                ent = -(logp.exp() * logp).sum(-1)
                ce = F.nll_loss(logp, y, reduction="none")
                anchor = sum(((p - self.anchor[n]) ** 2).sum() for n, p in self.params)
                loss = (w * (cfg.entropy_weight * ent + cfg.ce_weight * ce)).sum() + cfg.anchor_weight * anchor
                self.opt.zero_grad()
                loss.backward()
            self.opt.step()
            with torch.no_grad():
                # (a) clip the size of this step
                step = torch.sqrt(sum(((p - before[n]) ** 2).sum() for n, p in self.params))
                if step > cfg.max_step_norm:
                    s = cfg.max_step_norm / (step + 1e-12)
                    for n, p in self.params:
                        p.copy_(before[n] + (p - before[n]) * s)
                # (b) project back inside the drift ball around the source weights
                d = self.drift()
                if d > cfg.max_total_drift:
                    s = cfg.max_total_drift / d
                    for n, p in self.params:
                        p.copy_(self.anchor[n] + (p - self.anchor[n]) * s)
                if not all(torch.isfinite(p).all() for _, p in self.params):
                    self.reset()
                    return False
        return True

    # -- v3: background-only update (negatives only, consistency on alert windows) ----
    @torch.no_grad()
    def _source_logits(self, eeg, ecg, qe, qc) -> torch.Tensor:
        if hasattr(self.source, "disable_mc_dropout"):
            self.source.disable_mc_dropout()
        self.source.eval()
        return self.source(eeg, ecg, qe, qc)[0]

    def _update_background(self, eeg, ecg, qe, qc, mask: np.ndarray, alert: np.ndarray | None) -> bool:
        """
        Loss = mean CE(label 0) on reliable negatives + w_cons * mean ||logit - logit_source||^2 on alert windows
        (unlabelled; keeps seizure-like scores from being pushed down) + anchor. No entropy term, no positives.
        The same step clip, drift projection and non-finite reset as the v2 update are applied.
        """
        cfg = self.cfg
        idx = np.flatnonzero(mask)
        if len(idx) < cfg.min_selected:
            return False
        aidx = np.flatnonzero(alert) if (alert is not None and cfg.w_cons > 0) else np.zeros(0, dtype=np.int64)
        allidx = np.concatenate([idx, aidx])
        x = [eeg[allidx], ecg[allidx], qe[allidx], qc[allidx]]
        n_neg = len(idx)
        src = self._source_logits(*[v[n_neg:] for v in x]) if len(aidx) else None
        for _ in range(cfg.steps_per_chunk):
            before = {n: p.detach().clone() for n, p in self.params}
            with torch.backends.cudnn.flags(enabled=False):
                logits = self._forward(*x)
                logp = F.log_softmax(logits[:n_neg], -1)
                ce = -logp[:, 0].mean()
                cons = ((logits[n_neg:] - src) ** 2).sum(-1).mean() if src is not None else 0.0
                anchor = sum(((p - self.anchor[n]) ** 2).sum() for n, p in self.params)
                loss = cfg.ce_weight * ce + cfg.w_cons * cons + cfg.anchor_weight * anchor
                self.opt.zero_grad()
                loss.backward()
            self.opt.step()
            with torch.no_grad():
                step = torch.sqrt(sum(((p - before[n]) ** 2).sum() for n, p in self.params))
                if step > cfg.max_step_norm:
                    s = cfg.max_step_norm / (step + 1e-12)
                    for n, p in self.params:
                        p.copy_(before[n] + (p - before[n]) * s)
                d = self.drift()
                if d > cfg.max_total_drift:
                    s = cfg.max_total_drift / d
                    for n, p in self.params:
                        p.copy_(self.anchor[n] + (p - self.anchor[n]) * s)
                if not all(torch.isfinite(p).all() for _, p in self.params):
                    self.reset()
                    return False
        return True

    # -- public API -------------------------------------------------------
    @torch.no_grad()
    def predict(self, eeg, ecg, eeg_sqi, ecg_sqi, batch_size: int = 256) -> np.ndarray:
        """Logits (N,2) from the CURRENT weights, no adaptation."""
        out = []
        for i in range(0, len(eeg), batch_size):
            sl = slice(i, i + batch_size)
            out.append(self._forward(self._t(eeg[sl]), self._t(ecg[sl]),
                                     self._t(eeg_sqi[sl]), self._t(ecg_sqi[sl])).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 2), np.float32)

    def _alert_shift(self, xs, lg: np.ndarray, alert: np.ndarray) -> float:
        """Mean margin (logit1 - logit0) of the adapted model minus the source model on the chunk's alert windows."""
        ai = np.flatnonzero(alert)
        src = self._source_logits(*[v[ai] for v in xs]).cpu().numpy()
        return float(((lg[ai, 1] - lg[ai, 0]) - (src[:, 1] - src[:, 0])).mean())

    def adapt_stream(self, eeg, ecg, eeg_sqi, ecg_sqi, coupling, y_diag=None, step_s: float = 5.0) -> np.ndarray:
        """
        Run TTA over one patient's windows IN TIME ORDER and return the logits (N,2) that were
        produced before each chunk's own update (causal). Arrays: eeg (N,2,L), ecg (N,1,L),
        sqi (N,), coupling (N,) from coupling_score.CouplingScorer.window_scores.
        May be called repeatedly for consecutive recordings of the same patient: the adapted weights
        and the collapse monitor carry over. `y_diag` (window labels) only feeds the pseudo-label
        purity counters in `stats`; it is never used for selection or updates.
        """
        cfg, st = self.cfg, self.stats
        n = len(eeg)
        eeg_sqi, ecg_sqi, coupling = (np.asarray(a, dtype=np.float32) for a in (eeg_sqi, ecg_sqi, coupling))
        logits_out = np.zeros((n, 2), np.float32)
        for a in range(0, n, cfg.chunk):
            sl = slice(a, min(a + cfg.chunk, n))
            xs = [self._t(v[sl]) for v in (eeg, ecg, eeg_sqi, ecg_sqi)]
            with torch.no_grad():
                lg = self._forward(*xs).cpu().numpy()
            logits_out[sl] = lg
            prob = torch.softmax(torch.as_tensor(lg), -1)[:, 1].numpy()
            near = alert = None
            if cfg.filter == "background_only":
                gw = int(np.ceil(cfg.guard_s / step_s))
                tail = getattr(self, "_tail_prob", np.zeros(0))
                hot = np.concatenate([tail, prob]) >= 0.5
                cs = np.concatenate([[0], np.cumsum(hot.astype(np.int64))])
                ii = np.arange(len(hot))
                near = ((cs[np.minimum(ii + gw + 1, len(hot))] - cs[np.maximum(ii - gw, 0)]) > 0)[len(tail):]
                self._tail_prob = np.concatenate([tail, prob])[-gw:] if gw > 0 else np.zeros(0)
                alert = prob >= cfg.p_alert
                st.n_alert_windows += int(alert.sum())
            mask, lab = select_pseudo_labels(prob, eeg_sqi[sl], ecg_sqi[sl], coupling[sl], cfg, near)
            st.n_chunks += 1
            st.n_windows += len(prob)
            st.n_eligible += int(((eeg_sqi[sl] >= cfg.sqi_thr) & (ecg_sqi[sl] >= cfg.sqi_thr)).sum())
            st.n_pos += int((lab == 1).sum())
            st.n_neg += int((lab == 0).sum())
            if y_diag is not None:   # diagnostics only: ground truth is never used to select or update
                yd = np.asarray(y_diag[sl])
                st.n_pos_true += int(((lab == 1) & (yd == 1)).sum())
                st.n_neg_true += int(((lab == 0) & (yd == 0)).sum())
            # collapse monitor: predicted-positive rate over recent chunks
            self._recent_pos.append(float((prob >= 0.5).mean()))
            self._recent_pos = self._recent_pos[-cfg.rate_chunks:]
            if (len(self._recent_pos) == cfg.rate_chunks
                    and float(np.mean(self._recent_pos)) > cfg.max_pos_rate):
                self.reset()
            elif (cfg.filter == "background_only" and alert.any()
                  and self._alert_shift(xs, lg, alert) < cfg.alert_shift_reset):
                self.reset()
                st.n_alert_resets += 1
            elif self._update(*xs, lab, mask, alert):
                st.n_updates += 1
            st.drift.append(self.drift())
        return logits_out


def adapt_patient(source_model: nn.Module, eeg, ecg, eeg_sqi, ecg_sqi, coupling,
                  cfg: TTAConfig | None = None, device: str | torch.device = "cpu", y_diag=None):
    """Convenience: fresh adapter from the source model for one patient. Returns (logits, adapter)."""
    ad = TestTimeAdapter(source_model, cfg, device)
    return ad.adapt_stream(eeg, ecg, eeg_sqi, ecg_sqi, coupling, y_diag), ad


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_loader import generate_synthetic_record, window_record
    from feature_extraction import extract_eeg_features, hr_trace, ictal_eeg_score
    from coupling_score import CouplingScorer
    from quality_gated_fusion import SeizureClassifier
    from signal_quality import compute_window_sqi

    torch.manual_seed(0)
    rec = generate_synthetic_record(0, 0, duration_s=900, n_seizures=2, lag_s=8.0, seed=1)
    w = window_record(rec)
    qe, qc = compute_window_sqi(w.eeg, w.ecg, w.fs)
    sc = ictal_eeg_score(extract_eeg_features(w.eeg, w.fs))
    cpl, _ = CouplingScorer().window_scores(sc, w.starts, w.window_s, hr_trace(rec.ecg, rec.fs))
    model = SeizureClassifier()
    cfg = TTAConfig(p_pos=0.0, p_neg=1.0, chunk=30)  # untrained model: let coupling decide
    logits, ad = adapt_patient(model, w.eeg, w.ecg, qe, qc, cpl, cfg)
    print(ad.stats.n_chunks, "chunks;", ad.stats.n_updates, "updates;", ad.stats.n_resets, "resets;",
          "pos/neg pseudo-labels", ad.stats.n_pos, ad.stats.n_neg, "; final drift %.4f" % ad.drift())
