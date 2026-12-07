"""
coupling_score.py
=================
Brain-heart coupling: Bayesian estimation of the EEG-to-ECG onset lag and a
coupling-consistency score.

Idea
----
A focal seizure shows an ictal EEG pattern at time t_e, followed after a
patient-specific lag tau by a heart-rate (HR) rise. An EEG artifact has no such
ordered follow-up. For a candidate EEG onset t_e we therefore ask: how well does
the HR trace after t_e agree with "a rise at lag tau", when tau is drawn from the
patient's lag prior N(mu, sigma^2) truncated to [0, max_lag_s]?

    evidence(tau) = sigmoid(k * (z(t_e + tau) - z0))      z = HR rise / noise sd
    first(tau)    = evidence(tau) * prod_{s<tau} (1 - evidence(s))   (rise starts at tau)
    posterior(tau | HR) ∝ prior(tau) * first(tau)                    (lag estimate)
    coupling score = sum_tau [prior(tau) / max prior] * first(tau)   (in [0, 1])

The score is high only when the HR rise starts at a lag the patient's prior finds
plausible (1 if it starts at the prior mode). It is causal: only lags
whose HR sample is already available at decision time ``now_s`` contribute, and
the score is NOT renormalised, so it grows as evidence arrives.

The per-patient prior starts at a population prior and is updated in closed form
(Gaussian-Gaussian conjugacy) from lags of events that were accepted as coupled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# HR trace convention (feature_extraction.hr_trace): sample k is at time (k+1)*step_s
# and is a trailing mean over smooth_s seconds.
HR_STEP_S = 1.0


# ---------------------------------------------------------------------------
# Per-patient lag prior
# ---------------------------------------------------------------------------

@dataclass
class LagPrior:
    """Gaussian prior over the EEG->ECG lag in seconds, with conjugate updates."""
    mu: float = 8.0          # population mean lag (s); replace with cohort estimate
    sigma: float = 8.0       # prior std (s)
    sigma_obs: float = 4.0   # measurement noise std of one observed lag (s)
    n_obs: int = 0

    def pdf(self, grid: np.ndarray) -> np.ndarray:
        """Normalised discrete prior weights on `grid` (sums to 1, truncated to grid)."""
        w = np.exp(-0.5 * ((grid - self.mu) / self.sigma) ** 2)
        return w / w.sum()

    def update(self, lag_s: float) -> "LagPrior":
        """Conjugate posterior update with one observed lag. Returns self."""
        p0, po = 1.0 / self.sigma ** 2, 1.0 / self.sigma_obs ** 2
        p1 = p0 + po
        self.mu = float((p0 * self.mu + po * lag_s) / p1)
        self.sigma = float(np.sqrt(1.0 / p1))
        self.n_obs += 1
        return self

    def copy(self) -> "LagPrior":
        return LagPrior(self.mu, self.sigma, self.sigma_obs, self.n_obs)


def fit_population_prior(lags_s, sigma_floor: float = 3.0, sigma_obs: float = 4.0) -> LagPrior:
    """Population prior from training-set lags (median / robust std, floored)."""
    lags = np.asarray(lags_s, dtype=float)
    lags = lags[np.isfinite(lags)]
    if len(lags) == 0:
        return LagPrior()
    mad = np.median(np.abs(lags - np.median(lags))) * 1.4826
    return LagPrior(float(np.median(lags)), float(max(mad, sigma_floor)), sigma_obs, 0)


# ---------------------------------------------------------------------------
# Coupling result and scorer
# ---------------------------------------------------------------------------

@dataclass
class CouplingResult:
    score: float        # coupling-consistency score in [0, 1]
    lag_mean: float     # posterior mean lag (s); NaN if no evidence
    lag_sd: float       # posterior std (s)
    lag_map: float      # posterior mode (s)
    n_lags_used: int    # number of lag grid points whose HR sample was available


_EMPTY = CouplingResult(0.0, float("nan"), float("nan"), float("nan"), 0)


class CouplingScorer:
    """
    Bayesian lag estimation and coupling-consistency scoring.

    Parameters
    ----------
    prior        : LagPrior (population or patient-specific).
    max_lag_s    : largest lag considered.
    hr_delay_s   : HR samples are trailing means, so the HR response to a rise at
                   lag tau shows up about half the smoothing window later.
    z0, k        : evidence sigmoid centre (in noise-SDs) and slope.
    min_sd_bpm   : floor for the baseline HR noise SD (bpm).
    baseline_s   : length of the pre-onset window used for the HR baseline.
    guard_s      : gap between the baseline window and t_e.
    """

    def __init__(self, prior: LagPrior | None = None, max_lag_s: float = 60.0,
                 hr_delay_s: float = 4.0, z0: float = 3.0, k: float = 1.5,
                 min_sd_bpm: float = 3.0, baseline_s: float = 120.0, guard_s: float = 10.0):
        self.prior = prior or LagPrior()
        self.max_lag_s = max_lag_s
        self.hr_delay_s = hr_delay_s
        self.z0, self.k = z0, k
        self.min_sd_bpm = min_sd_bpm
        self.baseline_s = baseline_s
        self.guard_s = guard_s
        self.grid = np.arange(0.0, max_lag_s + 1e-9, HR_STEP_S)

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _hr_at(hr: np.ndarray, t: float) -> float:
        """HR value at time t (s) on the (k+1)*step grid; NaN if outside the trace."""
        k = int(np.floor(t / HR_STEP_S + 1e-9)) - 1
        return float(hr[k]) if 0 <= k < len(hr) else float("nan")

    def baseline(self, hr: np.ndarray, t_e: float) -> tuple[float, float]:
        """Median and noise SD of HR in [t_e - guard - baseline_s, t_e - guard]; (nan, nan) if too few."""
        a = max(int(np.ceil((t_e - self.guard_s - self.baseline_s) / HR_STEP_S)) - 1, 0)
        b = int(np.floor((t_e - self.guard_s) / HR_STEP_S)) - 1
        seg = np.asarray(hr[a:max(b, a)], dtype=float)
        seg = seg[np.isfinite(seg)]
        if len(seg) < 10:
            return float("nan"), float("nan")
        med = float(np.median(seg))
        sd = float(np.median(np.abs(seg - med)) * 1.4826)
        return med, max(sd, self.min_sd_bpm)

    # -- core -------------------------------------------------------------
    def score_event(self, hr: np.ndarray, t_eeg_onset_s: float, now_s: float | None = None,
                    prior: LagPrior | None = None) -> CouplingResult:
        """
        Coupling result for one candidate EEG onset.

        hr            : 1-Hz HR trace (see feature_extraction.hr_trace).
        t_eeg_onset_s : estimated EEG onset time (s).
        now_s         : decision time; HR samples after it are ignored (causal). Default: use all.
        """
        prior = prior or self.prior
        base, sd = self.baseline(hr, t_eeg_onset_s)
        if not np.isfinite(base):
            return _EMPTY
        now = np.inf if now_s is None else now_s
        w = prior.pdf(self.grid)
        ev = np.full(len(self.grid), np.nan)
        for i, tau in enumerate(self.grid):
            t = t_eeg_onset_s + tau + self.hr_delay_s
            if t > now:
                break
            h = self._hr_at(hr, t)
            if np.isfinite(h):
                z = (h - base) / sd
                ev[i] = 1.0 / (1.0 + np.exp(-self.k * (z - self.z0)))
        ok = np.isfinite(ev)
        if not ok.any():
            return _EMPTY
        # Onset evidence: probability that the rise STARTS at lag tau = evidence(tau) times the
        # probability it had not started earlier. (A sustained high HR must not count at later lags.)
        e = np.nan_to_num(ev)
        first = e * np.concatenate([[1.0], np.cumprod(1.0 - e)[:-1]])
        post = np.where(ok, w * first, 0.0)
        # score = sum_tau [prior(tau)/max prior] * first(tau): 1 when the rise starts at the prior mode
        score = float((first * np.where(ok, w / w.max(), 0.0)).sum())
        if post.sum() <= 1e-12:
            return CouplingResult(score, float("nan"), float("nan"), float("nan"), int(ok.sum()))
        p = post / post.sum()
        mean = float((p * self.grid).sum())
        sdl = float(np.sqrt((p * (self.grid - mean) ** 2).sum()))
        return CouplingResult(float(np.clip(score, 0, 1)), mean, sdl,
                              float(self.grid[int(np.argmax(p))]), int(ok.sum()))

    def update_prior(self, result: CouplingResult, min_score: float = 0.3,
                     prior: LagPrior | None = None) -> bool:
        """Update the prior with a confirmed event's posterior-mean lag. Returns True if used."""
        prior = prior if prior is not None else self.prior
        if np.isfinite(result.lag_mean) and result.score >= min_score:
            prior.update(result.lag_mean)
            return True
        return False

    # -- window-level scores ---------------------------------------------
    def window_scores(self, eeg_score: np.ndarray, starts: np.ndarray, window_s: float,
                      hr: np.ndarray, eeg_thr: float = 1.0, max_gap: int = 1,
                      prior: LagPrior | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Causal coupling score for every window of one recording.

        eeg_score : (N,) label-free EEG ictal-likeness (feature_extraction.ictal_eeg_score).
        starts    : (N,) window start times (s). Decision time of window i is starts[i]+window_s.
        A run of consecutive windows with eeg_score >= eeg_thr (gaps up to `max_gap` allowed)
        defines t_e = start of the first window of the run. Windows outside a run score 0.

        Returns (scores (N,), lags (N,)) where lags is the posterior-mean lag (NaN if none).
        """
        n = len(eeg_score)
        scores = np.zeros(n)
        lags = np.full(n, np.nan)
        t_e, gap = None, 0
        for i in range(n):
            if eeg_score[i] >= eeg_thr:
                if t_e is None:
                    t_e = float(starts[i])
                gap = 0
            elif t_e is not None:
                gap += 1
                if gap > max_gap:
                    t_e = None
            if t_e is None:
                continue
            r = self.score_event(hr, t_e, now_s=float(starts[i]) + window_s, prior=prior)
            scores[i], lags[i] = r.score, r.lag_mean
        return scores, lags


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_loader import generate_synthetic_record, window_record
    from feature_extraction import extract_eeg_features, hr_trace, ictal_eeg_score

    rec = generate_synthetic_record(0, 0, duration_s=900, n_seizures=2, lag_s=8.0, seed=1)
    wr = window_record(rec)
    sc = ictal_eeg_score(extract_eeg_features(wr.eeg, wr.fs))
    hr = hr_trace(rec.ecg, rec.fs)
    cs = CouplingScorer()
    s, lag = cs.window_scores(sc, wr.starts, wr.window_s, hr)
    print("seizures:", rec.seizures, "true lag 8 s")
    print("mean coupling score ictal=%.3f  interictal=%.3f" %
          (s[wr.labels == 1].mean(), s[wr.labels == 0].mean()))
    print("median lag estimate on ictal windows:", np.nanmedian(lag[wr.labels == 1]))
