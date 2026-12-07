"""
run_v5b.py - v5 part 2 analyses (resumable; each unit writes its own files and units/<unit>.done.json).
Everything is computed from existing result files (no retraining, nothing re-selected on test).
Units
  POWER  power analysis for the 28 test patients from the measured per-patient paired differences (power/)
  PLOT   per-patient change in false alarms, one dot per patient -> paper/figures/fig_per_patient_fa.{png,svg} (plots/)
  WHY    does the heart-rate rise track the detector score on false alarms? (why/)
  SQI    sensitivity of the fixed veto SQI cut-off (0.6) and good-ECG-window share (0.8) (sens_sqi/)
  COST   parameter counts, inference time per window, cost of each TTA step, veto cost (cost/)
Selection rule: design choices stay validation-only. SQI/H sensitivity grids are reported, never used to choose settings.
Usage: python code/run_v5b.py --status | [--units POWER,PLOT,WHY,SQI,COST]
"""
from __future__ import annotations
import argparse
import copy
import json
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import run_v5 as r5
import analyses_v5 as an
r4 = r5.r4
P, jd, jl, note, log = r5.P, r5.jd, r5.jl, r5.note, r5.log
ROOT = r5.ROOT
SEEDS = r5.ALL_SEEDS
BUD = ("1.0", "2.0", "3.0")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
ORDER = ["POWER", "PLOT", "WHY", "SQI", "COST"]
SQI_THR_GRID = [0.4, 0.5, 0.6, 0.7, 0.8]
SQI_FRAC_GRID = [0.6, 0.7, 0.8, 0.9]
RNG_SEED = 0
# ---------------------------------------------------------------------------
# per-patient paired differences (same construction as significance_v4: counts averaged over seeds per patient)
# ---------------------------------------------------------------------------
def per_patient_fa(method: str, seeds=SEEDS, b: str = "1.0"):
    """{pid: [fa_per_24h per seed]}, {pid: [n_fa per seed]} at the method's own validation-chosen threshold."""
    fa24, nfa = {}, {}
    for s in seeds:
        pp = jl(P(f"seed{s}", f"method_{method}.json"))["ops"][b]["test"]["per_patient"]
        for pid, d in pp.items():
            fa24.setdefault(pid, []).append(d["n_fa"] / d["hours"] * 24.0 if d["hours"] else float("nan"))
            nfa.setdefault(pid, []).append(float(d["n_fa"]))
    return fa24, nfa
def per_patient_auprc(method: str, seeds=SEEDS):
    out = {}
    for s in seeds:
        for pid, v in jl(P(f"seed{s}", f"method_{method}.json"))["window"]["auprc_per_patient"].items():
            if v is not None and np.isfinite(v):
                out.setdefault(pid, []).append(v)
    return out
def paired(a: dict, b: dict):
    """Seed-mean per patient, difference a - b, and seed-level differences (n_patients x n_seeds)."""
    pids = sorted(set(a) & set(b))
    ma = np.array([np.mean(a[p]) for p in pids])
    mb = np.array([np.mean(b[p]) for p in pids])
    k = min(min(len(a[p]), len(b[p])) for p in pids)
    seed_d = np.array([[a[p][i] - b[p][i] for i in range(k)] for p in pids])
    return pids, ma, mb, ma - mb, seed_d
# ---------------------------------------------------------------------------
def unit_POWER(args):
    from scipy import stats
    from scipy.optimize import brentq
    n_sim = 4000
    rng = np.random.default_rng(RNG_SEED)
    def mde_dz(n, alpha, power):
        """Smallest standardized paired effect dz with a two-sided paired t-test power >= power (exact noncentral t)."""
        df = n - 1
        tc = stats.t.ppf(1 - alpha / 2, df)
        pw = lambda dz: 1 - stats.nct.cdf(tc, df, dz * np.sqrt(n)) + np.nan_to_num(stats.nct.cdf(-tc, df, dz * np.sqrt(n)))
        return float(brentq(lambda z: pw(z) - power, 1e-6, 2.0))
    def sim_power(d_centered, delta, alpha):
        """Wilcoxon signed-rank power: resample the measured (centered) differences with replacement, add delta."""
        n, hit = len(d_centered), 0
        for _ in range(n_sim):
            x = rng.choice(d_centered, n, replace=True) + delta
            if np.all(x == 0):
                continue
            try:
                hit += stats.wilcoxon(x).pvalue < alpha
            except ValueError:
                pass
        return hit / n_sim
    out = {"unit": "28 test patients; per-patient FA/24h and AUPRC averaged over 5 seeds (as in significance_v5), "
                   "difference = veto_only - base at each method's own validation-chosen threshold",
           "alphas": {"nominal": 0.05, "holm_worst_case_7_tests": 0.05 / 7}, "powers": [0.8, 0.9], "n_sim": n_sim,
           "comparison": "veto_only_vs_base", "metrics": {}}
    sets = {}
    for b in BUD:
        va, _ = per_patient_fa("veto_only", b=b)
        ba, _ = per_patient_fa("base", b=b)
        sets[f"fa_per_24h@{b[0]}"] = (va, ba)
    sets["auprc"] = (per_patient_auprc("veto_only"), per_patient_auprc("base"))
    for name, (a, b_) in sets.items():
        pids, ma, mb, d, seed_d = paired(a, b_)
        n = len(d)
        sd = float(np.std(d, ddof=1))
        sd_seed = float(np.mean(np.std(seed_d, axis=0, ddof=1)))     # SD of paired diffs when one seed is used
        t = stats.t.ppf(0.975, n - 1)
        m = {"n_patients": n, "mean_base": float(mb.mean()), "mean_veto": float(ma.mean()),
             "mean_diff": float(d.mean()), "sd_diff_seed_averaged": sd, "sd_diff_single_seed_mean": sd_seed,
             "se_diff": sd / np.sqrt(n), "ci95_t": [float(d.mean() - t * sd / np.sqrt(n)), float(d.mean() + t * sd / np.sqrt(n))],
             "observed_dz": float(d.mean() / sd) if sd > 0 else None, "mde": {}}
        for an_name, alpha in out["alphas"].items():
            for pw in out["powers"]:
                dz = mde_dz(n, alpha, pw)
                e = {"dz": dz, "delta_abs_seed_averaged": dz * sd, "delta_abs_single_seed": dz * sd_seed}
                if mb.mean() > 0:
                    e["delta_pct_of_base_mean"] = 100 * dz * sd / float(mb.mean())
                m["mde"][f"alpha_{an_name}_power_{pw}"] = e
        # simulation-based check (Wilcoxon) on the measured differences, power curve on a delta grid
        dc = d - d.mean()
        grid = np.linspace(0, 1.6 * m["mde"]["alpha_nominal_power_0.9"]["delta_abs_seed_averaged"], 9)
        m["wilcoxon_sim"] = {"delta_grid": [float(x) for x in grid],
                             "power_alpha_0.05": [sim_power(dc, -float(x), 0.05) for x in grid]}
        pg = m["wilcoxon_sim"]["power_alpha_0.05"]
        ok = [g for g, p in zip(grid, pg) if p >= 0.8]
        m["wilcoxon_sim"]["smallest_grid_delta_with_power_0.8"] = float(ok[0]) if ok else None
        out["metrics"][name] = m
        note(f"POWER {name}: n={n}, mean diff {d.mean():+.4f} (SD of paired diffs {sd:.4f}); MDE at 80% power, alpha 0.05 = "
             f"{m['mde']['alpha_nominal_power_0.8']['delta_abs_seed_averaged']:.4f} (dz {m['mde']['alpha_nominal_power_0.8']['dz']:.3f})")
    jd(P("power", "power_analysis.json"), out)
    r4.mark_done("POWER")
def unit_PLOT(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=False)
    res = {"definition": "change in test false alarms per patient = veto_only - base at each method's own validation-chosen "
           "threshold, mean over 5 seeds; one dot per patient", "budgets": {}}
    for ax, b in zip(axes, BUD):
        va, vn = per_patient_fa("veto_only", b=b)
        ba, bn = per_patient_fa("base", b=b)
        pids = sorted(set(va) & set(ba))
        d = np.array([np.mean(vn[p]) - np.mean(bn[p]) for p in pids])
        d24 = np.array([np.mean(va[p]) - np.mean(ba[p]) for p in pids])
        order = np.argsort(d, kind="stable")
        x = np.arange(len(pids))
        col = np.where(d[order] < 0, "#2a7ab0", np.where(d[order] > 0, "#c0392b", "#7f7f7f"))
        ax.axhline(0, color="k", lw=0.8)
        ax.scatter(x, d[order], c=col, s=26, zorder=3)
        ax.set_title(f"Budget {b[0]} FA/24 h", fontsize=10)
        ax.set_xlabel("Test patients (sorted by change)", fontsize=9)
        ax.set_xticks([])
        ax.text(0.02, 0.97, f"mean {d.mean():+.2f}\nless {int((d < 0).sum())} / same {int((d == 0).sum())} / more {int((d > 0).sum())}",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.grid(alpha=0.25)
        res["budgets"][b] = {"n_patients": len(pids), "mean_change_fa_count": float(d.mean()), "median_change_fa_count": float(np.median(d)),
                             "n_fewer": int((d < 0).sum()), "n_same": int((d == 0).sum()), "n_more": int((d > 0).sum()),
                             "mean_change_fa_per_24h": float(d24.mean()),
                             "per_patient": {p: {"change_fa_count": float(v), "change_fa_per_24h": float(w)} for p, v, w in zip(pids, d, d24)}}
    axes[0].set_ylabel("Change in false alarms\n(veto - base, per patient)", fontsize=9)
    fig.tight_layout()
    png, svg = os.path.join(FIG_DIR, "fig_per_patient_fa.png"), os.path.join(FIG_DIR, "fig_per_patient_fa.svg")
    fig.savefig(png, dpi=300)
    fig.savefig(svg)
    plt.close(fig)
    os.makedirs(P("plots"), exist_ok=True)
    res["figure_files"] = [os.path.relpath(png, ROOT), os.path.relpath(svg, ROOT)]
    jd(P("plots", "per_patient_fa_change.json"), res)
    r4.mark_done("PLOT")
    b = res["budgets"]["1.0"]
    note(f"PLOT done: paper/figures/fig_per_patient_fa.png/.svg; budget 1 FA/24h: mean change {b['mean_change_fa_count']:+.2f} FA per patient, "
         f"fewer/same/more = {b['n_fewer']}/{b['n_same']}/{b['n_more']}; data plots/per_patient_fa_change.json")
# ---------------------------------------------------------------------------
# WHY: does the HR rise track the detector score on false alarms?
# ---------------------------------------------------------------------------
def _ranks(x):
    from scipy.stats import rankdata
    return rankdata(x, method="average")
def _suff(x, y, pid_codes, n_p):
    """Per patient sufficient statistics of (x, y): n, sx, sy, sxy, sxx, syy -> exact cluster bootstrap of a Pearson r."""
    S = np.zeros((n_p, 6))
    np.add.at(S[:, 0], pid_codes, 1.0)
    np.add.at(S[:, 1], pid_codes, x)
    np.add.at(S[:, 2], pid_codes, y)
    np.add.at(S[:, 3], pid_codes, x * y)
    np.add.at(S[:, 4], pid_codes, x * x)
    np.add.at(S[:, 5], pid_codes, y * y)
    return S
def _r_from(S):
    n, sx, sy, sxy, sxx, syy = S.sum(0)
    if n < 3:
        return float("nan")
    cov, vx, vy = sxy / n - sx * sy / n ** 2, sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
    return float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else float("nan")
def cluster_spearman(per_seed, pids_all, n_boot=2000, seed=RNG_SEED):
    """
    per_seed: list of (x, y, pid array) with one entry per seed. Spearman rho = Pearson r of global ranks (ranks fixed per
    seed); 95% CI by resampling PATIENTS (same draw for every seed) and averaging rho over seeds.
    """
    code = {p: i for i, p in enumerate(pids_all)}
    n_p = len(pids_all)
    Ss, rho_seed, ns = [], [], []
    for x, y, pid in per_seed:
        if len(x) < 3:
            Ss.append(np.zeros((n_p, 6)))
            rho_seed.append(float("nan"))
            ns.append(len(x))
            continue
        c = np.array([code[p] for p in pid])
        S = _suff(_ranks(x), _ranks(y), c, n_p)
        Ss.append(S)
        rho_seed.append(_r_from(S))
        ns.append(len(x))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_p, n_p)
        vals = [_r_from(S[draw]) for S in Ss]
        vals = [v for v in vals if np.isfinite(v)]
        boots.append(np.mean(vals) if vals else np.nan)
    boots = np.array(boots)
    ok = rho_seed and [v for v in rho_seed if np.isfinite(v)]
    return {"rho_per_seed": rho_seed, "n_per_seed": ns, "rho_seed_mean": float(np.mean(ok)) if ok else None,
            "ci95_patient_bootstrap": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))] if np.isfinite(boots).any() else None}
def cluster_auc(per_seed, pids_all, n_boot=2000, seed=RNG_SEED):
    """AUROC of x for label y (1 = true alarm, 0 = false alarm), averaged over seeds; patient-cluster bootstrap 95% CI."""
    from scipy.stats import rankdata
    def auc(x, y):
        n1, n0 = int(y.sum()), int((1 - y).sum())
        if n1 == 0 or n0 == 0:
            return float("nan")
        r = rankdata(x)
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    seedvals = [auc(x, y) for x, y, _ in per_seed]
    ok = [v for v in seedvals if np.isfinite(v)]
    rng = np.random.default_rng(seed)
    index = [{p: np.flatnonzero(pid == p) for p in set(pid)} for _, _, pid in per_seed]
    boots = []
    for _ in range(n_boot):
        draw = rng.choice(pids_all, len(pids_all), replace=True)
        vals = []
        for (x, y, pid), idx in zip(per_seed, index):
            sel = np.concatenate([idx[p] for p in draw if p in idx]) if any(p in idx for p in draw) else np.zeros(0, int)
            if len(sel):
                v = auc(x[sel], y[sel])
                if np.isfinite(v):
                    vals.append(v)
        boots.append(np.mean(vals) if vals else np.nan)
    boots = np.array(boots)
    return {"auroc_per_seed": seedvals, "auroc_seed_mean": float(np.mean(ok)) if ok else None,
            "ci95_patient_bootstrap": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))] if np.isfinite(boots).any() else None}
def alarm_table(seed, c, g, vin_test, thr, cfg):
    """One row per base-detector alarm at threshold thr: detector score, HR-rise zmax in the veto look-ahead, FA/TP."""
    from uncertainty_calibration import Stream, generate_alarms
    v = cfg["veto"]
    a = r4.akw(cfg)
    fz = r4.load_frozen(seed, "ours")
    cal = r4.calibrated_scores(fz["lg_val"], fz["sd_val"], fz["lg_test"], fz["sd_test"], c["val_idx"], cfg)["test"]
    tmax = int(g["horizon_s"] - v["hr_delay_s"])
    rows = []
    for ix, sc, vi in zip(c["test_idx"], cal, vin_test):
        s = Stream(np.asarray(sc, float), np.asarray(ix.starts, float), ix.window_s, list(ix.seizures), ix.duration_s)
        al = generate_alarms(s, thr, a["min_consecutive"], a["refractory_s"])
        z = vi["z"][:, :tmax + 1].astype(np.float32)
        for t in al:
            i = int(np.searchsorted(s.starts, t - s.window_s - 1e-6))
            zz = z[i]
            zm = float(np.nanmax(zz)) if np.isfinite(zz).any() else float("nan")
            hit = any(on - a["pre_s"] <= t <= off + a["post_s"] for on, off in s.seizures)
            rows.append({"pid": ix.pid, "score": float(s.scores[i]), "zmax": zm, "true_alarm": bool(hit)})
    return rows
def unit_WHY(args):
    k = r5.common()
    c, g, cfg = k["c"], k["g"], k["c"]["cfg"]
    zthr = float(g["z_thr"])
    pids_all = sorted({ix.pid for ix in c["test_idx"]})
    out = {"definition": {
        "alarms": "alarms of the base (un-vetoed) detector at its validation-chosen threshold for each FA budget, 5 seeds",
        "zmax": "maximum causal heart-rate rise z over the veto look-ahead of the chosen design (full lag window, H = %s s, "
                "hr_delay %s s); this is exactly the quantity the veto uses" % (g["horizon_s"], cfg["veto"]["hr_delay_s"]),
        "score": "calibrated alarm score of the base detector at the alarm window",
        "false_alarm": "alarm outside [onset - 30 s, offset + 60 s] of every seizure",
        "ci": "95% percentile CI from 2000 patient-cluster bootstrap draws (28 test patients; same draw for all seeds; mean over seeds)",
        "veto_design": g}, "budgets": {}}
    for b in BUD:
        tables = []
        for s in SEEDS:
            thr = jl(P(f"seed{s}", "method_base.json"))["ops"][b]["val"]["threshold"]
            rows = alarm_table(s, c, g, k["vt"], thr, cfg)
            tables.append(rows)
        res = {"n_alarms_per_seed": [len(r) for r in tables]}
        per = {"fa": [], "tp": [], "all": []}
        for rows in tables:
            fin = [r for r in rows if np.isfinite(r["zmax"])]
            for key, sel in (("fa", [r for r in fin if not r["true_alarm"]]), ("tp", [r for r in fin if r["true_alarm"]]), ("all", fin)):
                per[key].append((np.array([r["score"] for r in sel]), np.array([r["zmax"] for r in sel]), np.array([r["pid"] for r in sel])))
        res["n_false_alarms_with_hr_per_seed"] = [len(x[0]) for x in per["fa"]]
        res["n_true_alarms_with_hr_per_seed"] = [len(x[0]) for x in per["tp"]]
        res["n_false_alarms_without_hr_per_seed"] = [sum(1 for r in rows if (not r["true_alarm"]) and not np.isfinite(r["zmax"])) for rows in tables]
        # (1) correlation HR rise vs detector score on false alarms (primary) and on all alarms
        res["spearman_fa_zmax_vs_score"] = cluster_spearman(per["fa"], pids_all)
        res["spearman_all_alarms_zmax_vs_score"] = cluster_spearman(per["all"], pids_all)
        # (2) per patient Spearman on false alarms (patients with >= 5 FA alarms in the seed), median over patients
        from scipy.stats import spearmanr
        pp = {}
        for si, (x, y, pid) in enumerate(per["fa"]):
            for p in set(pid):
                m = pid == p
                if m.sum() >= 5 and np.ptp(x[m]) > 0 and np.ptp(y[m]) > 0:
                    pp.setdefault(p, []).append(float(spearmanr(x[m], y[m])[0]))
        vals = np.array([np.mean(v) for v in pp.values()])
        rng = np.random.default_rng(RNG_SEED)
        bm = [np.median(rng.choice(vals, len(vals))) for _ in range(2000)] if len(vals) else []
        res["per_patient_spearman_fa"] = {"n_patients": int(len(vals)), "median": float(np.median(vals)) if len(vals) else None,
                                          "ci95_bootstrap_over_patients": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))] if len(vals) else None,
                                          "rule": "patients with >= 5 false alarms with finite HR rise in a seed; per-patient rho averaged over seeds"}
        # (3) FA vs TP: does the HR rise separate true from false alarms (information available to the veto)?
        lab = []
        for fa, tp in zip(per["fa"], per["tp"]):
            x = np.concatenate([fa[1], tp[1]])
            y = np.concatenate([np.zeros(len(fa[1])), np.ones(len(tp[1]))])
            pid = np.concatenate([fa[2], tp[2]])
            lab.append((x, y, pid))
        res["auroc_zmax_true_vs_false_alarm"] = cluster_auc(lab, pids_all)
        lab_s = [(np.concatenate([fa[0], tp[0]]), y, pid) for (fa, tp), (_, y, pid) in zip(zip(per["fa"], per["tp"]), lab)]
        res["auroc_score_true_vs_false_alarm"] = cluster_auc(lab_s, pids_all)
        # (4) share of alarms whose HR rise reaches the veto threshold, false vs true alarms
        res["share_zmax_ge_zthr"] = {"z_thr": zthr,
                                     "false_alarms_per_seed": [float(np.mean(x[1] >= zthr)) if len(x[1]) else None for x in per["fa"]],
                                     "true_alarms_per_seed": [float(np.mean(x[1] >= zthr)) if len(x[1]) else None for x in per["tp"]]}
        res["zmax_median"] = {"false_alarms": float(np.median(np.concatenate([x[1] for x in per["fa"]]))),
                              "true_alarms": float(np.median(np.concatenate([x[1] for x in per["tp"]]))) if sum(len(x[1]) for x in per["tp"]) else None}
        out["budgets"][b] = res
        sp = res["spearman_fa_zmax_vs_score"]
        note(f"WHY budget {b[0]}: FA alarms/seed {res['n_false_alarms_with_hr_per_seed']}; Spearman(zmax, score) on false alarms = "
             f"{sp['rho_seed_mean']:+.3f} (95% CI {sp['ci95_patient_bootstrap'][0]:+.3f}, {sp['ci95_patient_bootstrap'][1]:+.3f}); "
             f"AUROC of zmax true vs false alarm = {res['auroc_zmax_true_vs_false_alarm']['auroc_seed_mean']}")
    # implication, derived mechanically from the primary budget (1 FA/24 h)
    r = out["budgets"]["1.0"]
    lo, hi = r["spearman_fa_zmax_vs_score"]["ci95_patient_bootstrap"]
    au = r["auroc_zmax_true_vs_false_alarm"]
    out["implication_rule"] = ("HR rise 'tracks' the score if the 95% CI of rho on false alarms excludes 0 on the positive side; "
                               "it 'separates' true from false alarms if the 95% CI of the AUROC excludes 0.5")
    out["implication"] = {"hr_rise_tracks_score_on_false_alarms": bool(lo > 0), "hr_rise_inversely_tracks_score": bool(hi < 0),
                          "hr_rise_separates_true_from_false": bool(au["ci95_patient_bootstrap"] and (au["ci95_patient_bootstrap"][0] > 0.5 or au["ci95_patient_bootstrap"][1] < 0.5)),
                          "primary_budget": "1.0"}
    jd(P("why", "why_analysis.json"), out)
    r4.mark_done("WHY")
    note(f"WHY done: why/why_analysis.json; implication flags {out['implication']}")
# ---------------------------------------------------------------------------
# SQI sensitivity
# ---------------------------------------------------------------------------
def unit_SQI(args):
    import coupling_veto
    k = r5.common()
    c, g, cfg0 = k["c"], k["g"], k["c"]["cfg"]
    cov = r4.coverage_lookup()
    os.makedirs(P("sens_sqi"), exist_ok=True)
    for s in SEEDS:
        fz = {d: r4.load_frozen(s, d) for d in ("ours", "fixed_late_fusion")}
        cal = {d: r4.calibrated_scores(fz[d]["lg_val"], fz[d]["sd_val"], fz[d]["lg_test"], fz[d]["sd_test"], c["val_idx"], cfg0) for d in fz}
        bres = {d: jl(os.path.join(P("base", f"seed{s}"), f"partial_official_{'ours_no_tta' if d == 'ours' else d}.json")) for d in fz}
        for d in fz:
            for thr in SQI_THR_GRID:
                for frac in SQI_FRAC_GRID:
                    path = P("sens_sqi", f"seed{s}_{d}_thr{thr}_frac{frac}.json")
                    if os.path.exists(path):
                        continue
                    t0 = time.time()
                    cfg = copy.deepcopy(cfg0)
                    cfg["veto"]["sqi_thr"], cfg["veto"]["sqi_frac"] = thr, frac
                    r = r4.score_veto_method(fz[d], cfg, c, g, True, k["vv"], k["vt"], cal[d]["test"], bres[d]["ops"], cov)
                    # share of test windows where the quality gate lets the veto act (g = 1)
                    _, _, info = coupling_veto.veto_scores(cal[d]["test"], k["vt"], g, cfg["veto"], c["prior"], True)
                    gs = np.concatenate([x["g"] for x in info["records"]])
                    r["sqi_thr"], r["sqi_frac"], r["gate_open_share_test_windows"] = thr, frac, float(np.mean(gs))
                    r["is_fixed_setting"] = bool(thr == 0.6 and frac == 0.8)
                    jd(path, r)
                    o = r["ops"]
                    e = r["veto_effect_at_base_thresholds"]["1.0"]
                    note(f"SQI seed {s} {d} thr={thr} frac={frac}: test sens@1/2/3 {o[1.0]['test']['sensitivity']:.3f}/{o[2.0]['test']['sensitivity']:.3f}/"
                         f"{o[3.0]['test']['sensitivity']:.3f}, FA/24h {o[1.0]['test']['fa_per_24h']:.2f}/{o[2.0]['test']['fa_per_24h']:.2f}/{o[3.0]['test']['fa_per_24h']:.2f}; "
                         f"gate open {r['gate_open_share_test_windows']:.3f}; FA removed at base thr(1/24h) {e['fa_removed']} of {e['fa_base']} ({time.time() - t0:.0f}s)")
    # summary (reported only)
    out = {"policy": "reported only; the fixed values sqi_thr=0.6 and sqi_frac=0.8 are not re-selected. Thresholds re-picked on validation per setting.",
           "grid": {"sqi_thr": SQI_THR_GRID, "sqi_frac": SQI_FRAC_GRID}, "fixed": {"sqi_thr": 0.6, "sqi_frac": 0.8}, "detectors": {}}
    for d in ("ours", "fixed_late_fusion"):
        out["detectors"][d] = {}
        for thr in SQI_THR_GRID:
            for frac in SQI_FRAC_GRID:
                rs = [jl(P("sens_sqi", f"seed{s}_{d}_thr{thr}_frac{frac}.json")) for s in SEEDS]
                e = {"gate_open_share": an._ms([r["gate_open_share_test_windows"] for r in rs])}
                for b in BUD:
                    ve = [r["veto_effect_at_base_thresholds"][b] for r in rs]
                    e[b] = {"sens": an._ms([r["ops"][b]["test"]["sensitivity"] for r in rs]),
                            "fa_per_24h": an._ms([r["ops"][b]["test"]["fa_per_24h"] for r in rs]),
                            "at_base_threshold": {"fa_base": an._ms([x["fa_base"] for x in ve]), "fa_veto": an._ms([x["fa_veto"] for x in ve]),
                                                  "fa_removed": an._ms([x["fa_removed"] for x in ve]),
                                                  "fa_removed_pct": an._ms([100 * x["fa_removed"] / x["fa_base"] if x["fa_base"] else None for x in ve]),
                                                  "detected_base": an._ms([x["detected_base"] for x in ve]),
                                                  "detected_veto": an._ms([x["detected_veto"] for x in ve])}}
                out["detectors"][d][f"thr{thr}_frac{frac}"] = e
    jd(P("sens_sqi", "sens_sqi_summary.json"), out)
    r4.mark_done("SQI")
    f = out["detectors"]["ours"]["thr0.6_frac0.8"]
    note(f"SQI done: sens_sqi/sens_sqi_summary.json ({len(SQI_THR_GRID)}x{len(SQI_FRAC_GRID)} grid, 5 seeds, 2 detectors, reported only); "
         f"fixed setting (ours): FA removed at base thr, 1/24h = {f['1.0']['at_base_threshold']['fa_removed_pct']['mean']:.1f}% mean over seeds")
# ---------------------------------------------------------------------------
# COST
# ---------------------------------------------------------------------------
def _sync(dev):
    import torch
    if dev.type == "cuda":
        torch.cuda.synchronize()
def _median_time(fn, dev, reps=5, warm=2):
    ts = []
    for i in range(warm + reps):
        _sync(dev)
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        if i >= warm:
            ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), [float(x) for x in ts]
def unit_COST(args):
    import platform
    import torch
    import main as pipeline
    import tta_module
    from uncertainty_calibration import forward_with_mc
    import coupling_veto
    from signal_quality import compute_window_sqi
    from feature_extraction import hr_trace
    k = r5.common()
    c, cfg = k["c"], k["c"]["cfg"]
    n_mc = cfg["uncertainty"]["mc_samples"]
    out = {"hardware": {"cpu": platform.processor(), "platform": platform.platform(), "torch": torch.__version__,
                        "cpu_threads_default": torch.get_num_threads(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
           "window": {"length_s": cfg["data"]["window_s"], "fs": cfg["data"]["fs"], "eval_stride_s": cfg["data"]["eval_stride_s"]},
           "mc_samples": n_mc, "seed_of_model": 0}
    # parameters
    out["parameters"] = {}
    for base in ("ours", "fixed_late_fusion"):
        m = pipeline.build_model(base)
        out["parameters"][base] = {"total": int(sum(p.numel() for p in m.parameters())),
                                   "trainable": int(sum(p.numel() for p in m.parameters() if p.requires_grad))}
    best = jl(P("design", "tta_design.json"))["best"]
    tc = r4.bg_config(cfg, best)
    m0 = pipeline.build_model("ours")
    ad0 = tta_module.TestTimeAdapter(m0, tc, "cpu")
    out["parameters"]["tta_adapted"] = {"modules": list(tc.adapt_modules), "n_params": int(sum(p.numel() for _, p in ad0.params))}
    out["parameters"]["tta_adapted"]["share_of_ours_total"] = out["parameters"]["tta_adapted"]["n_params"] / out["parameters"]["ours"]["total"]
    # a real test record: the longest one
    ri = int(np.argmax([len(ix.starts) for ix in c["test_idx"]]))
    ref, ix = c["test"][ri], c["test_idx"][ri]
    NW = min(2400, len(ix.starts))
    eeg, ecg = pipeline.norm_windows(ref, c["dcfg"], c["stride"])
    eeg, ecg = eeg[:NW], ecg[:NW]
    qe, qc, cp = ix.qe[:NW], ix.qc[:NW], ix.coupling[:NW]
    out["timing_data"] = {"patient": ix.pid, "run": ix.meta.get("run"), "n_windows": int(len(eeg)),
                          "note": "real normalised test windows; timing does not depend on labels"}
    # inference per window
    out["inference"] = {}
    for devname in (["cuda"] if torch.cuda.is_available() else []) + ["cpu", "cpu_1thread"]:
        dev = torch.device("cuda" if devname == "cuda" else "cpu")
        nth = torch.get_num_threads()
        if devname == "cpu_1thread":
            torch.set_num_threads(1)
        out["inference"][devname] = {}
        for base in ("ours", "fixed_late_fusion"):
            model = r4.load_model(0, base, dev)
            e = {}
            n_b = NW if devname != "cpu_1thread" else 600
            sl = slice(0, n_b)
            def det():
                with torch.no_grad():
                    for i in range(0, n_b, 256):
                        model(*[torch.as_tensor(np.asarray(v[i:min(i + 256, n_b)]), dtype=torch.float32, device=dev)
                                for v in (eeg[sl], ecg[sl], qe[sl], qc[sl])])
            def mc():
                with torch.no_grad():
                    forward_with_mc(model, eeg[sl], ecg[sl], qe[sl], qc[sl], n_mc, 256, dev)
            t, _ = _median_time(det, dev, reps=3)
            e["deterministic_batch256_ms_per_window"] = 1000 * t / n_b
            t, _ = _median_time(mc, dev, reps=3)
            e[f"mc_dropout_{n_mc}_batch256_ms_per_window"] = 1000 * t / n_b
            def one():
                with torch.no_grad():
                    model(*[torch.as_tensor(np.asarray(v[:1]), dtype=torch.float32, device=dev) for v in (eeg, ecg, qe, qc)])
            t, _ = _median_time(one, dev, reps=20, warm=5)
            e["deterministic_batch1_ms_per_window"] = 1000 * t
            out["inference"][devname][base] = e
            del model
        torch.set_num_threads(nth)
    # TTA steps (background-only adaptation, chosen design), per chunk, on the real stream
    out["tta_steps"] = {}
    for devname in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        dev = torch.device(devname)
        model = r4.load_model(0, "ours", dev)
        ad = tta_module.TestTimeAdapter(model, tc, dev)
        T = {"forward_before_update": [], "pseudo_label_selection": [], "alert_shift_check": [], "update_step": [], "reset": []}
        orig_f, orig_sel, orig_alert, orig_upd, orig_reset = ad._forward, tta_module.select_pseudo_labels, ad._alert_shift, ad._update, ad.reset
        def timed(key, fn):
            def w(*a, **kw):
                _sync(dev)
                t0 = time.perf_counter()
                r = fn(*a, **kw)
                _sync(dev)
                T[key].append(time.perf_counter() - t0)
                return r
            return w
        n_fwd = {"n": 0}
        def fwd(*a, **kw):                # forward calls outside _update only (the update calls _forward itself)
            return orig_f(*a, **kw)
        # the first _forward per chunk is the causal pre-update pass; calls inside _update are part of the update step
        flag = {"in_update": False}
        def f_timed(*a, **kw):
            if flag["in_update"]:
                return orig_f(*a, **kw)
            return timed("forward_before_update", orig_f)(*a, **kw)
        def u_timed(*a, **kw):
            flag["in_update"] = True
            try:
                return timed("update_step", orig_upd)(*a, **kw)
            finally:
                flag["in_update"] = False
        ad._forward = f_timed
        ad._alert_shift = timed("alert_shift_check", orig_alert)
        ad._update = u_timed
        tta_module.select_pseudo_labels = timed("pseudo_label_selection", orig_sel)
        try:
            _sync(dev)
            t0 = time.perf_counter()
            ad.adapt_stream(eeg, ecg, qe, qc, cp, y_diag=ix.y[:NW], step_s=c["stride"])
            _sync(dev)
            total = time.perf_counter() - t0
        finally:
            tta_module.select_pseudo_labels = orig_sel
        ad2 = tta_module.TestTimeAdapter(model, tc, dev)
        for _ in range(10):
            _sync(dev)
            t0 = time.perf_counter()
            ad2.reset()
            _sync(dev)
            T["reset"].append(time.perf_counter() - t0)
        st = ad.stats
        d = {"n_windows": int(len(eeg)), "chunk_windows": int(tc.chunk), "n_chunks": int(st.n_chunks), "n_updates": int(st.n_updates),
             "n_resets_in_run": int(st.n_resets), "n_alert_resets": int(getattr(st, "n_alert_resets", 0)),
             "total_s": total, "total_ms_per_window": 1000 * total / len(eeg),
             "total_ms_per_chunk": 1000 * total / max(st.n_chunks, 1),
             "real_time_factor": total / (len(eeg) * c["stride"]),
             "note": "real_time_factor = processing time / recorded time (stride-spaced windows); includes feature-free adaptation only"}
        for key, v in T.items():
            if v:
                d[key] = {"n_calls": len(v), "mean_ms": 1000 * float(np.mean(v)), "median_ms": 1000 * float(np.median(v)),
                          "ms_per_window_amortised": 1000 * float(np.sum(v)) / len(eeg)}
        out["tta_steps"][devname] = d
        del model, ad, ad2
    # veto and quality-index cost (CPU)
    cal = r4.calibrated_scores(*[r4.load_frozen(0, "ours")[kk] for kk in ("lg_val", "sd_val", "lg_test", "sd_test")], c["val_idx"], cfg)["test"]
    n_all = int(sum(len(x) for x in cal))
    t, _ = _median_time(lambda: coupling_veto.veto_scores(cal, k["vt"], k["g"], cfg["veto"], c["prior"], True), torch.device("cpu"), reps=3, warm=1)
    out["veto"] = {"n_test_windows": n_all, "total_s": t, "us_per_window": 1e6 * t / n_all,
                   "note": "score adjustment from precomputed HR z-profiles (vectorised, one CPU thread of numpy)"}
    w = window_rec = None
    from data_loader import window_record
    wr = window_record(ref, c["dcfg"]["window_s"], c["stride"], c["dcfg"]["min_overlap"])
    nq = 600
    t, _ = _median_time(lambda: compute_window_sqi(wr.eeg[:nq], wr.ecg[:nq], wr.fs), torch.device("cpu"), reps=3, warm=1)
    out["sqi_extraction"] = {"n_windows": nq, "ms_per_window": 1000 * t / nq}
    ecg_all = np.asarray(ref.ecg, np.float32)
    t, _ = _median_time(lambda: hr_trace(ecg_all, ref.fs), torch.device("cpu"), reps=2, warm=1)
    out["hr_trace_extraction"] = {"record_hours": len(ecg_all) / ref.fs / 3600.0, "total_s": t,
                                  "s_per_hour_of_ecg": t / (len(ecg_all) / ref.fs / 3600.0)}
    jd(P("cost", "cost_analysis.json"), out)
    r4.mark_done("COST")
    g_ = out["inference"].get("cuda", out["inference"]["cpu"])
    note(f"COST done: cost/cost_analysis.json; params ours {out['parameters']['ours']['total']}, fixed_late_fusion "
         f"{out['parameters']['fixed_late_fusion']['total']}, TTA-adapted {out['parameters']['tta_adapted']['n_params']}; "
         f"ours inference {g_['ours']['deterministic_batch256_ms_per_window']:.4f} ms/window (batch 256, {'cuda' if 'cuda' in out['inference'] else 'cpu'}); "
         f"TTA total {out['tta_steps'][next(iter(out['tta_steps']))]['total_ms_per_window']:.3f} ms/window")
# ---------------------------------------------------------------------------
UNITS = {"POWER": unit_POWER, "PLOT": unit_PLOT, "WHY": unit_WHY, "SQI": unit_SQI, "COST": unit_COST}
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=None)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    if args.status:
        for u in ORDER:
            print(u, "done" if os.path.exists(r4.done_path(u)) else "pending")
        return 0
    for u in (args.units.split(",") if args.units else ORDER):
        if os.path.exists(r4.done_path(u)):
            log(f"{u}: skipped (done)")
            continue
        t0 = time.time()
        log(f"{u}: start")
        UNITS[u](args)
        log(f"{u}: finished in {time.time() - t0:.0f}s")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
