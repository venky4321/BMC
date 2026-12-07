"""
significance.py - paired patient-level significance tests on run outputs.

Input : one or more run directories written by main.py (each holds results.json with per-patient
        event counts and per-patient AUPRC for every method and false-alarm budget).
Output: results/significance.json (and a short markdown table next to it).

For a pair of methods (A, B) and every budget b the tests are paired over test PATIENTS:
  * FA/24h  per patient (non-ictal hours as denominator), lower is better
  * sensitivity per patient (patients with >= 1 annotated seizure), higher is better
  * AUPRC per patient (patients with >= 1 ictal window), higher is better, threshold free
Each test reports the mean paired difference A - B, a patient-bootstrap 95% CI, a bootstrap p-value, the
Wilcoxon signed-rank p-value, and the pooled (event-weighted) difference with a patient-bootstrap CI.
Holm correction is applied within the family of one comparison (FA@b, sens@b for each budget, AUPRC) on
both p-values.

Comparisons
  N3 (physiology-gated filter vs confidence-only filter):
      ours (= tta_quality_coupling) vs tta_confidence_only      <- the claim of the paper
      tta_coupling_only vs tta_confidence_only                  (coupling effect without SQI)
  ours vs every other method present (ours_no_tta, fixed_late_fusion, foundation, tta_quality_only,
      tta_coupling_only, no_uncertainty, no_quality_gate).
In loco runs the patients of all folds are pooled (every patient is tested exactly once).

Usage
  python code/significance.py --results results/official_seed0 [results/loco_seed0] --out results/significance.json
  python code/significance.py --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ALIASES = {"tta_quality_coupling": "ours", "no_tta": "ours_no_tta"}
N3_COMPARISONS = [("ours", "tta_confidence_only"), ("tta_coupling_only", "tta_confidence_only")]
OTHER_PARTNERS = ["ours_no_tta", "fixed_late_fusion", "foundation", "tta_quality_only", "tta_coupling_only",
                  "no_uncertainty", "no_quality_gate"]


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1). NaN stays NaN and is not counted."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out.tolist()


def load_tables(run_dirs: list[str]) -> dict:
    """
    {method: {"counts": {budget: {pid: {n_sz, n_det, n_fa, hours}}}, "auprc": {pid: value}}}
    pooled over all folds of all given run directories (a patient appears once per run directory).
    """
    tab: dict = {}
    for d in run_dirs:
        with open(os.path.join(d, "results.json"), encoding="utf-8") as f:
            res = json.load(f)
        tab_one: dict = {}
        for fold, r in res.items():
            for m, v in r.items():
                if m.startswith("_"):
                    continue
                t = tab_one.setdefault(m, {"counts": {}, "auprc": {}})
                for b, o in v["ops"].items():
                    t["counts"].setdefault(float(b), {}).update(o["test"]["per_patient"])
                t["auprc"].update({k: x for k, x in v["window"]["auprc_per_patient"].items()})
            for a, tgt in r.get("_aliases", {}).items():
                if tgt in tab_one:
                    tab_one[a] = tab_one[tgt]
        for m, t in tab_one.items():
            tab.setdefault(m, {"counts": {}, "auprc": {}})
            for b, c in t["counts"].items():
                tab[m]["counts"].setdefault(b, {}).update({f"{os.path.basename(d)}:{k}": v for k, v in c.items()})
            tab[m]["auprc"].update({f"{os.path.basename(d)}:{k}": v for k, v in t["auprc"].items()})
    return tab


def _paired_test(a: dict, b: dict, n_boot: int, rng) -> dict:
    """
    a, b: {pid: per-patient value} -> paired statistics over the common patients.
    """
    pids = [p for p in a if p in b and a[p] is not None and b[p] is not None
            and np.isfinite(a[p]) and np.isfinite(b[p])]
    if len(pids) < 2:
        return {"n_patients": len(pids), "mean_a": None, "mean_b": None, "mean_diff": None, "ci95": None,
                "p_boot": None, "p_wilcoxon": None}
    x = np.array([a[p] for p in pids], float)
    y = np.array([b[p] for p in pids], float)
    d = x - y
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boot = d[idx].mean(1)
    p_boot = float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))
    try:
        from scipy.stats import wilcoxon
        p_w = 1.0 if np.all(d == 0) else float(wilcoxon(x, y, zero_method="wilcox").pvalue)
    except Exception:
        p_w = None
    return {"n_patients": len(pids), "mean_a": float(x.mean()), "mean_b": float(y.mean()),
            "mean_diff": float(d.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p_boot": p_boot, "p_wilcoxon": p_w}


def _pooled_diff(ca: dict, cb: dict, kind: str, n_boot: int, rng) -> dict:
    pids = [p for p in ca if p in cb]
    if not pids:
        return {"pooled_diff": None, "pooled_ci95": None}

    def pooled(c, ps):
        if kind == "fa":
            h = sum(c[p]["hours"] for p in ps)
            return sum(c[p]["n_fa"] for p in ps) / h * 24.0 if h > 0 else np.nan
        n = sum(c[p]["n_sz"] for p in ps)
        return sum(c[p]["n_det"] for p in ps) / n if n else np.nan

    est = pooled(ca, pids) - pooled(cb, pids)
    bs = []
    for _ in range(n_boot):
        ps = [pids[i] for i in rng.integers(0, len(pids), len(pids))]
        bs.append(pooled(ca, ps) - pooled(cb, ps))
    bs = np.asarray(bs, float)
    ci = [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))] if np.isfinite(bs).any() else None
    return {"pooled_diff": None if not np.isfinite(est) else float(est), "pooled_ci95": ci}


def compare(tab: dict, name_a: str, name_b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """All paired tests of A vs B with Holm correction inside this comparison."""
    name_a, name_b = ALIASES.get(name_a, name_a), ALIASES.get(name_b, name_b)
    rng = np.random.default_rng(seed)
    A, B = tab[name_a], tab[name_b]
    tests = {}
    for b in sorted(A["counts"]):
        ca, cb = A["counts"][b], B["counts"][b]
        fa = lambda c: {p: (v["n_fa"] / v["hours"] * 24.0 if v["hours"] > 0 else np.nan) for p, v in c.items()}
        se = lambda c: {p: (v["n_det"] / v["n_sz"] if v["n_sz"] > 0 else np.nan) for p, v in c.items()}
        t = _paired_test(fa(ca), fa(cb), n_boot, rng)
        t.update(_pooled_diff(ca, cb, "fa", n_boot, rng))
        t["better"] = "lower"
        tests[f"fa_per_24h@{b:g}"] = t
        t = _paired_test(se(ca), se(cb), n_boot, rng)
        t.update(_pooled_diff(ca, cb, "sens", n_boot, rng))
        t["better"] = "higher"
        tests[f"sensitivity@{b:g}"] = t
    t = _paired_test(A["auprc"], B["auprc"], n_boot, rng)
    t["better"] = "higher"
    tests["auprc"] = t
    keys = list(tests)
    for field_, out in (("p_boot", "p_boot_holm"), ("p_wilcoxon", "p_wilcoxon_holm")):
        adj = holm([tests[k][field_] if tests[k][field_] is not None else np.nan for k in keys])
        for k, v in zip(keys, adj):
            tests[k][out] = None if not np.isfinite(v) else v
    for k in keys:   # direction-aware verdict at alpha = 0.05 (Holm, Wilcoxon) and CI excluding zero
        t = tests[k]
        if t["mean_diff"] is None:
            t["a_better"] = None
            continue
        sign = -1.0 if t["better"] == "lower" else 1.0
        t["a_better"] = bool(sign * t["mean_diff"] > 0)
        t["significant_holm_wilcoxon"] = bool(t["p_wilcoxon_holm"] is not None and t["p_wilcoxon_holm"] < 0.05)
        t["ci_excludes_zero"] = bool(t["ci95"][0] > 0 or t["ci95"][1] < 0)
    return {"a": name_a, "b": name_b, "tests": tests}


def run(run_dirs: list[str], n_boot: int = 2000) -> dict:
    tab = load_tables(run_dirs)
    out = {"run_dirs": run_dirs, "unit": "test patient (loco: patients of all folds pooled)",
           "alpha": 0.05, "n3_coupling_vs_confidence": {}, "ours_vs_others": {}, "notes": [
               "Holm correction is applied within each comparison (FA@b, sens@b for every budget, AUPRC).",
               "Per-patient sensitivity uses patients with >= 1 annotated seizure; per-patient AUPRC uses patients "
               "with >= 1 ictal window; FA/24h uses retained non-ictal hours."]}
    for a, b in N3_COMPARISONS:
        if ALIASES.get(a, a) in tab and ALIASES.get(b, b) in tab:
            out["n3_coupling_vs_confidence"][f"{a}_vs_{b}"] = compare(tab, a, b, n_boot)
    if "ours" in tab:
        for m in OTHER_PARTNERS:
            if m in tab:
                out["ours_vs_others"][f"ours_vs_{m}"] = compare(tab, "ours", m, n_boot)
    return out


def to_markdown(sig: dict) -> str:
    lines = ["| Comparison (A vs B) | Test | n | mean A | mean B | A-B [95% CI] | p Wilcoxon (Holm) | p boot (Holm) |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda v: "n/a" if v is None else f"{v:.3g}"
    for grp in ("n3_coupling_vs_confidence", "ours_vs_others"):
        for key, c in sig.get(grp, {}).items():
            for tname, t in c["tests"].items():
                ci = "n/a" if t["ci95"] is None else f"[{t['ci95'][0]:.3g}, {t['ci95'][1]:.3g}]"
                lines.append(f"| {c['a']} vs {c['b']} | {tname} | {t['n_patients']} | {f(t['mean_a'])} | "
                             f"{f(t['mean_b'])} | {f(t['mean_diff'])} {ci} | "
                             f"{f(t['p_wilcoxon'])} ({f(t.get('p_wilcoxon_holm'))}) | "
                             f"{f(t['p_boot'])} ({f(t.get('p_boot_holm'))}) |")
    return "\n".join(lines)


def _selftest() -> int:
    rng = np.random.default_rng(1)
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]), holm([0.01, 0.04, 0.03])
    assert holm([0.5, np.nan])[1] != holm([0.5, np.nan])[1]  # NaN preserved
    pids = [f"sub-{i:03d}" for i in range(30)]

    def mk(fa_rate, sens_p, auprc):
        counts = {}
        for b in (1.0, 2.0, 3.0):
            counts[b] = {}
            for p in pids:
                hrs = 20.0
                n_sz = 3
                counts[b][p] = {"n_sz": n_sz, "n_det": int(rng.binomial(n_sz, sens_p)),
                                "n_fa": int(rng.poisson(fa_rate * b * hrs / 24)), "hours": hrs, "latencies_s": []}
        return {"counts": counts, "auprc": {p: float(np.clip(rng.normal(auprc, 0.05), 0, 1)) for p in pids}}

    tab = {"ours": mk(0.5, 0.7, 0.5), "tta_confidence_only": mk(3.0, 0.7, 0.3), "ours_no_tta": mk(0.5, 0.7, 0.5)}
    c = compare(tab, "ours", "tta_confidence_only", n_boot=500)
    fa1 = c["tests"]["fa_per_24h@1"]
    assert fa1["a_better"] and fa1["significant_holm_wilcoxon"] and fa1["ci_excludes_zero"], fa1
    assert c["tests"]["auprc"]["a_better"] and c["tests"]["auprc"]["p_wilcoxon_holm"] < 0.05
    same = compare(tab, "ours", "ours_no_tta", n_boot=500)
    assert not same["tests"]["fa_per_24h@1"]["significant_holm_wilcoxon"], same["tests"]["fa_per_24h@1"]
    # directory round trip
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        def blob(t):
            return {"ops": {str(b): {"test": {"per_patient": t["counts"][b]}} for b in t["counts"]},
                    "window": {"auprc_per_patient": t["auprc"]}}
        res = {"official": {**{k: blob(v) for k, v in tab.items()}, "_aliases": {"no_tta": "ours_no_tta"}}}
        with open(os.path.join(td, "results.json"), "w") as f:
            json.dump(res, f)
        sig = run([td], n_boot=200)
        assert "ours_vs_tta_confidence_only" in sig["ours_vs_others"] or sig["n3_coupling_vs_confidence"], sig.keys()
        assert sig["n3_coupling_vs_confidence"]["ours_vs_tta_confidence_only"]["tests"]["fa_per_24h@1"]["a_better"]
        assert "|" in to_markdown(sig)
    print("significance selftest OK")
    return 0


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", default=None, help="run directories with results.json")
    ap.add_argument("--out", default=os.path.join(here, "..", "results", "significance.json"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    if not args.results:
        ap.error("--results is required")
    for d in args.results:
        if os.path.normpath(d).replace("\\", "/").split("/")[-1] in ("smoke",) or "/smoke/" in d.replace("\\", "/"):
            print("warning: results/smoke is synthetic and must never be cited", file=sys.stderr)
    sig = run(args.results, args.n_boot)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sig, f, indent=1)
    with open(os.path.splitext(args.out)[0] + ".md", "w", encoding="utf-8") as f:
        f.write(to_markdown(sig) + "\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
