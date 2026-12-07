"""
significance_v3.py - paired patient-level tests and confidence intervals for the v3 methods.

Input : <root>/seed{N}/method_<name>.json for N in the seeds (written by run_v3.py U7).
Unit  : test PATIENT. For every method the per-patient counts (seizures, detections, false alarms) and per-patient
        AUPRC are first averaged over the seeds, so n stays at the number of test patients and seeds are never
        counted as patients. Tests then use significance._paired_test (patient bootstrap, 2000 draws, and Wilcoxon)
        and significance._pooled_diff, with Holm correction inside each comparison (FA@b, sens@b, AUPRC).
Output: <root>/significance_v3.json and significance_v3.md
        methods : per method and budget, pooled sensitivity and FA/24h (mean and SD over seeds, 95% patient-bootstrap CI
                  of the seed-averaged counts), AUROC and AUPRC (mean and SD over seeds)
        comparisons : the list in COMPARISONS

Usage
  python code/significance_v3.py --root results/official_v3
  python code/significance_v3.py --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import significance as sig
from evaluate import bootstrap_patient_counts, pooled_from_counts

METHODS = ["combined", "veto_only", "tta_only", "base", "fixed_late_fusion", "foundation", "v2_ours",
           "veto_no_sqi_gate", "fixed_late_fusion_veto"]
COMPARISONS = [("combined", "fixed_late_fusion"), ("combined", "foundation"), ("combined", "v2_ours"),
               ("combined", "base"), ("veto_only", "base"), ("tta_only", "base"), ("combined", "veto_only"),
               ("combined", "tta_only"), ("veto_only", "veto_no_sqi_gate"), ("veto_only", "fixed_late_fusion"),
               ("fixed_late_fusion_veto", "fixed_late_fusion")]


def load_method(root: str, seeds: list[int], name: str) -> list[dict] | None:
    out = []
    for s in seeds:
        p = os.path.join(root, f"seed{s}", f"method_{name}.json")
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def seed_average(runs: list[dict]) -> dict:
    """{"counts": {budget: {pid: averaged counts}}, "auprc": {pid: mean}} for sig.compare."""
    counts, auprc = {}, {}
    for b in runs[0]["ops"]:
        pids = set.intersection(*[set(r["ops"][b]["test"]["per_patient"]) for r in runs])
        cb = {}
        for p in pids:
            ps = [r["ops"][b]["test"]["per_patient"][p] for r in runs]
            cb[p] = {"n_sz": ps[0]["n_sz"], "hours": ps[0]["hours"],
                     "n_det": float(np.mean([x["n_det"] for x in ps])),
                     "n_fa": float(np.mean([x["n_fa"] for x in ps])), "latencies_s": []}
        counts[float(b)] = cb
    pids = set.intersection(*[set(r["window"]["auprc_per_patient"]) for r in runs])
    for p in pids:
        v = [r["window"]["auprc_per_patient"][p] for r in runs]
        v = [x for x in v if x is not None and np.isfinite(x)]
        auprc[p] = float(np.mean(v)) if v else None
    return {"counts": counts, "auprc": auprc}


def method_summary(runs: list[dict], avg: dict, n_boot: int) -> dict:
    out = {"n_seeds": len(runs), "ops": {}}
    for b in sorted(avg["counts"]):
        per_seed = [pooled_from_counts(r["ops"][str(b)]["test"]["per_patient"]) if str(b) in r["ops"]
                    else pooled_from_counts(r["ops"][b]["test"]["per_patient"]) for r in runs]
        ci = bootstrap_patient_counts(avg["counts"][b], n_boot)
        pooled_avg = pooled_from_counts(avg["counts"][b])
        out["ops"][f"{b:g}"] = {
            "sensitivity_seed_mean": float(np.mean([p["sensitivity"] for p in per_seed])),
            "sensitivity_seed_sd": float(np.std([p["sensitivity"] for p in per_seed], ddof=1)) if len(runs) > 1 else None,
            "sensitivity_per_seed": [p["sensitivity"] for p in per_seed],
            "sensitivity_ci95_patient_bootstrap": ci["sensitivity_ci95"],
            "fa_per_24h_seed_mean": float(np.mean([p["fa_per_24h"] for p in per_seed])),
            "fa_per_24h_seed_sd": float(np.std([p["fa_per_24h"] for p in per_seed], ddof=1)) if len(runs) > 1 else None,
            "fa_per_24h_per_seed": [p["fa_per_24h"] for p in per_seed],
            "fa_per_24h_ci95_patient_bootstrap": ci["fa_per_24h_ci95"],
            "n_seizures": pooled_avg["n_seizures"], "nonictal_hours": pooled_avg["hours"],
            "median_latency_s_per_seed": [p["median_latency_s"] for p in per_seed]}
    for k in ("auprc", "auroc", "prevalence", "auprc_lift"):
        v = [r["window"].get(k) for r in runs]
        if all(x is not None for x in v):
            out[k + "_seed_mean"] = float(np.mean(v))
            out[k + "_seed_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            out[k + "_per_seed"] = v
    pa = [x for x in avg["auprc"].values() if x is not None]
    if pa:
        rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(pa, len(pa))) for _ in range(n_boot)]
        out["per_patient_auprc_mean"] = float(np.mean(pa))
        out["per_patient_auprc_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out["n_patients_auprc"] = len(pa)
    return out


def run(root: str, seeds: list[int], n_boot: int = 2000) -> dict:
    tab, summ = {}, {}
    for m in METHODS:
        runs = load_method(root, seeds, m)
        if runs is None:
            continue
        tab[m] = seed_average(runs)
        summ[m] = method_summary(runs, tab[m], n_boot)
    out = {"root": root, "seeds": seeds, "unit": "test patient; metrics averaged over seeds per patient before testing",
           "alpha": 0.05, "n_boot": n_boot, "methods": summ, "comparisons": {}}
    for a, b in COMPARISONS:
        if a in tab and b in tab:
            c = sig.compare(tab, a, b, n_boot=n_boot)
            out["comparisons"][f"{a}_vs_{b}"] = c
    return out


def to_markdown(res: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{v:.3g}"
    lines = ["| A vs B | Test | n patients | mean A | mean B | A-B [95% CI] | p Wilcoxon (Holm) | p bootstrap (Holm) | A better | CI excludes 0 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in res["comparisons"].items():
        for tname, t in c["tests"].items():
            ci = "n/a" if t["ci95"] is None else f"[{t['ci95'][0]:.3g}, {t['ci95'][1]:.3g}]"
            lines.append(f"| {c['a']} vs {c['b']} | {tname} | {t['n_patients']} | {f(t['mean_a'])} | {f(t['mean_b'])} | "
                         f"{f(t['mean_diff'])} {ci} | {f(t['p_wilcoxon'])} ({f(t.get('p_wilcoxon_holm'))}) | "
                         f"{f(t['p_boot'])} ({f(t.get('p_boot_holm'))}) | {t.get('a_better')} | {t.get('ci_excludes_zero')} |")
    return "\n".join(lines)


def _selftest() -> int:
    import tempfile
    rng = np.random.default_rng(3)
    pids = [f"sub-{i:03d}" for i in range(28)]

    def method(fa, sens, auprc, shift=0.0):
        runs = []
        for s in range(3):
            ops, pp_auprc = {}, {}
            for b in (1.0, 2.0, 3.0):
                pp = {p: {"n_sz": 3, "n_det": int(rng.binomial(3, sens)), "n_fa": int(rng.poisson(fa * b * 20 / 24)),
                          "hours": 20.0, "latencies_s": []} for p in pids}
                ops[str(b)] = {"test": {"per_patient": pp}}
            runs.append({"ops": ops, "window": {"auprc": auprc, "auroc": 0.8, "prevalence": 0.001,
                                                 "auprc_per_patient": {p: float(np.clip(rng.normal(auprc, 0.03), 0, 1)) for p in pids}}})
        return runs
    with tempfile.TemporaryDirectory() as td:
        spec = {"combined": method(0.5, 0.7, 0.5), "fixed_late_fusion": method(3.0, 0.7, 0.3), "base": method(0.5, 0.7, 0.5)}
        for m, runs in spec.items():
            for s, r in enumerate(runs):
                os.makedirs(os.path.join(td, f"seed{s}"), exist_ok=True)
                with open(os.path.join(td, f"seed{s}", f"method_{m}.json"), "w") as f:
                    json.dump(r, f)
        res = run(td, [0, 1, 2], n_boot=300)
        c = res["comparisons"]["combined_vs_fixed_late_fusion"]["tests"]
        assert c["fa_per_24h@1"]["a_better"] and c["fa_per_24h@1"]["significant_holm_wilcoxon"], c["fa_per_24h@1"]
        assert c["auprc"]["n_patients"] == 28
        same = res["comparisons"]["combined_vs_base"]["tests"]["fa_per_24h@1"]
        assert not same["significant_holm_wilcoxon"], same
        assert "combined" in res["methods"] and len(res["methods"]["combined"]["ops"]) == 3
        assert "|" in to_markdown(res)
    print("significance_v3 selftest OK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if not a.root:
        ap.error("--root is required")
    res = run(a.root, [int(s) for s in a.seeds.split(",")], a.n_boot)
    with open(os.path.join(a.root, "significance_v3.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.root, "significance_v3.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(res) + "\n")
    print("wrote", os.path.join(a.root, "significance_v3.json"), "comparisons:", len(res["comparisons"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
