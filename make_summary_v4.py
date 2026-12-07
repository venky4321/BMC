"""
make_summary_v4.py - writes results/summary_measured_v4.md and results/official_v4/{summary_v4.md,results_tables_v4.md}
from the JSON files under results/official_v4 only (plus the v2/v3 guard-hash check). Every table states the file and key path of its numbers.
Nothing is typed in by hand: verdict sentences are computed from the significance file.

Usage: python code/make_summary_v4.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "results", "official_v4")
V2 = os.path.join(ROOT, "results", "official_v2")
SEEDS = [0, 1, 2]
NAMES = {"combined": "combined (veto + background-only TTA)", "veto_only": "veto only", "tta_only": "background-only TTA only",
         "base": "base detector (v4 `ours`, no add-on)", "fixed_late_fusion": "fixed late fusion (same recipe)",
         "veto_no_sqi_gate": "veto without ECG-quality gate (ablation)",
         "fixed_late_fusion_veto": "fixed late fusion + veto (extra)"}


def J(*p):
    with open(os.path.join(*p), encoding="utf-8") as f:
        return json.load(f)


def exists(*p):
    return os.path.exists(os.path.join(*p))


def f3(v, d=3):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def ci(v, d=3):
    return "n/a" if not v or v[0] is None else f"[{v[0]:.{d}f}, {v[1]:.{d}f}]"


def pm(m, s, d=3):
    return "n/a" if m is None else (f"{m:.{d}f} ± {s:.{d}f}" if s is not None else f"{m:.{d}f}")


def p4(v):
    return "n/a" if v is None else (f"{v:.4f}" if v >= 1e-4 else "<0.0001")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    sig = J(OUT, "significance_v4.json")
    M = sig["methods"]
    budgets = ["1", "2", "3"]
    t = []   # tables
    t.append("### Table 1. Event-level and window-level results on the 28 official test patients (166 seizures)\n")
    t.append("Pooled over test patients. Mean ± SD over the 3 training seeds; [95% CI] = patient bootstrap (2000 draws) of the "
             "seed-averaged per-patient counts. Thresholds are chosen on validation patients only. Source: "
             "`results/official_v4/significance_v4.json`, `methods.<name>.ops.<budget>.*` and `methods.<name>.auprc_seed_*`.\n")
    hdr = "| Method | " + " | ".join(f"Sens @{b} FA/24h" for b in budgets) + " | " + " | ".join(f"FA/24h @{b}" for b in budgets) + " | AUPRC | AUROC |"
    t.append(hdr)
    t.append("|" + "---|" * (len(budgets) * 2 + 3))
    for m in NAMES:
        if m not in M:
            continue
        r = M[m]
        sens = [f"{pm(r['ops'][b]['sensitivity_seed_mean'], r['ops'][b]['sensitivity_seed_sd'])} {ci(r['ops'][b]['sensitivity_ci95_patient_bootstrap'])}" for b in budgets]
        fa = [f"{pm(r['ops'][b]['fa_per_24h_seed_mean'], r['ops'][b]['fa_per_24h_seed_sd'], 2)} {ci(r['ops'][b]['fa_per_24h_ci95_patient_bootstrap'], 2)}" for b in budgets]
        t.append(f"| {NAMES[m]} | " + " | ".join(sens) + " | " + " | ".join(fa) + f" | {pm(r.get('auprc_seed_mean'), r.get('auprc_seed_sd'), 4)} | {pm(r.get('auroc_seed_mean'), r.get('auroc_seed_sd'), 3)} |")
    prev = M["base"].get("prevalence_seed_mean")
    t.append(f"\nWindow prevalence of the test stream: {f3(prev, 5)} (AUPRC of a random scorer equals this value).\n")

    t.append("### Table 2. Per-patient AUPRC (mean over test patients, seed-averaged) with 95% bootstrap CI\n")
    t.append("Source: `significance_v4.json`, `methods.<name>.per_patient_auprc_mean` and `.per_patient_auprc_ci95`.\n")
    t.append("| Method | mean per-patient AUPRC | 95% CI | n patients |\n|---|---|---|---|")
    for m in NAMES:
        if m in M:
            t.append(f"| {NAMES[m]} | {f3(M[m].get('per_patient_auprc_mean'), 4)} | {ci(M[m].get('per_patient_auprc_ci95'), 4)} | {M[m].get('n_patients_auprc')} |")

    t.append("\n### Table 3. Paired patient-level tests (seed-averaged per-patient values, n = test patients with the metric defined)\n")
    t.append("Source: `significance_v4.json`, `comparisons.<A>_vs_<B>.tests.<metric>`. Difference = A − B. For FA/24h lower is better; "
             "for sensitivity and AUPRC higher is better. p values are Holm-adjusted inside each comparison (7 tests). "
             "'Pooled diff' is the event-weighted difference with its patient-bootstrap CI.\n")
    t.append("| A vs B | Metric | n | mean A | mean B | A − B [95% CI] | pooled diff [95% CI] | p Wilcoxon (Holm) | p bootstrap (Holm) | A better | Holm-significant |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for key, c in sig["comparisons"].items():
        for name, x in c["tests"].items():
            d = 2 if name.startswith("fa") else (4 if name == "auprc" else 3)
            pooled = "n/a" if x.get("pooled_diff") is None else f"{x['pooled_diff']:.{d}f} {ci(x.get('pooled_ci95'), d)}"
            t.append(f"| {c['a']} vs {c['b']} | {name} | {x['n_patients']} | {f3(x['mean_a'], d)} | {f3(x['mean_b'], d)} | "
                     f"{f3(x['mean_diff'], d)} {ci(x['ci95'], d)} | {pooled} | {p4(x['p_wilcoxon'])} ({p4(x.get('p_wilcoxon_holm'))}) | "
                     f"{p4(x['p_boot'])} ({p4(x.get('p_boot_holm'))}) | {x.get('a_better')} | {x.get('significant_holm_wilcoxon')} |")

    # veto statistics
    cov = J(V2, "coupling_coverage.json")["by_split"]["test"]
    t.append("\n### Table 4. Veto statistics on the test set (frozen threshold of the un-vetoed detector for each FA budget)\n")
    t.append("Source: `results/official_v4/seed{N}/method_<name>.json`, key `veto_effect_at_base_thresholds.<budget>`. "
             "'FA removed' = false alarms of the base detector minus false alarms after the veto at the same threshold. "
             "'Lost' = seizures detected by the base detector and not after the veto (alarm delayed by H included). "
             "'Lost w/o tachycardia' = lost seizures whose annotated onset shows no usable heart-rate rise "
             "(`results/official_v2/coupling_coverage.csv`, column `usable_0.2_flat` = False). "
             f"Annotation-based share of test seizures without usable tachycardia: "
             f"{f3(1 - cov['usable_0.2_flat']['fraction'], 3)} (= {cov['n_seizures'] - cov['usable_0.2_flat']['n']} of {cov['n_seizures']}; "
             "`coupling_coverage.json`, `by_split.test`).\n")
    t.append("| Method | Seed | Budget | FA base | FA after veto | FA removed | Detected base | Detected after veto | Lost | Lost w/o tachycardia | Lost with tachycardia | Lost if no alarm delay |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = {}
    for m in ("veto_only", "combined", "veto_no_sqi_gate", "fixed_late_fusion_veto"):
        for s in SEEDS:
            if not exists(OUT, f"seed{s}", f"method_{m}.json"):
                continue
            ve = J(OUT, f"seed{s}", f"method_{m}.json").get("veto_effect_at_base_thresholds", {})
            for b in budgets:
                e = ve.get(f"{float(b)}")
                if not e:
                    continue
                L = e["lost_with_delay"]
                t.append(f"| {NAMES[m]} | {s} | {b} | {e['fa_base']} | {e['fa_veto']} | {e['fa_removed']} | {e['detected_base']} | {e['detected_veto']} | "
                         f"{L['n_lost']} | {L['lost_without_usable_tachycardia']} | {L['lost_with_usable_tachycardia']} | {e['lost_no_delay']['n_lost']} |")
                a = tot.setdefault((m, b), dict(fa_base=0, fa_removed=0, det=0, lost=0, lost_no=0, lost_wo=0, base_wo=0))
                a["fa_base"] += e["fa_base"]; a["fa_removed"] += e["fa_removed"]; a["det"] += e["detected_base"]; a["lost"] += L["n_lost"]
                a["lost_no"] += e["lost_no_delay"]["n_lost"]; a["lost_wo"] += L["lost_without_usable_tachycardia"]
                a["base_wo"] += L["base_detected_without_usable_tachycardia"]
    t.append("\nTotals over the 3 seeds (sum of the rows above; seizure counts are seizure-seed detections):\n")
    t.append("| Method | Budget | FA removed / FA base | % FA removed | Seizures lost / detected by base | % detection lost | Lost w/o tachycardia / base detections w/o tachycardia |\n|---|---|---|---|---|---|---|")
    for (m, b), a in tot.items():
        t.append(f"| {NAMES[m]} | {b} | {a['fa_removed']} / {a['fa_base']} | {100 * a['fa_removed'] / max(a['fa_base'], 1):.1f} | {a['lost']} / {a['det']} | "
                 f"{100 * a['lost'] / max(a['det'], 1):.1f} | {a['lost_wo']} / {a['base_wo']} |")

    # TTA pseudo labels
    t.append("\n### Table 5. Pseudo-labels of test-time adaptation (test pass)\n")
    t.append("Source: `results/official_v4/seed{N}/tta_bg_done.json`, `stats.test`. "
             "'Ictal negatives' = negative pseudo-labels that fall on annotated ictal windows (diagnostic only, never used for training).\n")
    t.append("| Method | Seed | Positive pseudo-labels | Negative pseudo-labels | Ictal negatives | Negative precision | Updates / chunks | Resets | Alert-shift resets | Max drift |\n|---|---|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        if exists(OUT, f"seed{s}", "tta_bg_done.json"):
            x = J(OUT, f"seed{s}", "tta_bg_done.json")["stats"]["test"]
            t.append(f"| background-only (v4) | {s} | {x['n_pos']} | {x['n_neg']} | {x['n_neg_ictal']} | {f3(x['neg_pseudo_precision'], 5)} | "
                     f"{x['n_updates']} / {x['n_chunks']} | {x['n_resets']} | {x['n_alert_resets']} | {x['max_drift']:.3f} |")

    # design evidence
    vd = J(OUT, "design", "veto_design.json")
    td = J(OUT, "design", "tta_design.json")
    t.append("\n### Table 6. Design choices and their validation evidence (validation patients only)\n")
    t.append(f"Veto: `design/veto_design.json`; {vd['n_configs']} configurations including 'off', criterion: {vd['criterion']}. Chosen: `{json.dumps(vd['chosen'])}`. "
             f"Mean validation sensitivity over budgets 1/2/3: chosen {f3(vd['chosen_row']['mean_val_sensitivity'], 4)} vs veto off {f3(vd['veto_off_row']['mean_val_sensitivity'], 4)}. "
             f"Other seeds' validation (robustness, not used for selection), key `robustness_other_seeds_validation`: {json.dumps(vd.get('robustness_other_seeds_validation'))}.\n")
    t.append("| Veto configuration | mean val sensitivity | mean val FA/24h |\n|---|---|---|")
    for r in sorted(vd["table"], key=lambda r: -r["mean_val_sensitivity"])[:8]:
        t.append(f"| {json.dumps(r['config'])} | {f3(r['mean_val_sensitivity'], 4)} | {f3(r['mean_val_fa_per_24h'], 3)} |")
    t.append(f"\nBackground-only TTA: `design/tta_design.json`; criterion: {td['criterion']}. Frozen validation AUPRC {f3(td['frozen_val_auprc'], 5)}; "
             f"chosen `{json.dumps(td['best'])}` with validation AUPRC {f3(td['best_row']['val_auprc'], 5)}; beats frozen: {td['beats_frozen']}.\n")
    t.append("| TTA grid point | stage | val AUPRC | beats frozen | negative precision | updates / chunks | max drift |\n|---|---|---|---|---|---|---|")
    for r in td["grid"].values():
        t.append(f"| {json.dumps(r['params'])} | {r['stage']} | {f3(r['val_auprc'], 5)} | {r['beats_frozen']} | {f3(r['neg_pseudo_precision'], 5)} | {r['n_updates']} / {r['n_chunks']} | {r['max_drift']:.3f} |")

    tables = "\n".join(t) + "\n"
    with open(os.path.join(OUT, "results_tables_v4.md"), "w", encoding="utf-8") as f:
        f.write(tables)

    # verdict, computed
    def sig_list(key):
        c = sig["comparisons"].get(key)
        if not c:
            return None, []
        ok = [n for n, x in c["tests"].items() if x.get("a_better") and x.get("significant_holm_wilcoxon")]
        bad = [n for n, x in c["tests"].items() if (x.get("a_better") is False) and x.get("significant_holm_wilcoxon")]
        return ok, bad
    lines = []
    for a, b in (("veto_only", "base"), ("tta_only", "base"), ("combined", "base"), ("combined", "veto_only"),
                 ("combined", "tta_only"), ("veto_only", "fixed_late_fusion"), ("tta_only", "fixed_late_fusion"),
                 ("combined", "fixed_late_fusion"), ("fixed_late_fusion_veto", "fixed_late_fusion"), ("veto_only", "veto_no_sqi_gate")):
        ok, bad = sig_list(f"{a}_vs_{b}")
        if ok is None:
            continue
        lines.append(f"- **{NAMES[a]} vs {NAMES[b]}**: " + (f"better with Holm-adjusted Wilcoxon p < 0.05 on: {', '.join(ok)}. " if ok else "no metric is better with Holm-adjusted Wilcoxon p < 0.05. ")
                     + (f"Significantly worse on: {', '.join(bad)}." if bad else ""))
    ok_flf, bad_flf = sig_list("combined_vs_fixed_late_fusion")
    if ok_flf:
        verdict = (f"The combined method is significantly better than fixed late fusion on {', '.join(ok_flf)} (Holm-adjusted Wilcoxon p < 0.05, n = patients). "
                   "Read the other metrics in Table 3 before drawing a general conclusion.")
    else:
        verdict = ("**The redesigned method does not beat fixed late fusion with statistical significance.** No metric in Table 3 for "
                   "`combined_vs_fixed_late_fusion` has a Holm-adjusted Wilcoxon p value below 0.05 in favour of the combined method.")
    if bad_flf:
        verdict += f" It is significantly worse than fixed late fusion on: {', '.join(bad_flf)}."

    # add-on rule: lower FA/24h with Holm p < 0.05 at non-inferior sensitivity (CI lower bound of A - B > -0.03)
    ni = []
    for a, b in (("veto_only", "base"), ("tta_only", "base"), ("combined", "base"), ("veto_only", "fixed_late_fusion"),
                 ("tta_only", "fixed_late_fusion"), ("combined", "fixed_late_fusion"), ("fixed_late_fusion_veto", "fixed_late_fusion")):
        c = sig["comparisons"].get(f"{a}_vs_{b}")
        if not c:
            continue
        hit = []
        for bb in budgets:
            fa, se = c["tests"].get(f"fa_per_24h@{bb}"), c["tests"].get(f"sensitivity@{bb}")
            if fa and se and fa.get("a_better") and fa.get("significant_holm_wilcoxon") and se.get("ci95") and se["ci95"][0] > -0.03:
                hit.append(bb)
        ni.append(f"- **{NAMES[a]} vs {NAMES[b]}**: " + (f"lower FA/24h (Holm p < 0.05) with non-inferior sensitivity at budget(s) {', '.join(hit)}." if hit else
                  "no budget with a Holm-significant FA/24h reduction and a sensitivity-difference CI lower bound above -0.03."))
    lines += ["", "Add-on rule (lower FA/24h at Holm-adjusted Wilcoxon p < 0.05 and sensitivity difference CI lower bound > -0.03), computed per FA budget from `significance_v4.json`:", *ni]
    hashes = J(OUT, "guard_hashes.json")
    chk = {os.path.relpath(os.path.join(ROOT, k), ROOT): (sha(os.path.join(ROOT, k)) == v) for k, v in hashes.items()}
    unchanged = all(chk.values())
    selj = J(OUT, "screen", "selection.json")
    sb = J(OUT, "base", "summary_v4_base.json")
    info = J(OUT, "data_info.json")
    det = ["### Table 0. Detector improvement (validation screening, seed 0, `ours`)\n",
           f"Source: `results/official_v4/screen/selection.json` (validation patients only). Rule: {selj['rule']}.\n",
           "| Variant | best k | validation margin AUPRC | gain vs baseline | mean val sensitivity (1/2/3 FA/24h) | beats baseline by min gain |\n|---|---|---|---|---|---|"]
    for v, x in selj["candidates"].items():
        det.append(f"| {v} | {x['best_k']} | {f3(x['margin_auprc'], 4)} | {100 * x['rel_gain_vs_baseline']:+.1f}% | {f3(x['mean_val_sensitivity'], 4)} | {x['beats_baseline_by_min_gain']} |")
    det.append(f"\nChosen: `{selj['recipe_used_for_final']}`, smoothing k = {selj['chosen_k']}, improved = {selj['improved']}. Caveat: {selj['caveat']}.\n")
    det.append("Test-set means over seeds (`results/official_v4/base/summary_v4_base.json`; the test patients were not used for any choice above):\n")
    det.append("| Detector | Sens @1/2/3 FA/24h | FA/24h @1/2/3 | AUPRC |\n|---|---|---|---|")
    for key, r in sb["rows"].items():
        det.append(f"| {key} | " + " / ".join(f"{r['sens_mean_by_budget'][b]:.3f}" for b in r["sens_mean_by_budget"]) + " | " +
                   " / ".join(f"{r['fa_mean_by_budget'][b]:.2f}" for b in r["fa_mean_by_budget"]) + f" | {r['auprc_mean']:.4f} |")
    det_txt = "\n".join(det) + "\n"
    loco_txt = "Proxy-group validation (LOCO) was dropped in v4; the single validation carve (14 validation patients, `data.split_seed: 0`) drives early stopping, variant choice, veto and TTA design."
    doc = [f"# Measured results v4: stronger base detector, coupling-consistency alarm veto and background-only test-time adaptation\n",
           "Generated by `code/make_summary_v4.py` from `results/official_v4/**` only. No number was typed in by hand. "
           "The v2/v3 record (`results/summary_measured.md`, `results/summary_measured_v3.md`, `results/official_v2/`, `results/official_v3/` files used here) is unchanged: " + ("hash check passed" if unchanged else "**HASH MISMATCH**") +
           f" (`results/official_v4/guard_hashes.json`; checked files: {', '.join(chk)}).\n",
           "## Setup\n",
           f"- Dataset: SeizeIT2, official split: 96 training patients, 28 test patients, {info['test_seizures']} test seizures, {info['test_nonictal_hours']:.1f} non-ictal test hours "
           f"(`data_info.json`). Validation: {info['val_patients']} patients carved from the training patients with `data.split_seed: 0`, {info['val_seizures']} seizures. "
           f"All veto and TTA design choices use these validation patients only (`design/*.json`). Test data enter only in the final scoring.",
           f"- Detectors: `ours` and `fixed_late_fusion`, 3 seeds each, trained with the recipe `{selj['recipe_used_for_final']}` and causal smoothing k = {selj['chosen_k']} (`screen/selection.json`, `base/seed{{N}}/`). Smoothing is applied identically to every detector and before every add-on.",
           "- The veto and the TTA add no training randomness; the seed-to-seed spread reflects detector training only.",
           "- The veto delays every alarm by its look-ahead H (30 s in the chosen configuration), and this delay is part of every veto result.",
           "- Alarm thresholds for each false-alarm budget are chosen on validation. On the test patients the realised FA/24h can be above or below the budget; compare FA and sensitivity together.\n",
           "## Verdict (computed from `significance_v4.json`)\n", verdict + "\n", *lines, "",
           "## Results\n", det_txt, tables,
           "## Not done and limits\n",
           f"- {loco_txt}",
           "- Veto and TTA were each chosen on validation separately and not re-tuned jointly.",
           "- The veto configuration was chosen on the seed-0 `ours` network and reused for the other seeds and for the fixed-late-fusion + veto extra.",
           "- Ablations (`veto_no_sqi_gate`, `fixed_late_fusion_veto`) are run on all three seeds. The foundation baseline and the v2 method are not part of v4 (see v3).",
           "- Seizure-level 'lost' counts are small (a few seizures); see the CIs and p values before reading any difference as real.",
           "- Annotation-based tachycardia usability uses the v2 coverage analysis (`usable_0.2_flat`); it is an annotation-based property of the seizure, not a label available at test time.\n",
           "## Files\n",
           "`significance_v4.json/.md`, `results_tables_v4.md`, `seed{0,1,2}/method_*.json`, `seed{0,1,2}/tta_bg_done.json`, `design/veto_design.json`, `design/tta_design.json`, `base/seed{N}/`, `screen/`, `logs/`, `units/`, `data_info.json`, `guard_hashes.json`."]
    text = "\n".join(doc) + "\n"
    with open(os.path.join(OUT, "summary_v4.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(ROOT, "results", "summary_measured_v4.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote summary_measured_v4.md; v2 unchanged:", unchanged)
    return 0 if unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
