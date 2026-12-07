"""
analyses_v5.py - v5 analyses on top of the v4 pipeline (imported by run_v5.py, which patches run_v4.P so that
v4 design/cache/screen files are read from results/official_v4 and everything else lives in results/official_v5).

 build_packs      per seed and method: validation/test alarm scores and (veto-shifted) window starts, exactly the
                  scoring path of run_v4.unit_U7 / score_veto_method
 event_counts     SzCORE-style event counts at a validation-chosen threshold (alarm = event; 30 s before onset and
                  60 s after offset tolerance, 5 min refractory as in v4), per patient and per seizure
 seizure types    eventType from the cache events.tsv files joined on (run, onset)
 summaries        aggregate per-seed JSON into tables (types, delay, look-ahead sensitivity)
No numbers are typed here; everything is computed from the result files.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

import run_v4 as r4

METHODS = ["base", "fixed_late_fusion", "tta_only", "veto_only", "veto_no_sqi_gate", "combined", "fixed_late_fusion_veto"]
TYPE_ORDER = ["focal_aware", "focal_impaired_awareness", "focal_to_bilateral_tonic_clonic",
              "focal_unknown_awareness", "other"]


def type_group(et: str) -> str:
    et = str(et).lower()
    if et.startswith("sz_foc_a_") or et == "sz_foc_a":
        return "focal_aware"
    if et.startswith("sz_foc_ia"):
        return "focal_impaired_awareness"
    if "f2b" in et:
        return "focal_to_bilateral_tonic_clonic"
    if et.startswith("sz_foc_ua"):
        return "focal_unknown_awareness"
    return "other"


def build_packs(seed: int, c: dict, g: dict, vin_val, vin_test) -> dict:
    import coupling_veto
    import main as pipeline
    cfg, v = c["cfg"], c["cfg"]["veto"]
    fz_o, fz_f = r4.load_frozen(seed, "ours"), r4.load_frozen(seed, "fixed_late_fusion")
    tb = pipeline._pickle_load(r4.P(f"seed{seed}", "tta_bg_logits.pkl"))
    cal = lambda fz: r4.calibrated_scores(fz["lg_val"], fz["sd_val"], fz["lg_test"], fz["sd_test"], c["val_idx"], cfg)
    cal_o, cal_f = cal(fz_o), cal(fz_f)
    vs = [ix.starts for ix in c["val_idx"]]
    ts = [ix.starts for ix in c["test_idx"]]

    def plain(cl):
        return {"val": cl["val"], "test": cl["test"], "vstarts": vs, "tstarts": ts, "H": 0}

    def vet(cl, sqi):
        av, sv, _ = coupling_veto.veto_scores(cl["val"], vin_val, g, v, c["prior"], sqi)
        at, st, _ = coupling_veto.veto_scores(cl["test"], vin_test, g, v, c["prior"], sqi)
        return {"val": av, "test": at, "vstarts": sv, "tstarts": st, "H": g["horizon_s"]}

    packs = {"base": plain(cal_o), "fixed_late_fusion": plain(cal_f), "veto_only": vet(cal_o, True),
             "veto_no_sqi_gate": vet(cal_o, False), "fixed_late_fusion_veto": vet(cal_f, True)}
    if tb is not None:
        fz_t = {"lg_val": r4.sm_list(tb["val"]), "sd_val": fz_o["sd_val"], "lg_test": r4.sm_list(tb["test"]),
                "sd_test": fz_o["sd_test"]}
        cal_t = cal(fz_t)
        packs["tta_only"] = plain(cal_t)
        packs["combined"] = vet(cal_t, True)
    return packs


def event_counts(test_idx, starts, scores, thr: float, cfg: dict, events_map: dict) -> dict:
    """Counts at a fixed threshold: per patient and per seizure. Alarm hits if inside [onset-pre, offset+post]."""
    from uncertainty_calibration import Stream, generate_alarms, _classify_alarms, stream_nonictal_hours
    a = r4.akw(cfg)
    per, rows = {}, []
    for ix, st, sc in zip(test_idx, starts, scores):
        s = Stream(np.asarray(sc, float), np.asarray(st, float), ix.window_s, list(ix.seizures), ix.duration_s)
        al = generate_alarms(s, thr, a["min_consecutive"], a["refractory_s"])
        n_fp, det, first = _classify_alarms(al, s.seizures, a["pre_s"], a["post_s"])
        d = per.setdefault(ix.pid, {"n_sz": 0, "n_det": 0, "n_alarm": 0, "n_fp": 0, "days": 0.0, "hours_nonictal": 0.0})
        d["n_sz"] += len(s.seizures)
        d["n_det"] += int(det.sum())
        d["n_alarm"] += int(len(al))
        d["n_fp"] += int(n_fp)
        d["days"] += float(ix.duration_s) / 86400.0
        d["hours_nonictal"] += float(stream_nonictal_hours(s))
        t0 = float(ix.meta.get("start_s", 0.0))
        for k, (on, off) in enumerate(s.seizures):
            ab = t0 + float(on)
            et = events_map.get((ix.meta.get("run"), int(round(ab))))
            rows.append({"pid": ix.pid, "run": ix.meta.get("run"), "onset_abs_s": ab, "eventType": et,
                         "type_group": type_group(et) if et else "unknown",
                         "detected": bool(det[k]), "latency_s": (float(first[k] - on) if det[k] else None)})
    tot = {k: sum(p[k] for p in per.values()) for k in ("n_sz", "n_det", "n_alarm", "n_fp", "days", "hours_nonictal")}
    tp_alarm = tot["n_alarm"] - tot["n_fp"]
    sens = tot["n_det"] / tot["n_sz"] if tot["n_sz"] else float("nan")
    prec = tp_alarm / tot["n_alarm"] if tot["n_alarm"] else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
    return {"threshold": float(thr), "pooled": {**tot, "n_tp_alarm": tp_alarm, "sensitivity": sens, "precision": prec,
            "f1": f1, "fp_per_day": tot["n_fp"] / tot["days"] if tot["days"] else float("nan"),
            "fa_per_24h_nonictal": tot["n_fp"] / tot["hours_nonictal"] * 24 if tot["hours_nonictal"] else float("nan")},
            "per_patient": per, "seizures": rows}


def load_events_map(proot: str, runs) -> dict:
    """(run, round(onset_s)) -> eventType from <processed>/<sub>/<run>_events.tsv."""
    out = {}
    for run in sorted(set(runs)):
        p = os.path.join(proot, run.split("_")[0], f"{run}_events.tsv")
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                et = str(row.get("eventType", "")).strip().lower()
                if et and et not in ("bckg", "impd"):
                    out[(run, int(round(float(row["onset"]))))] = et
    return out


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _ms(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, "n": len(x)} if x else None


def summarize_events(ev: dict, seeds: list[int]) -> dict:
    """ev[seed] = events JSON. Mean/SD over seeds of the pooled metrics, per method and budget."""
    out = {}
    for m in METHODS:
        for b in ev[seeds[0]][m]:
            rs = [ev[s][m][b]["pooled"] for s in seeds]
            out.setdefault(m, {})[b] = {k: _ms([r[k] for r in rs]) for k in
                                        ("sensitivity", "precision", "f1", "fp_per_day", "fa_per_24h_nonictal",
                                         "n_alarm", "n_fp", "n_det")}
            out[m][b]["n_sz"] = rs[0]["n_sz"]
            out[m][b]["days"] = rs[0]["days"]
    return out


def summarize_types(ev: dict, seeds: list[int]) -> dict:
    out = {"n_per_type": {}, "methods": {}}
    rows0 = ev[seeds[0]]["base"][next(iter(ev[seeds[0]]["base"]))]["seizures"]
    keys = {(r["run"], int(round(r["onset_abs_s"]))): r["type_group"] for r in rows0}
    out["n_records"] = len(rows0)
    out["n_unique"] = len(keys)
    for t in TYPE_ORDER + ["unknown"]:
        out["n_per_type"][t] = sum(1 for v in keys.values() if v == t)
    out["n_patients_per_type"] = {t: len({r["pid"] for r in rows0 if r["type_group"] == t}) for t in out["n_per_type"]}
    out["event_types_raw"] = {}
    for r in rows0:
        out["event_types_raw"][str(r["eventType"])] = out["event_types_raw"].get(str(r["eventType"]), 0) + 1
    for m in METHODS:
        for b in ev[seeds[0]][m]:
            for t in out["n_per_type"]:
                per_seed = []
                for s in seeds:
                    rs = [r for r in ev[s][m][b]["seizures"] if r["type_group"] == t]
                    if rs:
                        per_seed.append(sum(r["detected"] for r in rs) / len(rs))
                n = out["n_per_type"][t]
                if per_seed:
                    out["methods"].setdefault(m, {}).setdefault(b, {})[t] = {
                        "n_seizures_records": len([r for r in ev[seeds[0]][m][b]["seizures"] if r["type_group"] == t]),
                        "sensitivity_mean": float(np.mean(per_seed)), "sensitivity_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                        "per_seed": per_seed, "descriptive_only": bool(n < 10)}
    return out


def _q(x):
    return {"median": float(np.median(x)), "q1": float(np.percentile(x, 25)), "q3": float(np.percentile(x, 75)), "n": len(x)} if len(x) else None


def summarize_delay(ev: dict, seeds: list[int], H: float) -> dict:
    """Detection delay (first alarm - onset, window end convention, includes the veto look-ahead shift) per method."""
    out = {"H_s": H, "note": "latency = first alarm time - seizure onset (s); alarm time = end of the window, so it "
           "includes the 10 s window length; for veto methods the alarm time is window start + H + window length."}
    pairs = {"veto_only": "base", "fixed_late_fusion_veto": "fixed_late_fusion", "combined": "tta_only"}
    for m in METHODS:
        for b in ev[seeds[0]][m]:
            lat = [r["latency_s"] for s in seeds for r in ev[s][m][b]["seizures"] if r["detected"]]
            seed_med = [float(np.median([r["latency_s"] for r in ev[s][m][b]["seizures"] if r["detected"]]))
                        for s in seeds if any(r["detected"] for r in ev[s][m][b]["seizures"])]
            e = {"pooled_over_seeds": _q(lat), "median_of_seed_medians": _ms(seed_med)}
            if m in pairs:
                ref = pairs[m]
                d = []
                for s in seeds:
                    for ra, rb in zip(ev[s][ref][b]["seizures"], ev[s][m][b]["seizures"]):
                        if ra["detected"] and rb["detected"]:
                            d.append(rb["latency_s"] - ra["latency_s"])
                e["paired_vs_" + ref] = {"both_detected": _q(d)}
                e["veto_latency_minus_H"] = _q([x - H for x in lat]) if lat else None
            out.setdefault(m, {})[b] = e
    return out
