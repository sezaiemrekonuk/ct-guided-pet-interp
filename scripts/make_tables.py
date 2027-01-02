"""results/<exp_id>/metrics.json -> paper/tables/<name>.csv and .tex (booktabs). CLAUDE.md rule 2.

    python scripts/make_tables.py main_k2 p3_cubic_k2 p4_unet_noct_k2 p4_unet_k2
    python scripts/make_tables.py stats_k2 p4_unet_noct_k2 p4_unet_noct_k2_s2 vs p4_unet_k2 p4_unet_k2_s2
    python scripts/make_tables.py thickness_k4 mm p4_unet_noct_k4 p5_unet_ctfm_k4

An exp_id reads metrics.json, the test split. exp_id@<tag> reads metrics_<tag>.json instead, in any
of the three forms: p4_unet_k4@val, or p4_unet_k4@val_ct-air for the CT-swap check.

main: one row per (exp_id, variant): global PSNR/SSIM/NRMSE inside the body mask (patient mean ±
SD) and lesion SUVmax bias (mean ± SD, in %) for all lesions, small (<1 mL) and bladder-adjacent
(<2 cm), pooled over lesions. Then the absolute SUVmax error of all and small lesions, where each
patient counts once through the median of its lesions, fixed-range SSIM and false hot volume
(evaluation/metrics.py); "--" where a metrics.json is older than the metric. Rows follow the order
the exp_ids are given in.

mm: the same after measurement consistency, with the patients split by the thickness of the thick
slice in mm, because k times a native spacing of 1.5 to 5 mm is not one problem.

stats (exp_ids split by "vs"): arm a against arm b. Each patient's metric is averaged over the
seeds of its arm, then compared patient-paired with Wilcoxon signed-rank, Bonferroni over
PSNR/SSIM/NRMSE within a variant. One row per (variant, metric). When the metrics.json files
carry per-patient lesion summaries, the lesion SUVmax bias is tested the same way on each
patient's median over its lesions, for all / small / bladder-adjacent lesions, as a separate
Bonferroni family of three. The absolute SUVmax error, |bias| per lesion before the median, is a
third family of three: in the signed bias a lesion that is too bright cancels one that is too dim.
A patient with no lesion in a stratum drops out of that test, and "a better" counts patients where
arm a's bias is closer to zero. Fixed-range SSIM and false hot volume are a family of two, added
when both arms have them, so no older p-value moves.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from petinterp.evaluation.metrics import wilcoxon_paired  # noqa: E402  rule 6: tests live there

LOWER_IS_BETTER = {"nrmse", "false_hot_ml"}
GLOBAL = (("psnr", "PSNR (dB)", 2, 1), ("ssim", "SSIM", 4, 1), ("nrmse", "NRMSE", 4, 1))
GLOBAL_NEW = (("ssim_fixed", "SSIM, fixed range", 4, 1), ("false_hot_ml", "false hot volume (mL)", 1, 1))
ABS = (("all", "SUVmax abs. error, all (%)"), ("small_lt_1ml", "abs. error, <1 mL (%)"))
THICK_MM = ((0, 6), (6, 12), (12, float("inf")))  # bins (lo, hi] of the thick slice
LESION = (("all", "SUVmax bias, all (%)"), ("small_lt_1ml", "small <1 mL (%)"),
          ("bladder_adjacent_lt_2cm", "bladder <2 cm (%)"))
LESION_TEST = {"all": "all lesions", "small_lt_1ml": "<1 mL", "bladder_adjacent_lt_2cm": "bladder <2 cm"}
LESION_METRIC = (("suvmax_bias", "SUVmax bias (%)"), ("suvmax_abs_bias", "SUVmax abs. error (%)"))


def _pm(s: dict, digits: int, scale: float) -> str:
    if not s.get("n"):
        return "--"
    return f"{s['mean'] * scale:.{digits}f} ± {s['sd'] * scale:.{digits}f}"


def _metrics(entry: str) -> dict:
    """exp_id -> its test metrics; exp_id@tag -> metrics_<tag>.json."""
    e, _, tag = entry.partition("@")
    f = REPO / "results" / e / (f"metrics_{tag}.json" if tag else "metrics.json")
    return json.loads(f.read_text(encoding="utf-8"))


def rows(exp_ids: list[str]) -> list[dict]:
    out = []
    for e in exp_ids:
        m = _metrics(e)
        for v in ("raw", "consistency"):
            r = {"exp_id": e, "k": m["k"], "variant": v, "patients": m[v]["n_patients"]}
            r.update({label: _pm(m[v]["global"][key], d, s) for key, label, d, s in GLOBAL})
            r.update({label: _pm(m[v]["lesions"][key]["suvmax_bias"], 1, 100) for key, label in LESION})
            by_patient = m[v].get("lesions_by_patient", {})
            r.update({label: _pm(by_patient.get(key, {}).get("suvmax_abs_bias", {}), 1, 100) for key, label in ABS})
            r.update({label: _pm(m[v]["global"].get(key, {}), d, s) for key, label, d, s in GLOBAL_NEW})
            r["lesions"] = m[v]["lesions"]["all"]["suvmax_bias"]["n"]
            out.append(r)
    return out


def _per_patient(exp_ids: list[str]) -> list[dict]:
    return [_metrics(e)["per_patient"] for e in exp_ids]


def by_thickness(exp_ids: list[str]) -> list[dict]:
    """One row per (exp_id, thickness bin), after measurement consistency."""
    out = []
    for e in exp_ids:
        m = _metrics(e)
        for lo, hi in THICK_MM:
            pp = [p["consistency"] for p in m["per_patient"].values() if lo < round(m["k"] * p["slice_mm"], 3) <= hi]
            if not pp:
                continue
            r = {"exp_id": e, "k": m["k"], "thick slice": f"{lo} to {hi} mm" if hi < float("inf") else f"over {lo} mm",
                 "patients": len(pp)}
            r.update({label: _pm(_mean_sd([p[key] for p in pp]), d, s) for key, label, d, s in GLOBAL + GLOBAL_NEW})
            r.update({label: _pm(_mean_sd([p["lesions"][key]["suvmax_abs_bias"] for p in pp]), 1, 100)
                      for key, label in ABS})
            out.append(r)
    return out


def _mean_sd(x: list) -> dict:
    x = [v for v in x if v is not None]
    return {"n": len(x), "mean": statistics.mean(x), "sd": statistics.stdev(x) if len(x) > 1 else 0.0} if x else {"n": 0}


def _seed_mean(exp_ids: list[str], variant: str, metrics=GLOBAL) -> dict[str, dict]:
    pp = _per_patient(exp_ids)
    return {c: {key: statistics.mean(p[c][variant][key] for p in pp) for key, *_ in metrics} for c in pp[0]}


def _has_new(exp_ids: list[str]) -> bool:
    return all(key in r["raw"] for p in _per_patient(exp_ids) for r in p.values() for key, *_ in GLOBAL_NEW)


def _has_lesions(exp_ids: list[str]) -> bool:
    return all("lesions" in r["raw"] for p in _per_patient(exp_ids) for r in p.values())


def _seed_mean_lesions(exp_ids: list[str], variant: str, metric: str) -> dict[str, dict]:
    """case -> {stratum: seed mean of the patient's median lesion metric, None if no such lesion}."""
    pp = _per_patient(exp_ids)
    out = {}
    for c in pp[0]:
        out[c] = {}
        for key, _ in LESION:
            vals = [p[c][variant]["lesions"][key][metric] for p in pp]
            out[c][key] = None if None in vals else statistics.mean(vals)
    return out


def _lesion_rows(a: list[str], b: list[str], v: str, metric: str, label: str) -> list[dict]:
    la, lb = _seed_mean_lesions(a, v, metric), _seed_mean_lesions(b, v, metric)
    out = []
    for key, _ in LESION:
        cases = [c for c in la if la[c][key] is not None and lb[c][key] is not None]
        if not cases:
            continue  # the val split is small enough to have no such lesion at all
        w = wilcoxon_paired(la, lb, key, n_tests=len(LESION))
        out.append({"a": a[0], "b": b[0], "seeds": f"{len(a)}/{len(b)}", "variant": v,
                    "metric": f"{label}, {LESION_TEST[key]}, patient median",
                    "mean a": f"{100 * statistics.mean(la[c][key] for c in cases):.1f}",
                    "mean b": f"{100 * statistics.mean(lb[c][key] for c in cases):.1f}",
                    "median a-b": f"{100 * w['median_diff']:.2f}",
                    "a better": f"{sum(abs(la[c][key]) < abs(lb[c][key]) for c in cases)}/{w['n']}",
                    "p (Bonferroni)": f"{w['p_bonferroni']:.2g}"})
    return out


def _global_rows(a: list[str], b: list[str], v: str, metrics) -> list[dict]:
    ma, mb = _seed_mean(a, v, metrics), _seed_mean(b, v, metrics)
    out = []
    for key, label, d, _ in metrics:
        w = wilcoxon_paired(ma, mb, key, n_tests=len(metrics))
        n_less = sum(ma[c][key] < mb[c][key] for c in ma)
        out.append({"a": a[0], "b": b[0], "seeds": f"{len(a)}/{len(b)}", "variant": v, "metric": label,
                    "mean a": f"{statistics.mean(r[key] for r in ma.values()):.{d}f}",
                    "mean b": f"{statistics.mean(r[key] for r in mb.values()):.{d}f}",
                    "median a-b": f"{w['median_diff']:.{d + 2}f}",
                    "a better": f"{n_less if key in LOWER_IS_BETTER else w['n_a_greater']}/{w['n']}",
                    "p (Bonferroni)": f"{w['p_bonferroni']:.2g}"})
    return out


def stats(a: list[str], b: list[str]) -> list[dict]:
    out = []
    lesions = _has_lesions(a) and _has_lesions(b)
    if not lesions:
        print("per-patient lesion summaries missing in some metrics.json: lesion tests skipped "
              "(re-run the evaluate notebook to rebuild them)")
    for v in ("raw", "consistency"):
        out += _global_rows(a, b, v, GLOBAL)
        if lesions:
            for metric, label in LESION_METRIC:
                out += _lesion_rows(a, b, v, metric, label)
        if _has_new(a) and _has_new(b):
            out += _global_rows(a, b, v, GLOBAL_NEW)
    return out


def write(name: str, table: list[dict]) -> None:
    d = REPO / "paper" / "tables"
    d.mkdir(parents=True, exist_ok=True)
    cols = list(table[0])
    with open(d / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(table)
    tex = lambda s: str(s).replace("_", r"\_").replace("±", r"$\pm$").replace("%", r"\%").replace("<", r"$<$")  # noqa: E731
    lines = [r"\begin{tabular}{" + "l" * 3 + "r" * (len(cols) - 3) + "}", r"\toprule",
             " & ".join(tex(c) for c in cols) + r" \\", r"\midrule",
             *(" & ".join(tex(r[c]) for c in cols) + r" \\" for r in table), r"\bottomrule", r"\end{tabular}"]
    (d / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[2:]
    if "vs" in args:
        i = args.index("vs")
        write(sys.argv[1], stats(args[:i], args[i + 1:]))
    elif args[:1] == ["mm"]:
        write(sys.argv[1], by_thickness(args[1:]))
    else:
        write(sys.argv[1], rows(args))
