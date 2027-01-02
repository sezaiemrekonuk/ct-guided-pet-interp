"""Lesion aggregation by patient, and the lesion tests in make_tables, on synthetic data.

    pip install -e . pytest && pytest tests/test_metrics.py
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from petinterp.evaluation import metrics as M

REPO = Path(__file__).resolve().parents[1]


def _lesion(bias, vol=2.0, bladder=50.0, mean_bias=0.0):
    return {"volume_ml": vol, "suvmax_gt": 10.0, "suvmax_pred": 10.0 * (1 + bias),
            "suvmax_bias": bias, "suvmean_bias": mean_bias, "bladder_mm": bladder}


def test_patient_lesions_medians_and_empty_strata():
    les = [_lesion(-0.1), _lesion(-0.3, vol=0.5), _lesion(0.2, bladder=10.0)]
    s = M.patient_lesions(les)
    assert s["all"]["n"] == 3 and s["all"]["suvmax_bias"] == pytest.approx(-0.1)
    assert s["all"]["suvmax_abs_bias"] == pytest.approx(0.2)
    assert s["small_lt_1ml"] == {"n": 1, "suvmax_bias": -0.3, "suvmax_abs_bias": 0.3, "suvmean_bias": 0.0}
    assert s["bladder_adjacent_lt_2cm"]["suvmax_bias"] == pytest.approx(0.2)
    none = M.patient_lesions([_lesion(-0.1)])["small_lt_1ml"]
    assert none["n"] == 0 and none["suvmax_bias"] is None


def test_aggregate_pooled_unchanged_and_by_patient():
    # patient a has many lesions, b one: pooling is carried by a, the patient view is not
    per = {"a": {"psnr": 40.0, "ssim": 0.9, "nrmse": 0.2, "lesions": [_lesion(-0.1)] * 9},
           "b": {"psnr": 42.0, "ssim": 0.95, "nrmse": 0.1, "lesions": [_lesion(-0.5)]}}
    agg = M.aggregate(per)
    assert agg["global"]["psnr"]["mean"] == pytest.approx(41.0)
    pooled = agg["lesions"]["all"]["suvmax_bias"]
    assert pooled["n"] == 10 and pooled["mean"] == pytest.approx(-0.14)      # (9*-0.1 - 0.5) / 10
    by_p = agg["lesions_by_patient"]["all"]["suvmax_bias"]
    assert by_p["n"] == 2 and by_p["mean"] == pytest.approx(-0.3)            # (-0.1 - 0.5) / 2
    assert agg["lesions_by_patient"]["small_lt_1ml"]["suvmax_bias"] == {"n": 0}


def test_evaluate_case_lesions_and_patient_summary():
    gt = np.ones((20, 20, 20), np.float32)
    ttb = np.zeros_like(gt, bool)
    ttb[2:6, 2:6, 2:6] = True                    # 64 voxels x 32 uL = 2.05 mL
    ttb[14:16, 14:16, 14:16] = True              # 8 voxels = 0.26 mL, small
    gt[ttb] = 10.0
    pred = gt.copy()
    pred[2:6, 2:6, 2:6] = 8.0                    # big lesion -20 %
    pred[14:16, 14:16, 14:16] = 5.0              # small lesion -50 %
    body = np.ones_like(gt, bool)
    r = M.evaluate_case(pred, gt, body, ttb, None, (2.0, 4.0, 4.0))
    s = M.patient_lesions(r["lesions"])
    assert s["all"]["n"] == 2 and s["all"]["suvmax_bias"] == pytest.approx(-0.35)
    assert s["small_lt_1ml"]["suvmax_bias"] == pytest.approx(-0.5)
    assert s["bladder_adjacent_lt_2cm"]["n"] == 0  # no bladder mask -> no distance


def test_wilcoxon_skips_patients_without_the_stratum():
    a = {f"p{i}": {"x": -0.1 - 0.01 * i} for i in range(8)} | {"q": {"x": None}}
    b = {f"p{i}": {"x": -0.2 - 0.01 * i} for i in range(8)} | {"q": {"x": -0.3}}
    w = M.wilcoxon_paired(a, b, "x", n_tests=3)
    assert w["n"] == 8 and w["n_a_greater"] == 8
    assert w["p_bonferroni"] == pytest.approx(min(1.0, 3 * w["p"]))


def _make_tables(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_tables", REPO / "scripts" / "make_tables.py")
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    monkeypatch.setattr(mt, "REPO", tmp_path)
    return mt


def _write_run(root, exp_id, shift, with_lesions):
    rng = np.random.default_rng(len(exp_id))
    pp = {}
    for i in range(10):
        les = [_lesion(-0.2 + shift + 0.01 * rng.standard_normal(), vol=0.5 if j == 0 else 3.0,
                       bladder=10.0 if j == 1 else 60.0) for j in range(3)]
        rec = {"psnr": 40.0 + shift * 10 + 0.1 * i, "ssim": 0.99, "nrmse": 0.2 - shift}
        if with_lesions:
            rec["lesions"] = M.patient_lesions(les)
        pp[f"p{i}"] = {"raw": rec, "consistency": rec}
    d = root / "results" / exp_id
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"per_patient": pp}), encoding="utf-8")


def test_stats_adds_lesion_family_without_touching_global_rows(tmp_path, monkeypatch):
    mt = _make_tables(tmp_path, monkeypatch)
    for e, shift in (("a1", 0.1), ("a2", 0.1), ("b1", 0.0)):
        _write_run(tmp_path / "with", e, shift, True)
        _write_run(tmp_path / "without", e, shift, False)

    monkeypatch.setattr(mt, "REPO", tmp_path / "without")
    old = mt.stats(["a1", "a2"], ["b1"])
    monkeypatch.setattr(mt, "REPO", tmp_path / "with")
    new = mt.stats(["a1", "a2"], ["b1"])

    assert len(old) == 2 * 3 and len(new) == 2 * 9
    glob_new = [r for r in new if "patient median" not in r["metric"]]
    assert glob_new == old                       # the global rows and their p-values are unchanged
    les = [r for r in new if r["variant"] == "consistency" and "patient median" in r["metric"]]
    assert [r["metric"] for r in les] == ["SUVmax bias (%), all lesions, patient median",
                                          "SUVmax bias (%), <1 mL, patient median",
                                          "SUVmax bias (%), bladder <2 cm, patient median",
                                          "SUVmax abs. error (%), all lesions, patient median",
                                          "SUVmax abs. error (%), <1 mL, patient median",
                                          "SUVmax abs. error (%), bladder <2 cm, patient median"]
    assert all(r["a better"] == "10/10" for r in les)   # a's bias -0.1 is closer to zero than b's -0.2


def test_abs_error_sees_what_signed_bias_cancels(tmp_path, monkeypatch):
    # arm a: +30 % and -30 % lesions cancel to a signed median of 0; arm b is -5 % throughout
    mt = _make_tables(tmp_path, monkeypatch)
    for e, biases in (("a", (0.3, -0.3)), ("b", (-0.05, -0.05))):
        rec = {"psnr": 40.0, "ssim": 0.99, "nrmse": 0.2}
        pp = {f"p{i}": {v: {**rec, "psnr": 40.0 + i + (e == "a"), "ssim": 0.9 + 0.01 * (e == "a"),
                            "nrmse": 0.2 + 0.01 * (e == "a"),
                            "lesions": M.patient_lesions([_lesion(x, vol=0.5, bladder=10.0) for x in biases])}
                        for v in ("raw", "consistency")} for i in range(8)}
        d = tmp_path / "results" / e
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"per_patient": pp}), encoding="utf-8")
    r = {row["metric"]: row for row in mt.stats(["a"], ["b"]) if row["variant"] == "consistency"}
    signed = r["SUVmax bias (%), all lesions, patient median"]
    absolute = r["SUVmax abs. error (%), all lesions, patient median"]
    assert signed["a better"] == "8/8" and absolute["a better"] == "0/8"
    assert float(absolute["mean a"]) == 30.0 and float(absolute["mean b"]) == 5.0


def test_fixed_range_ssim_ignores_the_hottest_voxel():
    """The same error in the same tissue: a hot bladder far away lifts SSIM, not the fixed-range one."""
    rng = np.random.default_rng(0)
    gt = 1 + rng.random((16, 40, 40)).astype(np.float32)
    pred = gt + 0.3 * rng.standard_normal(gt.shape).astype(np.float32)
    body, none = np.ones_like(gt, bool), np.zeros_like(gt, bool)
    hot, hot_pred = gt.copy(), pred.copy()
    hot[8, 2, 2] = hot_pred[8, 2, 2] = 80.0
    a = M.evaluate_case(pred, gt, body, none, None, (2.0, 4.0, 4.0))
    b = M.evaluate_case(hot_pred, hot, body, none, None, (2.0, 4.0, 4.0))
    assert b["ssim"] - a["ssim"] > 0.3
    assert b["ssim_fixed"] == pytest.approx(a["ssim_fixed"], abs=0.02)


def test_false_hot_counts_only_invented_uptake():
    gt = np.full((10, 10, 10), 2.0, np.float32)
    ttb, body = np.zeros_like(gt, bool), np.ones_like(gt, bool)
    body[:, 0], ttb[0] = False, True
    pred = gt.copy()
    pred[0] = 9.0              # inside a known lesion: the lesion metrics' business
    pred[:, 0] = 9.0           # outside the body
    pred[5, 5, :4] = 4.0       # invented: 4 voxels
    pred[6, 5, :4] = 2.9       # +45 %, but below SUV 3
    gt[7, 5, :4], pred[7, 5, :4] = 10.0, 12.0  # hot already, +20 %
    assert M.false_hot_ml(pred, gt, body, ttb, (2.0, 5.0, 10.0)) == pytest.approx(0.4)


def _write_scores(root, exp_id, name, ssim_fixed, k=4, mm=(1.5, 2.0, 2.0, 3.0, 3.0, 3.0, 5.0, 5.0)):
    pp = {}
    for i, z in enumerate(mm):
        rec = {"psnr": 40.0 + i, "ssim": 0.99, "nrmse": 0.2, "ssim_fixed": ssim_fixed + 0.001 * i,
               "false_hot_ml": 10 * (1 - ssim_fixed), "lesions": M.patient_lesions([_lesion(-0.2)])}
        pp[f"p{i}"] = {"slice_mm": z, "raw": rec, "consistency": rec}
    d = root / "results" / exp_id
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps({"k": k, "per_patient": pp}), encoding="utf-8")


def test_stats_reads_val_and_keeps_the_new_metrics_in_their_own_family(tmp_path, monkeypatch):
    mt = _make_tables(tmp_path, monkeypatch)
    _write_scores(tmp_path, "a", "metrics_val.json", 0.95)
    _write_scores(tmp_path, "a", "metrics_val_ct-air.json", 0.90)
    _write_scores(tmp_path, "a", "metrics.json", 0.50)
    r = {row["metric"]: row for row in mt.stats(["a@val"], ["a@val_ct-air"]) if row["variant"] == "raw"}
    new = r["SSIM, fixed range"], r["false hot volume (mL)"]
    assert [x["a better"] for x in new] == ["8/8", "8/8"]         # higher SSIM, lower false volume
    assert new[0]["mean a"] == "0.9535" and new[0]["p (Bonferroni)"] == "0.016"  # 2 tests, not 5


def test_thickness_table_bins_by_millimetres(tmp_path, monkeypatch):
    mt = _make_tables(tmp_path, monkeypatch)
    _write_scores(tmp_path, "a", "metrics.json", 0.95)            # k = 4: 6, 8, 8, 12 x3, 20 x2 mm
    t = mt.by_thickness(["a"])
    assert [(r["thick slice"], r["patients"]) for r in t] == [("0 to 6 mm", 1), ("6 to 12 mm", 5), ("over 12 mm", 2)]
    assert t[0]["PSNR (dB)"] == "40.00 ± 0.00" and t[2]["PSNR (dB)"] == "46.50 ± 0.71"
