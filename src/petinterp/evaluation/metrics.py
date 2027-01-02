"""The only metric implementations in the repository (rule 6). All inputs are in SUV.

Global metrics are computed inside the body mask only -- air inflates full-FOV numbers.
PSNR and SSIM use data_range = the patient's ground-truth SUVmax inside the body.
NRMSE = ||pred - gt|| / ||gt|| over body voxels.
That SSIM is close to 1 for everyone: its constants grow with the patient's SUVmax, which is
usually the bladder or a kidney, and swamp the contrast of normal tissue. ssim_fixed is the same
SSIM with data_range = SSIM_FIXED_SUV for every patient, so an error costs the same in each.
false_hot_ml is the volume that looks hot and should not: body voxels outside the TTB with
pred > HOT_SUV and pred > HOT_RATIO * gt. Lesion metrics look only inside known lesions. It counts
blur spilling out of lesions, kidneys and bladder as well as invented spots, so compare models on
it; do not read it as a number of false lesions.
Lesions are the 26-connected components of the TTB mask; each gets SUVmax/SUVmean bias,
volume, and distance to the bladder mask.

Lesion results are aggregated two ways. Pooled over lesions, every lesion counts once, so a
patient with hundreds of lesions dominates and the lesions are not independent. By patient,
each patient's lesions are summarised by their median, and those patient values are what a
patient-paired test compares.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

SMALL_ML = 1.0
BLADDER_MM = 20.0
SSIM_FIXED_SUV = 10.0
HOT_SUV, HOT_RATIO = 3.0, 1.25
GLOBAL_METRICS = ("psnr", "ssim", "nrmse", "ssim_fixed", "false_hot_ml")


def psnr(pred, gt, mask, data_range):
    mse = np.mean((pred[mask] - gt[mask]) ** 2)
    return float(10 * np.log10(data_range ** 2 / mse)) if mse > 0 else float("inf")


def ssim(pred, gt, mask, data_range, sigma=1.5):
    """3D Gaussian-window SSIM (Wang et al. 2004), averaged over the mask."""
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    f = lambda x: ndimage.gaussian_filter(x, sigma)  # noqa: E731
    p, g = pred.astype(np.float64), gt.astype(np.float64)
    mp, mg = f(p), f(g)
    vp, vg, cov = f(p * p) - mp ** 2, f(g * g) - mg ** 2, f(p * g) - mp * mg
    s = ((2 * mp * mg + c1) * (2 * cov + c2)) / ((mp ** 2 + mg ** 2 + c1) * (vp + vg + c2))
    return float(s[mask].mean())


def nrmse(pred, gt, mask):
    return float(np.linalg.norm(pred[mask] - gt[mask]) / np.linalg.norm(gt[mask]))


def false_hot_ml(pred, gt, body, ttb, spacing_zyx):
    hot = body & ~ttb & (pred > HOT_SUV) & (pred > HOT_RATIO * gt)
    return float(hot.sum() * np.prod(spacing_zyx) / 1000.0)


def lesions(pred, gt, ttb, bladder, spacing_zyx):
    lab, n = ndimage.label(ttb, structure=np.ones((3, 3, 3)))
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0
    dist = (ndimage.distance_transform_edt(~bladder, sampling=spacing_zyx)
            if bladder is not None and bladder.any() else None)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        g, p = gt[sl][m], pred[sl][m]
        out.append({
            "volume_ml": float(m.sum() * voxel_ml),
            "suvmax_gt": float(g.max()), "suvmax_pred": float(p.max()),
            "suvmax_bias": float((p.max() - g.max()) / g.max()),
            "suvmean_bias": float((p.mean() - g.mean()) / g.mean()),
            "bladder_mm": float(dist[sl][m].min()) if dist is not None else None,
        })
    return out


LESION_METRICS = ("suvmax_bias", "suvmax_abs_bias", "suvmean_bias")


def lesion_groups(les: list[dict]) -> dict[str, list[dict]]:
    """The reported lesion strata: all, small (<1 mL), bladder-adjacent (<2 cm)."""
    return {
        "all": les,
        "small_lt_1ml": [l for l in les if l["volume_ml"] < SMALL_ML],
        "bladder_adjacent_lt_2cm": [l for l in les if l["bladder_mm"] is not None
                                    and l["bladder_mm"] < BLADDER_MM],
    }


def _lesion_value(l: dict, metric: str) -> float:
    return abs(l["suvmax_bias"]) if metric == "suvmax_abs_bias" else l[metric]


def patient_lesions(les: list[dict]) -> dict[str, dict]:
    """One patient's lesions -> per stratum: lesion count and the median of each lesion metric
    (None when the patient has no lesion in that stratum)."""
    return {name: {"n": len(g), **{m: float(np.median([_lesion_value(l, m) for l in g])) if g else None
                                   for m in LESION_METRICS}}
            for name, g in lesion_groups(les).items()}


def evaluate_case(pred, gt, body, ttb, bladder, spacing_zyx) -> dict:
    body, ttb = body.astype(bool), ttb.astype(bool)
    dr = float(gt[body].max())
    return {
        "psnr": psnr(pred, gt, body, dr),
        "ssim": ssim(pred, gt, body, dr),
        "nrmse": nrmse(pred, gt, body),
        "ssim_fixed": ssim(pred, gt, body, SSIM_FIXED_SUV),
        "false_hot_ml": false_hot_ml(pred, gt, body, ttb, spacing_zyx),
        "lesions": lesions(pred, gt, ttb,
                           None if bladder is None else bladder.astype(bool), spacing_zyx),
    }


def _stats(x):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "median": float(np.median(x))}


def wilcoxon_paired(a: dict[str, dict], b: dict[str, dict], metric: str, n_tests: int = 1) -> dict:
    """Patient-paired Wilcoxon signed-rank of a per-patient metric, a vs b, Bonferroni over n_tests.

    a, b: case -> {metric: value}, e.g. metrics.json per_patient[case]["consistency"]. A case
    whose value is None in either arm (no lesion in that stratum) is left out of the pairing.
    """
    from scipy.stats import wilcoxon
    cases = sorted(c for c in set(a) & set(b) if a[c][metric] is not None and b[c][metric] is not None)
    d = np.array([a[c][metric] - b[c][metric] for c in cases])
    p = float(wilcoxon(d).pvalue)
    return {"n": len(cases), "median_diff": float(np.median(d)), "n_a_greater": int((d > 0).sum()),
            "p": p, "p_bonferroni": min(1.0, p * n_tests)}


def aggregate(per_patient: dict[str, dict]) -> dict:
    """Patient-level means for global metrics; lesion stats per stratum, pooled over lesions
    ("lesions") and over patient medians ("lesions_by_patient")."""
    les = [l for r in per_patient.values() for l in r["lesions"]]
    by_patient = [patient_lesions(r["lesions"]) for r in per_patient.values()]
    return {
        "n_patients": len(per_patient),
        "global": {m: _stats(r.get(m) for r in per_patient.values()) for m in GLOBAL_METRICS},
        "lesions": {name: {m: _stats(_lesion_value(l, m) for l in g) for m in LESION_METRICS}
                    for name, g in lesion_groups(les).items()},
        "lesions_by_patient": {name: {m: _stats(p[name][m] for p in by_patient) for m in LESION_METRICS}
                               for name in lesion_groups([])},
    }
