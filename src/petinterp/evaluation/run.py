"""evaluate(run, subset, ct): predict every case, score it raw and after measurement consistency.

subset: "test" for what the paper reports, "val" for every choice between models or settings. The
val patients also picked each run's best checkpoint, so val scores are a little optimistic, for
every learned model alike.

ct: "real", or a wrong CT that shows whether a trained model uses its CT at all: "air" (none),
"mirror" (left-right flipped) or "shift" (from half a body length away). PET, ground truth and
masks stay as they are. If the scores hardly move, the network ignores the CT.

One JSON per patient under runs/<exp_id>/per_patient_<tag>/ (skipped when present, so the stage
resumes per patient), then the aggregate of both variants: metrics.json for the test split with
the real CT, metrics_<tag>.json for anything else, where <tag> is e.g. val or val_ct-air.
"""

from __future__ import annotations

import json
import shutil

import numpy as np

from petinterp.data import volumes as V
from petinterp.data.degrade import consistency, crop
from petinterp.evaluation.metrics import GLOBAL_METRICS, aggregate, evaluate_case, patient_lesions
from petinterp.models.classical import MODELS
from petinterp.runtime import Run, write_json

VARIANTS = ("raw", "consistency")
SUBSETS = ("val", "test")
CT_MODES = ("real", "air", "mirror", "shift")
REPRODUCES = {"psnr": 0.02, "ssim": 1e-4, "nrmse": 1e-3}  # tolerance for another GPU type's rounding


def swap_ct(ct_hu: np.ndarray | None, mode: str) -> np.ndarray | None:
    """The CT [D,H,W] in HU that replaces the real one; the grid stays the same."""
    if ct_hu is None or mode == "real":
        return ct_hu
    if mode == "air":
        return np.full_like(ct_hu, -1000)
    if mode == "mirror":
        return ct_hu[..., ::-1].copy()
    if mode == "shift":
        return np.roll(ct_hu, len(ct_hu) // 2, axis=0)
    raise ValueError(f"ct must be one of {CT_MODES}, not {mode!r}")


def predict_case(run: Run, case: str, ct: str = "real") -> dict:
    cfg, k = run.cfg, run.cfg["k"]
    proc = run.path(cfg["processed"]) / case
    hr_img = V.read(proc / "pet.nii.gz")
    gt = crop(V.array(hr_img), k)
    lr = V.array(V.read(run.path(cfg["degraded"]) / f"k{k}" / f"{case}.nii.gz"))
    if cfg["model"]["name"] in MODELS:
        raw = MODELS[cfg["model"]["name"]](lr, k)
    else:  # learned model: torch is imported only here, so classical runs need no GPU stack
        from petinterp.data.blocks import read_ct_native
        from petinterp.models.unet25d import predict
        raw = predict(run, lr, swap_ct(crop(V.array(V.read(proc / "ct.nii.gz")), k), ct),
                      swap_ct(read_ct_native(run, case, k), ct))
    preds = {"raw": raw, "consistency": consistency(raw, lr, k)}

    body = crop(V.array(V.read(proc / "body.nii.gz")), k)
    ttb = crop(V.array(V.read(proc / "ttb.nii.gz")), k)
    bladder = crop(V.array(V.read(proc / "organs.nii.gz")), k) == cfg["bladder_label"]
    spacing_zyx = hr_img.GetSpacing()[::-1]
    return {"slice_mm": float(spacing_zyx[0]),
            **{v: evaluate_case(p, gt, body, ttb, bladder, spacing_zyx) for v, p in preds.items()}}


def _check_reproduces(old: dict, new: dict, where: str) -> None:
    """Re-scoring adds metrics; it must not move a number that is already in a table."""
    if old["config_hash"] != new["config_hash"]:
        raise RuntimeError(f"{where} was made from config {old['config_hash']}, this is {new['config_hash']}")
    if set(old["per_patient"]) != set(new["per_patient"]):
        raise RuntimeError(f"{where} covers other patients than this evaluation; it was left as it is")
    off = [f"{c} {v} {m}: {o[v][m]:.5f} -> {new['per_patient'][c][v][m]:.5f}"
           for c, o in old["per_patient"].items() for v in VARIANTS for m, tol in REPRODUCES.items()
           if abs(o[v][m] - new["per_patient"][c][v][m]) > tol]
    if off:
        raise RuntimeError(f"{where} is not reproduced and was left as it is; the new scores are in the "
                           f"per_patient_* folder:\n  " + "\n  ".join(off[:10]))


def evaluate(run: Run, subset: str | None = None, ct: str = "real") -> dict:
    cfg = run.cfg
    subset = subset or cfg.get("subset", "test")
    if subset not in SUBSETS or ct not in CT_MODES:
        raise ValueError(f"subset must be one of {SUBSETS} and ct one of {CT_MODES}, not {subset!r}, {ct!r}")
    if ct != "real" and not cfg["model"].get("use_ct"):
        raise ValueError(f"{cfg['exp_id']} sees no CT, so there is none to swap")
    tag = subset if ct == "real" else f"{subset}_ct-{ct}"
    split = json.loads((run.path(cfg["processed"]) / cfg["split_file"]).read_text(encoding="utf-8"))
    cases = split[subset]
    pp_dir = run.dir / f"per_patient_{tag}"
    pp_dir.mkdir(exist_ok=True)

    per = {}
    for i, case in enumerate(cases, 1):
        f = pp_dir / f"{case}.json"
        if not f.exists():
            write_json(f, predict_case(run, case, ct))
        per[case] = json.loads(f.read_text(encoding="utf-8"))
        r = per[case]["consistency"]
        run.log(f"{tag} [{i}/{len(cases)}] {case} psnr={r['psnr']:.2f} ssim={r['ssim']:.4f} "
                f"nrmse={r['nrmse']:.4f} lesions={len(r['lesions'])}")

    metrics = {
        "exp_id": cfg["exp_id"], "model": cfg["model"]["name"], "k": cfg["k"],
        "subset": subset, "ct": ct, "config_hash": run.cfg_hash,
        **{v: aggregate({c: per[c][v] for c in cases}) for v in VARIANTS},
        "per_patient": {c: {"slice_mm": per[c]["slice_mm"],
                            **{v: {**{m: per[c][v][m] for m in GLOBAL_METRICS},
                                   "lesions": patient_lesions(per[c][v]["lesions"])} for v in VARIANTS}}
                        for c in cases},
    }
    out = run.dir / ("metrics.json" if tag == "test" else f"metrics_{tag}.json")
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        if "per_patient" in old:
            _check_reproduces(old, metrics, f"{cfg['exp_id']}/{out.name}")
        if "ssim_fixed" not in old["raw"]["global"]:  # scored before these metrics existed: keep a copy
            shutil.copy2(out, out.with_name(out.stem + "_before_rescore.json"))
    write_json(out, metrics)
    for v in VARIANTS:
        g, les = metrics[v]["global"], metrics[v]["lesions"]
        run.log(f"{tag} {v:>11}: PSNR {g['psnr']['mean']:.2f}  SSIM {g['ssim']['mean']:.4f}  "
                f"fixed-range SSIM {g['ssim_fixed']['mean']:.4f}  NRMSE {g['nrmse']['mean']:.4f}  "
                f"false hot {g['false_hot_ml']['mean']:.1f} mL  "
                f"SUVmax bias {les['all']['suvmax_bias'].get('mean', np.nan):+.3f} "
                f"(small {les['small_lt_1ml']['suvmax_bias'].get('mean', np.nan):+.3f}, "
                f"bladder {les['bladder_adjacent_lt_2cm']['suvmax_bias'].get('mean', np.nan):+.3f})")
    return metrics
