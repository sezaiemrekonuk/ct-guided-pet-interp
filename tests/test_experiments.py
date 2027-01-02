"""petinterp.experiments: the EXPERIMENTS.md generator.

    pip install -e . pytest && pytest tests/test_experiments.py
"""

import json

from petinterp.experiments import collect, config_hash, purpose, render

CFG = ("# 2.5D U-Net with CT. One thick slice in, its k thin slices out.\n"
       "# Compare against the no-CT arm.\n"
       "exp_id: p4_unet_k4\nk: 4\nmodel:\n  name: unet25d\n")


def _repo(tmp_path, metrics_hash=None):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "p4_unet_k4.yaml").write_text(CFG, encoding="utf-8")
    (tmp_path / "configs" / "p4_unet_noct_k4.yaml").write_text(
        CFG.replace("exp_id: p4_unet_k4", "exp_id: p4_unet_noct_k4"), encoding="utf-8")
    (tmp_path / "configs" / "p2_degrade_v1.yaml").write_text("# Frozen thick slices.\nk: [2, 3]\n",
                                                             encoding="utf-8")
    (tmp_path / "docs" / "phases" / "phase-4-unet").mkdir(parents=True)
    if metrics_hash is not None:
        r = tmp_path / "results" / "p4_unet_k4"
        r.mkdir(parents=True)
        v = {"global": {"psnr": {"mean": 47.865}},
             "lesions": {"all": {"suvmax_bias": {"mean": -0.1383}}}}
        r.joinpath("metrics.json").write_text(json.dumps(
            {"exp_id": "p4_unet_k4", "config_hash": metrics_hash, "raw": v, "consistency": v}))
    return tmp_path


def test_purpose_is_first_sentence_of_header():
    assert purpose(CFG) == "2.5D U-Net with CT."
    assert purpose("# Frozen CoralBay (Gatopoulos et al. 2026) as the CT branch. More.\n") == \
        "Frozen CoralBay (Gatopoulos et al. 2026) as the CT branch."
    assert purpose("exp_id: x\n") == ""


def test_status_and_headline_numbers(tmp_path):
    exps = {e.exp_id: e for e in collect(_repo(tmp_path, metrics_hash=config_hash(CFG)))}
    assert exps["p4_unet_k4"].status == "done"
    assert (exps["p4_unet_k4"].psnr, exps["p4_unet_k4"].suvmax_bias) == ("47.87", "-13.8")
    assert exps["p4_unet_noct_k4"].status == "no results"
    assert exps["p2_degrade_v1"].status == "data job"


def test_changed_config_marks_results_stale(tmp_path):
    exps = {e.exp_id: e for e in collect(_repo(tmp_path, metrics_hash="0000000000000000"))}
    assert exps["p4_unet_k4"].status == "done, stale"


def test_render_groups_by_phase(tmp_path):
    repo = _repo(tmp_path, metrics_hash=config_hash(CFG))
    md = render(collect(repo), repo)
    assert "## Phase 4 — unet" in md and "## Phase 2" in md
    assert "[`p4_unet_k4`](configs/p4_unet_k4.yaml)" in md
    assert "**3 configs** — 1 data job, 1 done, 1 no results." in md


def test_uncommitted_config_belongs_to_current_user(tmp_path):
    import datetime as dt
    import subprocess
    repo = _repo(tmp_path)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "someone"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "s@x.org"], check=True)
    (repo / ".mailmap").write_text("Some One <s@x.org>\n", encoding="utf-8")
    e = {x.exp_id: x for x in collect(repo)}["p4_unet_k4"]
    assert (e.owner, e.added) == ("Some One", dt.date.today().isoformat())


def test_validation_scores_alone_are_not_done(tmp_path):
    repo = _repo(tmp_path)
    d = repo / "results" / "p4_unet_k4"
    d.mkdir(parents=True)
    (d / "metrics_val.json").write_text("{}")
    exps = {e.exp_id: e for e in collect(repo)}
    assert (exps["p4_unet_k4"].status, exps["p4_unet_k4"].psnr) == ("val only", "–")
