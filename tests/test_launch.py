"""Launching and site ownership: no network, no cluster; external commands are recorded.

    pip install -e . pytest && pytest tests/test_launch.py
"""

import subprocess

import pytest

import petinterp.jobs as jobs
import petinterp.launch as L
import petinterp.runtime as rt

SETTINGS = {"mn5": {"login": "mn5", "transfer": "mn5-transfer", "account": "acc", "qos": "q", "debug_qos": "dbg",
                    "time": "12:00:00", "base": "/b", "scratch": "/s", "modules": "", "python": "python3",
                    "drive_remote": "gdrive:", "cluster_remote": "mn5:"}}


@pytest.fixture
def calls(monkeypatch):
    """Replaces L.sh: records each command and answers from `reply` (first matching substring)."""
    log, reply = [], {}

    def sh(cmd, **kw):
        line = " ".join(map(str, cmd))
        log.append(line)
        code, out = next((v for k, v in reply.items() if k in line), (0, ""))
        return subprocess.CompletedProcess(cmd, code, out, "")

    monkeypatch.setattr(L, "sh", sh)
    monkeypatch.setattr(L, "settings", lambda: SETTINGS)
    monkeypatch.setattr(L, "commit", lambda: "c0ffee00")
    return log, reply


def test_claim_keeps_a_run_on_one_site(tmp_path, monkeypatch):
    monkeypatch.setenv("PETINTERP_SITE", "mn5")
    rt.claim(tmp_path)
    rt.claim(tmp_path)  # resuming on the same site
    monkeypatch.setenv("PETINTERP_SITE", "colab")
    with pytest.raises(RuntimeError, match="being trained on mn5"):
        rt.claim(tmp_path)
    monkeypatch.setenv("PETINTERP_TAKEOVER", "1")
    rt.claim(tmp_path)
    assert (tmp_path / "site.txt").read_text() == "colab\n"


def test_submit_claims_on_drive_before_the_job(calls):
    log, reply = calls
    reply["lsf"] = (3, "")  # no such run on Drive yet
    assert L.main(["mn5", "submit", "p5_unet_ctfm_native_k4", "--debug"]) == 0
    text = "\n".join(log)
    for rel in ("data/processed/v1", "data/degraded/v1", "data/ct_native/v1"):
        assert f"--immutable gdrive:{rel} mn5:/b/PETInterp/{rel}" in text
    assert text.index("rcat gdrive:runs/p5_unet_ctfm_native_k4/site.txt") < text.index("sbatch")
    assert "--qos=dbg --time=02:00:00" in text


@pytest.mark.parametrize("reply", [
    {"squeue": (0, "p4_unet_k4 17 RUNNING 1:00 node\n")},           # already queued
    {"lsf": (0, "site.txt\n"), "cat": (0, "colab\n")},              # Colab trains it
    {"squeue": (0, ""), "lsf": (0, "checkpoints/last.pt\n")},       # a run from before site.txt
    {"squeue": (0, ""), "lsf": (1, "")},                            # Drive unreadable is not "no run"
])
def test_submit_refuses(calls, reply):
    log, answers = calls
    answers.update(reply)
    assert L.main(["mn5", "submit", "p4_unet_k4"]) == 1
    assert not any("sbatch" in c or "rcat" in c for c in log)


def test_pull_skips_a_run_that_moved_to_colab(calls):
    log, reply = calls
    reply.update({"lsf": (0, "site.txt\n"), "cat": (0, "colab\n")})
    assert L.main(["mn5", "pull", "p4_unet_k4"]) == 0
    assert not any("rclone copy" in c for c in log)


def test_data_jobs_and_unfilled_settings_are_refused(calls, monkeypatch):
    assert L.main(["mn5", "submit", "p2_degrade_v1"]) == 1
    monkeypatch.setattr(L, "settings", lambda: {**SETTINGS, "mn5_todo": True})
    assert L.main(["mn5", "status"]) == 1


def test_weights_are_the_pinned_ones():
    w = L.weights()
    assert {r for r, _ in w} == {"kaiko-ai/coralbay", "project-lighter/ct_fm_feature_extractor"}
    assert all(len(rev) == 40 for _, rev in w)


def test_unfinished_training_is_not_evaluated(tmp_path, monkeypatch):
    train = pytest.importorskip("petinterp.train")
    import petinterp.evaluation.run as E
    seen = []
    monkeypatch.setenv("PETINTERP_ROOT", str(tmp_path))
    monkeypatch.setattr(E, "evaluate", lambda run, subset, ct: seen.append((run.cfg["exp_id"], subset, ct)))
    monkeypatch.setattr(train, "train", lambda run: [{}] * 3)
    jobs.main(["p4_unet_k4"])
    assert seen == []
    monkeypatch.setattr(train, "train", lambda run: [{}] * run.cfg["train"]["epochs"])
    jobs.main(["p4_unet_k4", "p3_cubic_k2"])
    assert seen == [(e, s, "real") for e in ("p4_unet_k4", "p3_cubic_k2") for s in ("val", "test")]


def test_evaluate_only_never_trains_and_skips_unfinished_runs(tmp_path, monkeypatch):
    import petinterp.evaluation.run as E
    seen = []
    monkeypatch.setenv("PETINTERP_ROOT", str(tmp_path))
    monkeypatch.setattr(E, "evaluate", lambda run, subset, ct: seen.append((subset, ct)))
    argv = ["--evaluate", "--subset", "val", "--ct", "air", "--ct", "shift", "p4_unet_k4"]
    jobs.main(argv)                               # no train_history.json: not trained
    h = tmp_path / "runs/p4_unet_k4/train_history.json"
    h.write_text("[{}, {}]")
    jobs.main(argv)                               # 2 of 50 epochs
    assert seen == []
    h.write_text("[" + ", ".join(["{}"] * 50) + "]")
    jobs.main(argv)
    assert seen == [("val", "air"), ("val", "shift")]


def test_pull_brings_every_score_file_into_results(calls):
    log, reply = calls
    reply.update({"lsf -R --files-only gdrive": (0, "site.txt\n"), "cat": (0, "mn5\n"), "lsf": (
        0, "metrics.json\nmetrics_val.json\nmetrics_before_rescore.json\nper_patient_val/a.json\n")})
    assert L.main(["mn5", "pull", "p4_unet_k4"]) == 0
    got = [c.split("/")[-1].split()[0] if "results" not in c else c for c in log if "results" in c]
    assert len(got) == 2 and "metrics.json" in got[0] and "metrics_val.json" in got[1]


def test_python_module_does_not_leak_into_the_venv(calls, monkeypatch):
    log, reply = calls
    monkeypatch.setattr(L, "settings", lambda: {"mn5": {**SETTINGS["mn5"], "modules": "mkl python/3.12"}})
    assert L.main(["mn5", "check"]) == 0
    assert "module load mkl python/3.12 && unset PYTHONPATH PYTHONHOME && python3" in "\n".join(log)
