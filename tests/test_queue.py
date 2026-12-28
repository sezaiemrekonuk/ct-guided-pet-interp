"""runtime.queue(): the per-session run queue that replaces the committed CONFIGS list.

    pip install -e . pytest && pytest tests/test_queue.py
"""

import pytest

import petinterp.runtime as rt


def test_queue_accepts_exp_ids_and_paths():
    q = rt.queue("p4_unet_k4, configs/p4_unet_noct_k4.yaml  p4_unet_k4")
    assert q == ["configs/p4_unet_k4.yaml", "configs/p4_unet_noct_k4.yaml"]


def test_queue_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("PETINTERP_CONFIGS", "p3_cubic_k2")
    assert rt.queue("") == ["configs/p3_cubic_k2.yaml"]


def test_queue_field_wins_over_env(monkeypatch):
    monkeypatch.setenv("PETINTERP_CONFIGS", "p3_cubic_k2")
    assert rt.queue("p3_cubic_k3") == ["configs/p3_cubic_k3.yaml"]


def test_queue_rejects_empty_and_unknown(monkeypatch):
    monkeypatch.delenv("PETINTERP_CONFIGS", raising=False)
    with pytest.raises(ValueError):
        rt.queue("  ")
    with pytest.raises(FileNotFoundError, match="configs/p9_nope.yaml"):
        rt.queue("p4_unet_k4, p9_nope")
