import numpy as np
import pytest

from scripts.e45_summary import compare, load_task


def test_failed_episodes_do_not_earn_cost_savings():
    # One exclusive win, one exclusive loss, one joint success, one timeout.
    x = np.zeros((4, 9))
    y = np.zeros((4, 9))
    x[:, 0] = [1, 0, 1, 0]
    y[:, 0] = [0, 1, 1, 0]
    x[:, 1] = [0, 1, 0, 0]
    x[:, 3] = [10, 0, 3, 0]
    y[:, 3] = [0, 100, 4, 0]
    result = compare(x, y)
    assert result["wins"] == result["losses"] == result["common"] == 1
    assert result["cost_pct"] == -25
    assert result["timeout"] == result["violation"] == 1
    x[:, 0] = 0
    assert compare(x, y)["cost_pct"] is None


def test_missing_control_rows_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.e45_summary.ROOT", tmp_path)
    folder = tmp_path / "docking"
    folder.mkdir()
    (folder / "eval_0.csv").write_text("task,seed,tier,arm\n")
    with pytest.raises(ValueError):
        load_task("docking")


def test_busy_display_does_not_stop_training(monkeypatch, tmp_path):
    from scripts import e45_refine
    def locked(*args):
        raise PermissionError("display temporarily locked")
    monkeypatch.setattr(e45_refine.os, "replace", locked)
    monkeypatch.setattr(e45_refine.time, "sleep", lambda delay: None)
    assert e45_refine.publish(tmp_path / "tmp", tmp_path / "live") is False


def test_missing_scenes_rejected():
    from scripts.e45_cycle import block
    with pytest.raises(ValueError, match="incomplete cohort"):
        block([], "T0", "bc_only", 11, 733, "unknown")
