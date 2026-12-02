"""Verify that the demo produces an analytical comparison figure without a CSV."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


pytestmark = pytest.mark.level_2


def test_demo_matches_analytical_pressure_and_generates_figure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")

    demo = Path(__file__).resolve().parents[2]
    runner = run_path(str(demo / "benchmark_scripts" / "run_darcy.py"))
    inputs = runner["read_inputs"](demo / "model_inputs" / "darcy.toml")
    figure = tmp_path / "figures" / "darcy.svg"
    profile = runner["run_demo"](inputs, figure)

    np.testing.assert_allclose(profile[:, 1], profile[:, 2], atol=1e-2, rtol=0)
    assert "<svg" in figure.read_text()
    assert not list(tmp_path.rglob("*.csv"))
    assert sorted(figure.parent.iterdir()) == [figure]
