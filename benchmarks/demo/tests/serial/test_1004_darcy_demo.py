"""Verify that the demo produces an analytical comparison figure without a CSV."""

from pathlib import Path
from runpy import run_path
import shutil

import numpy as np
import pytest


pytestmark = pytest.mark.level_2


def test_demo_matches_analytical_pressure_and_generates_figure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")

    demo = Path(__file__).resolve().parents[2]
    isolated_case = tmp_path / "standalone_case"
    for folder in ("benchmark_scripts", "model_inputs", "postprocessing"):
        shutil.copytree(demo / folder, isolated_case / folder, symlinks=True)

    input_path = isolated_case / "model_inputs" / "darcy.toml"
    assert not input_path.is_symlink()
    runner = run_path(str(isolated_case / "benchmark_scripts" / "run_darcy.py"))
    inputs = runner["read_inputs"](input_path)
    figure = tmp_path / "figures" / "darcy.svg"
    profile = runner["run_demo"](inputs, figure)

    np.testing.assert_allclose(profile[:, 1], profile[:, 2], atol=1e-2, rtol=0)
    assert "<svg" in figure.read_text()
    assert not list(tmp_path.rglob("*.csv"))
    assert sorted(figure.parent.iterdir()) == [figure]
