"""Verify both sinking-block configurations against the Fourier solution."""

from pathlib import Path
from runpy import run_path

import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "sinking_block_model.py"


@pytest.mark.parametrize(("variant", "resolution"), [("legacy", 10), ("aspect", 8)])
def test_sinking_block_center_velocity(variant, resolution, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(MODEL.parent))
    solve = run_path(str(MODEL))["solve"]
    result = solve(variant, resolution)

    assert result.center_velocity_m_s < 0, result
    assert result.relative_error < 0.002, result
