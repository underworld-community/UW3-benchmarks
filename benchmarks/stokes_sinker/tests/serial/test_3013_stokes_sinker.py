"""Verify settling speed and symmetry for the bounded Stokes sinker."""

from pathlib import Path
from runpy import run_path

import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "stokes_sinker_model.py"


@pytest.fixture
def solve(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(MODEL.parent))
    return run_path(str(MODEL))["solve"]


def test_equal_viscosity_sinking_speed(solve):
    result, = solve("equal-viscosity", 24)
    relative_error = abs(result.uy - result.uy_reference) / abs(result.uy_reference)
    assert relative_error < 0.03, (result, relative_error)


def test_legacy_sinker_preserves_centerline_symmetry(solve):
    result, = solve("legacy", 24)
    assert result.uy < 0 and result.y_after < result.y, result
    assert abs(result.ux) < 0.001 * abs(result.uy), result
    assert abs(result.x_after) < 1e-4, result
