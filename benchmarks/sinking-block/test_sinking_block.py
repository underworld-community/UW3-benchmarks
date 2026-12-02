"""Verify both sinking-block configurations against the Fourier solution."""

import pytest

from sinking_block_model import solve


@pytest.mark.parametrize(("variant", "resolution"), [("legacy", 10), ("aspect", 8)])
def test_sinking_block_center_velocity(variant, resolution, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = solve(variant, resolution)

    assert result.center_velocity_m_s < 0, result
    assert result.relative_error < 0.002, result
