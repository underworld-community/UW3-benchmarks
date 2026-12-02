from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3

MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "annulus_free_slip.py"
model = run_path(str(MODEL))
solve = model["solve"]


def test_penalty_keeps_outer_flow_mostly_tangential():
    (row,) = solve(cell_size=0.2, rayleigh=1000.0)
    assert row["bulk_speed_rms"] > 0.05
    tangential = row["outer_tangential_speed_rms"]
    radial = row["outer_radial_speed_rms"]
    assert tangential > 0.01
    assert radial / tangential < 0.15, f"Boundary radial/tangential RMS ratio {radial / tangential:.4g}"
    assert row["inner_speed_rms"] < 1.0e-9
    assert 0 < row["mean_temperature"] < 1


def test_no_slip_variant_has_zero_wall_velocity():
    (row,) = solve(cell_size=0.2, rayleigh=1000.0, boundary="no-slip")
    np.testing.assert_allclose(
        [row["outer_radial_speed_rms"], row["outer_tangential_speed_rms"], row["inner_speed_rms"]],
        0, atol=1.0e-9, rtol=0,
    )
    assert row["bulk_speed_rms"] > 0.05
