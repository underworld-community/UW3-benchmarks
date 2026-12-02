"""Check the initial neck geometry and symmetry after one timestep."""

from pathlib import Path
from runpy import run_path

import pytest

pytestmark = pytest.mark.level_3


MODEL = Path(__file__).resolve().parents[2] / "benchmark_scripts" / "slab_model.py"
run_slab = run_path(str(MODEL))["run_slab"]


def test_linear_slab_initial_width_and_first_step_symmetry():
    initial, advanced = run_slab(steps=1)

    # Tracers start on the two edges of the 80 km slab. The geometry
    # and side boundaries are mirror images about x = 500 km.
    assert initial["neck_width_km"] == pytest.approx(80.0, abs=1e-9)
    assert advanced["midpoint_x_km"] == pytest.approx(500.0, abs=0.05)
    assert advanced["left_tracer_count"] == advanced["right_tracer_count"] == 20
    assert advanced["time_myr"] > 0
    assert 0 < advanced["neck_width_km"] < initial["neck_width_km"]
    assert advanced["mean_tracer_y_km"] < initial["mean_tracer_y_km"]
