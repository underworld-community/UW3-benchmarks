from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytestmark = pytest.mark.level_3


ROOT = Path(__file__).resolve().parents[4]
run_model = run_path(str(ROOT / "tests" / "parallel" / "_mpi_runner.py"))["run_model"]
SCRIPT = "benchmark_scripts/darcy_1d.py"


@pytest.mark.parametrize("permeability", ["piecewise", "swarm"])
def test_two_layer_darcy_pressure_matches_analytical_solution(permeability, tmp_path):
    args = ["--permeability", permeability, "--figure", str(tmp_path / "darcy.svg")]
    data = run_model("darcy_1d", SCRIPT, args, tmp_path, ranks=1)
    np.testing.assert_allclose(data["pressure"], data["exact_pressure"], rtol=0, atol=1e-2)


@pytest.mark.parametrize("gravity", [0.0, 1.0])
def test_two_layer_darcy_flux_matches_analytical_solution(gravity, tmp_path):
    args = ["-uw_mesh", "quad", "-uw_gravity", str(gravity), "--figure", str(tmp_path / "darcy.svg")]
    data = run_model("darcy_1d", SCRIPT, args, tmp_path, ranks=1)
    # The interface is aligned with this mesh. Evaluate away from the walls
    # and the interface to isolate the projected flow in each layer.
    y = data["y"]
    interior = ((y > -0.85) & (y < -0.45)) | ((y > -0.17) & (y < -0.07))
    # The prescribed gravity of 1 reverses the flow under the same pressure drop.
    np.testing.assert_array_equal(np.sign(data["exact_vertical_flux"]), np.sign(0.5 - gravity))
    np.testing.assert_allclose(data["vertical_flux"][interior],
                               data["exact_vertical_flux"][interior], rtol=0.01, atol=0)
