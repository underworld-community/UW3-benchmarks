from pathlib import Path
from runpy import run_path
import subprocess
import sys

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


def test_legacy_darcy_launcher_accepts_original_parameters(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    launcher = ROOT / "Working" / "Cartesian" / "Ex_Darcy_1D_benchmark.py"
    result = subprocess.run(
        [
            sys.executable, str(launcher), "--mesh", "quad", "-uw_res", "8",
            "-uw_k1", "2", "-uw_k2", "0.001", "-uw_max_pressure", "0.6",
            "-uw_interface_y", "-0.5",
        ],
        cwd=tmp_path, check=True, capture_output=True, text=True, timeout=180,
    )
    assert "Structured box element resolution 8 8" in result.stdout
    data = np.genfromtxt(tmp_path / "darcy-profile.csv", delimiter=",", names=True)
    expected_flux = 0.6 / (0.5 / 0.001 + 0.5 / 2)
    np.testing.assert_allclose(data["exact_vertical_flux"], expected_flux, rtol=1e-12)
    np.testing.assert_allclose(data["pressure"], data["exact_pressure"], atol=1e-2, rtol=0)
