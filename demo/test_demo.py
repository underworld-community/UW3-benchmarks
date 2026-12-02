"""Exercise the demo entry points using a temporary output directory."""

from pathlib import Path
import subprocess
import sys

import numpy as np


def test_demo_writes_a_pressure_profile_and_figure(tmp_path):
    demo = Path(__file__).resolve().parent
    profile = tmp_path / "profile.csv"
    figure = tmp_path / "profile.svg"
    subprocess.run(
        [sys.executable, str(demo / "model.py"), "--output", str(profile)],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(demo / "plot.py"), str(profile), "--output", str(figure)],
        cwd=tmp_path,
        check=True,
    )
    data = np.genfromtxt(profile, delimiter=",", names=True)
    np.testing.assert_allclose(data["pressure"], data["exact_pressure"], atol=1e-2, rtol=0)
    assert "<svg" in figure.read_text()
