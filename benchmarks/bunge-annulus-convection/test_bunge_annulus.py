import numpy as np

from bunge_annulus import conduction_error, simulate


def test_stationary_annulus_temperature_matches_logarithmic_solution():
    error = conduction_error(cell_size=0.2)
    assert error < 20, f"Maximum radial temperature error {error:.4g} K exceeds 20 K"


def test_buoyancy_drives_motion_and_heat_crosses_the_upper_boundary():
    (row,) = simulate(cell_size=0.25, steps=1)
    assert all(np.isfinite(list(row.values())))
    assert row["time_myr"] > 0
    assert row["rms_velocity_cm_per_year"] > 1.0e-3
    assert 1060 < row["mean_temperature_kelvin"] < 3450
    assert row["upper_nusselt"] > 0
