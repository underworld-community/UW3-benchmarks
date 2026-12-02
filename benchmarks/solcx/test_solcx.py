"""Regression checks for the SolCx velocity and pressure fields."""

from solcx_model import solve


def test_solcx_velocity_and_pressure_converge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    coarse = solve(8)
    fine = solve(16)

    assert fine.velocity_relative_l2 < 0.002, fine
    assert fine.pressure_relative_l2 < 0.10, fine
    assert fine.velocity_relative_l2 < coarse.velocity_relative_l2, (coarse, fine)
    assert fine.pressure_relative_l2 < coarse.pressure_relative_l2, (coarse, fine)
