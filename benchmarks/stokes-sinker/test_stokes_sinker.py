"""Verify settling speed and symmetry for the bounded Stokes sinker."""

def test_equal_viscosity_sinking_speed(tmp_path, monkeypatch):
    from stokes_sinker_model import solve

    monkeypatch.chdir(tmp_path)
    result, = solve("equal-viscosity", 24)
    relative_error = abs(result.uy - result.uy_reference) / abs(result.uy_reference)
    assert relative_error < 0.03, (result, relative_error)


def test_legacy_sinker_preserves_centerline_symmetry(tmp_path, monkeypatch):
    from stokes_sinker_model import solve

    monkeypatch.chdir(tmp_path)
    result, = solve("legacy", 24)
    assert result.uy < 0 and result.y_after < result.y, result
    assert abs(result.ux) < 0.001 * abs(result.uy), result
    assert abs(result.x_after) < 1e-4, result
