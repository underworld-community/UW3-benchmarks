"""Free-slip Fourier solution for the equal-viscosity circular inclusion."""

import numpy as np
from scipy.special import j1


def uniform_viscosity_center_velocity(
    width: float,
    height: float,
    center_from_left_bottom: tuple[float, float],
    radius: float,
    density_contrast: float,
    gravity: float,
    viscosity: float,
    modes: int = 512,
) -> float:
    """Return the signed vertical velocity at the center of the dense disk."""
    x_center, y_center = center_from_left_bottom
    k = np.pi * np.arange(1, modes + 1)[:, None] / width
    ell = np.pi * np.arange(1, modes + 1)[None, :] / height
    wavenumber_sq = k**2 + ell**2
    wavenumber = np.sqrt(wavenumber_sq)
    basis_product = np.cos(k * x_center) * np.sin(ell * y_center)
    disk_integral = 2.0 * np.pi * radius * j1(radius * wavenumber) / wavenumber

    # Curling Stokes gives Delta^2 psi = partial_x(f_y) / viscosity.
    # The Fourier coefficient of the disk load is its cosine-sine moment;
    # partial_x(f_y) and u_y = -partial_x(psi) contribute one k each.
    series = k**2 * disk_integral * basis_product**2 / wavenumber_sq**2
    coefficient = -4.0 * density_contrast * gravity / (width * height * viscosity)
    return float(coefficient * series.sum())
