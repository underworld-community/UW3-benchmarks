"""Fourier reference for a uniform-viscosity box with a dense square inclusion."""

import numpy as np


def center_velocity(
    box_size_m: float,
    block_size_m: float,
    center_m: tuple[float, float],
    density_contrast: float,
    gravity: float,
    viscosity: float,
    modes: int = 1024,
) -> float:
    """Return the signed vertical center velocity in m/s for free-slip walls."""
    center_x, center_y = np.asarray(center_m) / box_size_m
    half_width = block_size_m / (2.0 * box_size_m)
    k = np.pi * np.arange(1, modes + 1)[:, None]
    ell = k.T

    # Fourier coefficients of the horizontal and vertical block indicator.
    block_x = (
        np.sin(k * (center_x + half_width)) - np.sin(k * (center_x - half_width))
    ) / k
    block_y = (
        np.cos(ell * (center_y - half_width)) - np.cos(ell * (center_y + half_width))
    ) / ell

    # For (u_x, u_y) = (d_y psi, -d_x psi), curl of the Stokes equation
    # gives Delta^2 psi = d_x f_y / viscosity. A sine mode of psi has
    # eigenvalue (k^2 + ell^2)^2 and enforces free slip on the unit square.
    vertical_velocity_modes = (
        -4.0 * k**2 * block_x * block_y
        * np.cos(k * center_x) * np.sin(ell * center_y)
        / (k**2 + ell**2)**2
    )
    velocity_scale = density_contrast * gravity * box_size_m**2 / viscosity
    return float(velocity_scale * np.sum(vertical_velocity_modes))
