"""Command-line options for the two-layer Darcy benchmark."""

import argparse
import math
from pathlib import Path


def parse_options(params, figure_path, *, legacy=False):
    """Apply CLI overrides and return the CSV and figure paths."""
    parser = argparse.ArgumentParser(
        description="Verify steady two-layer Darcy flow.", argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--resolution", dest="uw_resolution", type=int, metavar="RESOLUTION")
    parser.add_argument("--mesh", dest="uw_mesh", choices=("simplex", "quad"))
    parser.add_argument(
        "--permeability", dest="uw_permeability", choices=("piecewise", "swarm"),
    )
    parser.add_argument("--gravity", dest="uw_gravity", type=float, metavar="GRAVITY")
    parser.add_argument("--show-plot", dest="uw_show_plot", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("darcy-profile.csv") if legacy else None,
        help="Optional CSV export of the centerline profile",
    )
    parser.add_argument("--figure", type=Path, default=None if legacy else figure_path)
    # uw.Params reads PETSc-style flags directly from the command line.
    args, petsc_args = parser.parse_known_args()
    unknown_options = [option for option in petsc_args if option.startswith("--")]
    if unknown_options:
        parser.error(f"unrecognized arguments: {' '.join(unknown_options)}")
    overrides = vars(args)
    csv_path = overrides.pop("output")
    figure_path = overrides.pop("figure")
    for name, value in overrides.items():
        setattr(params, name, value)
    if params.uw_resolution < 4:
        parser.error("--resolution must be at least 4")
    if not math.isfinite(params.uw_gravity):
        parser.error("--gravity must be finite")
    if params.uw_mesh not in ("simplex", "quad"):
        parser.error("mesh must be simplex or quad")
    if params.uw_permeability not in ("piecewise", "swarm"):
        parser.error("permeability must be piecewise or swarm")
    return csv_path, figure_path
