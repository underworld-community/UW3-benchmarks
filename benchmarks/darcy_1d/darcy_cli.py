"""Command-line options for the two-layer Darcy benchmark."""

import argparse
from pathlib import Path

from underworld3 import mpi, options


def configure_outputs(params, *, legacy=False):
    """Apply CLI overrides and return the output and plotter paths."""
    case_dir = Path(__file__).resolve().parent
    default_figure = case_dir / "output/figures/darcy_profile.svg"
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
    parser.add_argument("--figure", type=Path, default=None if legacy else default_figure)
    # uw.Params reads PETSc-style flags directly from the command line.
    args, petsc_args = parser.parse_known_args()
    unknown_options = [option for option in petsc_args if option.startswith("--")]
    if unknown_options:
        parser.error(f"unrecognized arguments: {' '.join(unknown_options)}")
    overrides = vars(args)
    csv_path = overrides.pop("output")
    figure_path = overrides.pop("figure")
    # Preserve the bare PETSc flag alongside explicit true/false values.
    if options.hasName("show_plot") and not options.getString("show_plot", ""):
        overrides.setdefault("uw_show_plot", True)
    if legacy:
        # The original Working launcher accepted these PETSc names.
        for old_name, new_name, read_value in (
            ("res", "resolution", options.getInt),
            ("k1", "k_upper", options.getReal),
            ("k2", "k_lower", options.getReal),
            ("max_pressure", "pressure_drop", options.getReal),
            ("interface_y", "interface", options.getReal),
        ):
            param_name = f"uw_{new_name}"
            if options.hasName(old_name) and not options.hasName(new_name):
                overrides.setdefault(param_name, read_value(old_name, getattr(params, param_name)))
    for name, value in overrides.items():
        setattr(params, name, value)
    if figure_path is not None and mpi.rank == 0:
        figure_path.parent.mkdir(parents=True, exist_ok=True)
    return csv_path, figure_path, case_dir / "postprocessing/plot_darcy_1d.py"
