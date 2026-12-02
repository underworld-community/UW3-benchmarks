"""Run the plotter from its original command-line path."""

from pathlib import Path
from runpy import run_path


_script = Path(__file__).resolve().parent / "postprocessing" / "plot_darcy_1d.py"
_plotter = run_path(str(_script))
main = _plotter["main"]
plot_profile = _plotter["plot_profile"]


if __name__ == "__main__":
    main()
