"""Compatibility launcher for the former Darcy case directory."""

from pathlib import Path
from runpy import run_path


_script = Path(__file__).resolve().parents[1] / "darcy_1d" / "plot_darcy_1d.py"
_original = run_path(str(_script))
main = _original["main"]
plot_profile = _original["plot_profile"]


if __name__ == "__main__":
    main()
