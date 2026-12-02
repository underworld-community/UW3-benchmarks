"""Run the benchmark from its original command-line path."""

from pathlib import Path
from runpy import run_path


_script = Path(__file__).resolve().parent / "benchmark_scripts" / "darcy_1d.py"
_model = run_path(str(_script))
solve = _model["solve"]


def main():
    _model["main"](legacy=True)


if __name__ == "__main__":
    main()
