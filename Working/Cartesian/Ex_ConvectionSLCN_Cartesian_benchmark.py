"""Run the Blankenbach case from its original script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(
        str(root / "benchmarks" / "blankenbach_convection" / "benchmark_scripts" / "blankenbach_model.py"),
        run_name="__main__",
    )
