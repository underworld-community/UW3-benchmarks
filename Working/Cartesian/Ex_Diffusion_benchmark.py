"""Run the transient diffusion benchmark from its original script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "benchmarks" / "diffusion" / "diffusion_model.py"), run_name="__main__")
