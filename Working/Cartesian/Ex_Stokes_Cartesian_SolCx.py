"""Run the SolCx benchmark from its previous script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    benchmark = Path(__file__).resolve().parents[2] / "benchmarks" / "solcx" / "solcx_model.py"
    run_path(str(benchmark), run_name="__main__")
