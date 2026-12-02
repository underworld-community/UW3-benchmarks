"""Run the SolCx benchmark from its previous script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    model = root / "benchmarks" / "solcx" / "benchmark_scripts" / "solcx_model.py"
    run_path(str(model), init_globals={"legacy": True}, run_name="__main__")
