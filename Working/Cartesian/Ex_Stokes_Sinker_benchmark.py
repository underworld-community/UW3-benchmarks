"""Run the Stokes sinker benchmark from its previous script path."""

import sys
from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    case_dir = Path(__file__).resolve().parents[2] / "benchmarks" / "stokes_sinker" / "benchmark_scripts"
    sys.path.insert(0, str(case_dir))
    run_path(str(case_dir / "stokes_sinker_model.py"), run_name="__main__")
