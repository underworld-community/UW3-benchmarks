"""Run the hot-pipe benchmark from its original script path."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "benchmarks" / "hot_pipe" / "benchmark_scripts" / "hot_pipe.py"), run_name="__main__")
