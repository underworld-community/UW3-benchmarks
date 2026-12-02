"""Open the archived thrust wedge model at its original entry point."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "benchmarks" / "thrust-wedge" / "thrust_wedge.py"), run_name="__main__")
