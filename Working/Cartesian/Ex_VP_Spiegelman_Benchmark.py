"""Run the migrated Spiegelman notch benchmark from its legacy entry point."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    script = root / "benchmarks" / "spiegelman_notch" / "benchmark_scripts" / "notch_model.py"
    run_path(str(script), run_name="__main__")
