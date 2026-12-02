"""Run the migrated slab-detachment benchmark from its legacy entry point."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    script = root / "benchmarks" / "slab_detachment" / "benchmark_scripts" / "slab_model.py"
    run_path(str(script), run_name="__main__")
