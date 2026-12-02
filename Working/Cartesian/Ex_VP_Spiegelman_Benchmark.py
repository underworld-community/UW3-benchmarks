"""Run the migrated Spiegelman notch benchmark from its legacy entry point."""

from pathlib import Path
from runpy import run_module
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "benchmarks" / "spiegelman-notch"))
    run_module("notch_model", run_name="__main__")
