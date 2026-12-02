"""Run the migrated ISMIP-HOM B port from its previous script path."""

import sys
from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in tuple(map(str, range(6))):
        wavelengths_km = (160, 80, 40, 20, 10, 5)
        sys.argv[1:2] = ["--wavelength-km", str(wavelengths_km[int(sys.argv[1])])]
    case_dir = Path(__file__).resolve().parents[2] / "benchmarks" / "ismip_hom_b" / "benchmark_scripts"
    run_path(str(case_dir / "ismip_hom_b_model.py"), run_name="__main__")
