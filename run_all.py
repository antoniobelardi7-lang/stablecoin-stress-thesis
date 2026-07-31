"""
run_all.py — Runs the full thesis pipeline in order.

Usage:  python run_all.py            (runs every step)
        python run_all.py --from 01  (skips the data download)
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    "00_download_data.py",
    "01_preprocessing.py",
    "02_eda.py",
    "03_task_A_whitebox.py",
    "04_task_A_blackbox.py",
    "05_task_B_volatility.py",
    "06_task_C_classification.py",
    "07_comparison_forecast.py",
    "08_interpretation.py",
    "09_extra_descriptives.py",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", default="00",
                        help="first step to run, e.g. --from 01")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    steps = [s for s in STEPS if s[:2] >= args.start and (here / s).exists()]

    t0 = time.time()
    for step in steps:
        print(f"\n{'#' * 70}\n# RUNNING {step}\n{'#' * 70}")
        result = subprocess.run([sys.executable, str(here / step)], cwd=here)
        if result.returncode != 0:
            print(f"\nSTOPPED: {step} exited with code {result.returncode}")
            sys.exit(result.returncode)

    print(f"\nAll steps completed in {time.time() - t0:.0f}s ✓")


if __name__ == "__main__":
    main()
