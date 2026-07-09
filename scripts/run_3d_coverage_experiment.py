"""Run a 3D coverage experiment from the command line.

Run from the repository root with:

    python scripts/run_3d_coverage_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Allows the script to run without installing the package first.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr_extended.experiments import run_3d_coverage_experiment


FIELD_SHAPE = (100, 100, 100)
N_SUBJECTS = np.array([20, 50, 100])
THRESHOLD = 2
BOOT_REP = 500
REPEAT = 100
ALPHA = 0.10
SIGNAL_TYPE = "circle"


def main() -> None:
    df = run_3d_coverage_experiment(
        field_shape=FIELD_SHAPE,
        n_subject=N_SUBJECTS,
        threshold=THRESHOLD,
        boot_rep=BOOT_REP,
        signal_type=SIGNAL_TYPE,
        alpha=ALPHA,
        repeat=REPEAT,
    )

    print(df)

    nominal_coverage = 1 - ALPHA

    plt.figure(figsize=(7, 5))
    plt.axhline(nominal_coverage, linestyle="--", label="Nominal")
    plt.plot(df["n_subject"], df["bowring_coverage"], marker="o", label="Bowring")
    plt.plot(df["n_subject"], df["hausdorff_coverage"], marker="o", label="Hausdorff")
    plt.xlabel("number of subjects")
    plt.ylabel("empirical coverage")
    plt.title(f"3D coverage experiment, alpha = {ALPHA}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_dir = ROOT / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "3d_coverage_experiment.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
