#!/usr/bin/env python3
"""Run the v1 single-snapshot vacancy manifold pipeline end-to-end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parent


def run_command(command: list[str]) -> None:
    print("Running:", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ACSF extraction and manifold sampling for one MCMD snapshot.")
    parser.add_argument("--input-data", type=Path, default=WORKSPACE_ROOT / "1_MCMD" / "mc_loop2_final.data")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--num-ni", type=int, default=7)
    parser.add_argument("--num-al", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260604)
    parser.add_argument("--n-pca", type=int, default=25)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    args = parser.parse_args()

    descriptor_script = WORKSPACE_ROOT / "2_Descriptor_extraction" / "vacancy_environment_pipeline.py"
    manifold_script = WORKSPACE_ROOT / "3_Dimensionality_reduction" / "manifold_sampling_pipeline.py"

    run_command(
        [
            sys.executable,
            str(descriptor_script),
            "--input-data",
            str(args.input_data),
            "--num-samples",
            str(args.num_samples),
            "--seed",
            str(args.seed),
        ]
    )
    run_command(
        [
            sys.executable,
            str(manifold_script),
            "--source-data",
            str(args.input_data),
            "--num-ni",
            str(args.num_ni),
            "--num-al",
            str(args.num_al),
            "--seed",
            str(args.seed),
            "--n-pca",
            str(args.n_pca),
            "--n-neighbors",
            str(args.n_neighbors),
            "--min-dist",
            str(args.min_dist),
        ]
    )


if __name__ == "__main__":
    main()
