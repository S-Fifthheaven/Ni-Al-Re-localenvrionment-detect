#!/usr/bin/env python3
"""Render Ni-Al-Re MCMD exploration jobs."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, TEMPLATES_DIR
from NiAlRe_vacancy_database.io_utils import write_jsonl
from NiAlRe_vacancy_database.template_render import render_file


def render_mcmd_case(input_data: Path, outdir: Path, temperature: int, steps: int, seed: int) -> dict[str, object]:
    cfg = DEFAULT_CONFIG
    case_id = f"mcmd_T{temperature}K_seed{seed}"
    case_dir = outdir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    input_dst = case_dir / Path(input_data).name
    pot_dst = case_dir / cfg.potential_file.name
    if not input_dst.exists():
        shutil.copy2(input_data, input_dst)
    if not pot_dst.exists():
        shutil.copy2(cfg.potential_file, pot_dst)

    render_file(
        TEMPLATES_DIR / "in.mcmd.template",
        case_dir / "in.mcmd.lammps",
        {
            "TEMP": temperature,
            "STEPS": steps,
            "INPUT_DATA": input_dst.name,
            "POTENTIAL_FILE": pot_dst.name,
            "TIMESTEP_PS": cfg.md.timestep_ps,
            "SEED": seed,
            "SEED12": seed + 12,
            "SEED13": seed + 13,
            "SEED23": seed + 23,
            "THERMO_STRIDE": cfg.md.thermo_stride,
            "DUMP_STRIDE": cfg.md.dump_stride,
            "RESTART_STRIDE": max(steps // 5, 1000),
        },
    )
    render_file(
        TEMPLATES_DIR / "job_lammps.pbs.template",
        case_dir / "job.mcmd.pbs",
        {
            "JOB_NAME": f"MAR_MCMD_{temperature}K",
            "NCPUS": cfg.hpc.unbias_ncpus,
            "WALLTIME": cfg.hpc.walltime_lammps,
            "CONDA_ENV": cfg.hpc.conda_env_lammps,
            "LAMMPS_BIN": cfg.hpc.lammps_bin,
            "LAMMPS_IN": "in.mcmd.lammps",
            "LOG_FILE": "mcmd.stdout.txt",
        },
    )
    return {
        "case_id": case_id,
        "case_dir": str(case_dir),
        "input_data": str(input_dst),
        "potential_file": str(pot_dst),
        "temperature": temperature,
        "seed": seed,
        "steps": steps,
        "expected_data": str(case_dir / "mcmd_final.data"),
        "expected_restart": str(case_dir / "mcmd_final.restart"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Ni-Al-Re MCMD jobs.")
    parser.add_argument("--input-data", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "01_mcmd_configs", type=Path)
    parser.add_argument("--temperatures", default="1400", help="Comma-separated temperatures.")
    parser.add_argument("--steps", default=500_000, type=int)
    parser.add_argument("--seed", default=20260718, type=int)
    args = parser.parse_args()

    if not args.input_data.exists():
        raise SystemExit(f"Input data does not exist: {args.input_data}")
    if not DEFAULT_CONFIG.potential_file.exists():
        raise SystemExit(f"Potential file does not exist: {DEFAULT_CONFIG.potential_file}")

    temps = [int(part) for part in args.temperatures.split(",") if part.strip()]
    rows = [
        render_mcmd_case(args.input_data, args.outdir, temp, args.steps, args.seed + i)
        for i, temp in enumerate(temps)
    ]
    manifest = args.outdir / "mcmd_manifest.jsonl"
    write_jsonl(manifest, rows)
    print(f"Wrote {len(rows)} MCMD case(s): {manifest}")


if __name__ == "__main__":
    main()

