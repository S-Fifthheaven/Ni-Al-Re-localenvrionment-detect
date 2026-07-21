#!/usr/bin/env python3
"""Render PBS jobs for adaptive constrained MCMD sampling."""

from __future__ import annotations

import argparse
from pathlib import Path

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, TEMPLATES_DIR
from NiAlRe_vacancy_database.generate_mcmd_configs import safe_label
from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_jsonl
from NiAlRe_vacancy_database.template_render import render_file


def render_job(row: dict, outdir: Path, args: argparse.Namespace) -> dict[str, object]:
    data_path = Path(row["data_path"]).resolve()
    case_id = safe_label(str(row.get("case_id", data_path.stem)))
    job_dir = outdir / case_id
    job_dir.mkdir(parents=True, exist_ok=True)
    pbs_path = job_dir / "job.adaptive_mcmd.pbs"
    mpi_args = f"--mpi --mpi-runner {args.mpi_runner} " if args.mpi else ""
    python_args = (
        f"-m NiAlRe_vacancy_database.adaptive_mcmd_sampler "
        f"--input-data {data_path.as_posix()} "
        f"--case-id {case_id} "
        f"--outdir {args.adaptive_outdir.resolve().as_posix()} "
        f"--env-db-dir {args.env_db_dir.resolve().as_posix()} "
        f"--temperature {args.temperature} "
        f"--chunk-steps {args.chunk_steps} "
        f"--min-chunks {args.min_chunks} "
        f"--max-chunks {args.max_chunks} "
        f"--max-candidates {args.max_candidates} "
        f"--signature-cap {args.signature_cap} "
        f"--min-acsf-distance {args.min_acsf_distance} "
        f"--min-new-acsf {args.min_new_acsf} "
        f"--patience {args.patience} "
        f"--seed {args.seed} "
        f"{mpi_args}"
        f"--lammps-bin {args.lammps_bin}"
    )
    render_file(
        TEMPLATES_DIR / "job_python.pbs.template",
        pbs_path,
        {
            "JOB_NAME": f"ADMCMD_{case_id[:8]}",
            "NCPUS": args.ncpus,
            "WALLTIME": args.walltime,
            "CONDA_ENV": args.conda_env,
            "PYTHON_BIN": f"PYTHONPATH={Path.cwd().resolve().as_posix()}:$PYTHONPATH {args.python_bin}",
            "PYTHON_SCRIPT": "",
            "PYTHON_ARGS": python_args,
            "LOG_FILE": "adaptive_mcmd.stdout.txt",
        },
    )
    return {
        "case_id": case_id,
        "data_path": str(data_path),
        "job_dir": str(job_dir),
        "pbs_path": str(pbs_path),
        "status": "rendered",
    }


def main() -> None:
    cfg = DEFAULT_CONFIG.adaptive_mcmd
    parser = argparse.ArgumentParser(description="Render one adaptive MCMD PBS job per initial structure.")
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "01_adaptive_mcmd_jobs", type=Path)
    parser.add_argument("--adaptive-outdir", default=DEFAULT_CONFIG.root / "01_adaptive_mcmd", type=Path)
    parser.add_argument("--env-db-dir", default=DEFAULT_CONFIG.root / "02_env_database", type=Path)
    parser.add_argument("--temperature", default=1400, type=int)
    parser.add_argument("--chunk-steps", default=cfg.chunk_steps, type=int)
    parser.add_argument("--min-chunks", default=cfg.min_chunks, type=int)
    parser.add_argument("--max-chunks", default=cfg.max_chunks, type=int)
    parser.add_argument("--max-candidates", default=0, type=int)
    parser.add_argument("--signature-cap", default=cfg.signature_cap, type=int)
    parser.add_argument("--min-acsf-distance", default=cfg.min_acsf_distance, type=float)
    parser.add_argument("--min-new-acsf", default=cfg.min_new_acsf, type=int)
    parser.add_argument("--patience", default=cfg.patience, type=int)
    parser.add_argument("--seed", default=20260720, type=int)
    parser.add_argument("--lammps-bin", default=DEFAULT_CONFIG.hpc.lammps_bin)
    parser.add_argument("--mpi", dest="mpi", action="store_true", default=True, help="Render adaptive jobs that run LAMMPS through mpirun.")
    parser.add_argument("--no-mpi", dest="mpi", action="store_false")
    parser.add_argument("--mpi-runner", default="mpirun")
    parser.add_argument("--ncpus", default=DEFAULT_CONFIG.hpc.unbias_ncpus, type=int)
    parser.add_argument("--walltime", default="240:00:00")
    parser.add_argument("--conda-env", default=DEFAULT_CONFIG.hpc.conda_env_lammps)
    parser.add_argument("--python-bin", default=DEFAULT_CONFIG.hpc.python_bin)
    args = parser.parse_args()

    rows = [render_job(row, args.outdir, args) for row in iter_jsonl(args.input_manifest)]
    manifest = args.outdir / "adaptive_job_manifest.jsonl"
    write_jsonl(manifest, rows)
    print(f"Wrote {len(rows)} adaptive MCMD PBS job(s): {manifest}")


if __name__ == "__main__":
    main()
