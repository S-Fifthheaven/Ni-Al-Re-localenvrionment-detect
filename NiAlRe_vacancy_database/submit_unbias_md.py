#!/usr/bin/env python3
"""Render and optionally submit unbias MD and postprocess jobs."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, TEMPLATES_DIR
from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_json, write_jsonl
from NiAlRe_vacancy_database.template_render import render_file


POSTPROCESS_PACKAGE_FILES = (
    "__init__.py",
    "config.py",
    "io_utils.py",
    "lammps_dump.py",
    "postprocess_graph_dataset.py",
)


def copy_postprocess_package(run_dir: Path) -> None:
    src_dir = Path(__file__).resolve().parent
    dst_dir = run_dir / "NiAlRe_vacancy_database"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in POSTPROCESS_PACKAGE_FILES:
        shutil.copy2(src_dir / name, dst_dir / name)


def qsub(path: Path) -> str:
    result = subprocess.run(["qsub", str(path.name)], cwd=path.parent, check=True, capture_output=True, text=True)
    return result.stdout.strip().split()[0]


def job_is_active(job_id: str) -> bool:
    if not job_id:
        return False
    result = subprocess.run(["qstat", job_id], capture_output=True, text=True)
    return result.returncode == 0


def wait_for_budget(active_job_ids: list[str]) -> list[str]:
    active = [job_id for job_id in active_job_ids if job_is_active(job_id)]
    while len(active) >= DEFAULT_CONFIG.hpc.max_unbias_jobs:
        print(
            f"Waiting for HPC budget: active={len(active)} "
            f"limit={DEFAULT_CONFIG.hpc.max_unbias_jobs} "
            f"cores={DEFAULT_CONFIG.hpc.max_cores}",
            flush=True,
        )
        time.sleep(DEFAULT_CONFIG.hpc.poll_seconds)
        active = [job_id for job_id in active if job_is_active(job_id)]
    return active


def render_unbias_for_case(case: dict, out_root: Path, temperatures: list[int], submit: bool, active_job_ids: list[str]) -> list[dict]:
    rows = []
    env_hash = case["env_hash"]
    case_dir = Path(case["case_dir"])
    restart_src = Path(case["initial_restart"])
    pot_src = DEFAULT_CONFIG.potential_file
    for temp in temperatures:
        run_dir = out_root / f"case_{env_hash[:16]}" / f"{temp}K"
        run_dir.mkdir(parents=True, exist_ok=True)
        restart_dst = run_dir / "initial.restart"
        pot_dst = run_dir / pot_src.name
        graph_dst = run_dir / "local_graph_initial.json"
        if restart_src.exists() and not restart_dst.exists():
            shutil.copy2(restart_src, restart_dst)
        if not pot_dst.exists():
            shutil.copy2(pot_src, pot_dst)
        if not graph_dst.exists():
            shutil.copy2(case["local_graph"], graph_dst)

        render_file(
            TEMPLATES_DIR / "in.unbias.template",
            run_dir / f"in.unbias_{temp}K.lammps",
            {
                "TEMP": temp,
                "STEPS": DEFAULT_CONFIG.md.steps,
                "TIMESTEP_PS": DEFAULT_CONFIG.md.timestep_ps,
                "RESTART_FILE": restart_dst.name,
                "POTENTIAL_FILE": pot_dst.name,
                "THERMO_STRIDE": DEFAULT_CONFIG.md.thermo_stride,
                "DUMP_STRIDE": DEFAULT_CONFIG.md.dump_stride,
            },
        )
        lammps_pbs = run_dir / f"job.unbias_{temp}K.pbs"
        render_file(
            TEMPLATES_DIR / "job_lammps.pbs.template",
            lammps_pbs,
            {
                "JOB_NAME": f"UB_{env_hash[:6]}_{temp}K",
                "NCPUS": DEFAULT_CONFIG.hpc.unbias_ncpus,
                "WALLTIME": DEFAULT_CONFIG.hpc.walltime_lammps,
                "CONDA_ENV": DEFAULT_CONFIG.hpc.conda_env_lammps,
                "LAMMPS_BIN": DEFAULT_CONFIG.hpc.lammps_bin,
                "LAMMPS_IN": f"in.unbias_{temp}K.lammps",
                "LOG_FILE": f"log.unbias_{temp}K.lammps",
            },
        )
        input_args = {
            "env_hash": env_hash,
            "temperature": temp,
            "run_dir": str(run_dir),
            "local_graph": "local_graph_initial.json",
            "dump_file": f"traj.unbias_{temp}K.lammpstrj",
            "log_file": f"log.unbias_{temp}K.lammps",
            "output_dir": "graphs",
        }
        write_json(run_dir / "postprocess_input.json", input_args)
        copy_postprocess_package(run_dir)
        post_pbs = run_dir / f"job.postprocess_{temp}K.pbs"
        render_file(
            TEMPLATES_DIR / "job_python.pbs.template",
            post_pbs,
            {
                "JOB_NAME": f"POST_{env_hash[:6]}_{temp}K",
                "NCPUS": DEFAULT_CONFIG.hpc.postprocess_ncpus,
                "WALLTIME": DEFAULT_CONFIG.hpc.walltime_postprocess,
                "CONDA_ENV": DEFAULT_CONFIG.hpc.conda_env_postprocess,
                "PYTHON_BIN": DEFAULT_CONFIG.hpc.python_bin,
                "PYTHON_SCRIPT": "-m NiAlRe_vacancy_database.postprocess_graph_dataset",
                "PYTHON_ARGS": "--input postprocess_input.json",
                "LOG_FILE": f"postprocess_{temp}K.stdout.txt",
            },
        )
        lammps_job_id = ""
        if submit:
            active_job_ids[:] = wait_for_budget(active_job_ids)
            lammps_job_id = qsub(lammps_pbs)
            active_job_ids.append(lammps_job_id)
            time.sleep(1.0)
        rows.append(
            {
                "env_hash": env_hash,
                "temperature": temp,
                "run_dir": str(run_dir),
                "lammps_pbs": str(lammps_pbs),
                "postprocess_pbs": str(post_pbs),
                "dump_file": str(run_dir / f"traj.unbias_{temp}K.lammpstrj"),
                "log_file": str(run_dir / f"log.unbias_{temp}K.lammps"),
                "graph_json": str(run_dir / "graphs" / f"sample_{env_hash[:16]}_{temp}K.json"),
                "lammps_job_id": lammps_job_id,
                "postprocess_job_id": "",
                "status": "submitted" if submit else "rendered",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Render or submit Ni-Al-Re unbias MD jobs.")
    parser.add_argument("--case-manifest", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "05_unbias", type=Path)
    parser.add_argument("--temperatures", default="all", help="'all' or comma-separated integers.")
    parser.add_argument("--submit", action="store_true", help="Actually call qsub. Default only renders.")
    args = parser.parse_args()

    temps = list(DEFAULT_CONFIG.md.temperatures) if args.temperatures == "all" else [int(x) for x in args.temperatures.split(",") if x.strip()]
    rows = []
    active_job_ids: list[str] = []
    for case in iter_jsonl(args.case_manifest):
        rows.extend(render_unbias_for_case(case, args.outdir, temps, args.submit, active_job_ids))
    manifest = args.outdir / "unbias_manifest.jsonl"
    write_jsonl(manifest, rows)
    print(f"Wrote {len(rows)} unbias job record(s): {manifest}")
    print(f"Configured max cores={DEFAULT_CONFIG.hpc.max_cores}; unbias ncpus={DEFAULT_CONFIG.hpc.unbias_ncpus}; max concurrent unbias jobs={DEFAULT_CONFIG.hpc.max_unbias_jobs}")


if __name__ == "__main__":
    main()
