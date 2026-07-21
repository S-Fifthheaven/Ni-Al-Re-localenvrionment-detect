#!/usr/bin/env python3
"""Database-driven adaptive constrained MCMD sampler."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from NiAlRe_vacancy_database.candidate_scan import scan_candidates
from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, TEMPLATES_DIR
from NiAlRe_vacancy_database.environment_database import EnvironmentDatabase
from NiAlRe_vacancy_database.generate_mcmd_configs import (
    read_lammps_atom_types,
    render_sublattice_swap_fixes,
    safe_label,
    sublattice_type_counts,
)
from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_json
from NiAlRe_vacancy_database.template_render import render_file


def parse_float_list(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def read_inputs(input_data: Path | None, input_manifest: Path | None, case_id: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if input_data is not None:
        rows.append({"case_id": case_id or input_data.stem, "data_path": str(input_data), "counts": {}})
    if input_manifest is not None:
        rows.extend(iter_jsonl(input_manifest))
    if not rows:
        raise SystemExit("Provide --input-data or --input-manifest.")
    return rows


def pbs_nprocs() -> int | None:
    nodefile = os.environ.get("PBS_NODEFILE")
    if not nodefile:
        return None
    try:
        with Path(nodefile).open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return None


def run_lammps(
    lammps_bin: str,
    input_file: Path,
    stdout_file: Path,
    dry_run: bool,
    mpi: bool,
    mpi_runner: str,
    mpi_nprocs: int,
) -> None:
    if mpi:
        nprocs = mpi_nprocs if mpi_nprocs > 0 else pbs_nprocs()
        if nprocs is None:
            raise RuntimeError("MPI mode requested but PBS_NODEFILE is unavailable. Set --mpi-nprocs for non-PBS runs.")
        nodefile = os.environ.get("PBS_NODEFILE")
        command = [mpi_runner]
        if nodefile:
            command.extend(["-machinefile", nodefile])
        command.extend(["-np", str(nprocs), lammps_bin, "-in", input_file.name])
    else:
        command = [lammps_bin, "-in", input_file.name]
    if dry_run:
        print(f"[dry-run] cd {input_file.parent} && {' '.join(command)}")
        return
    with stdout_file.open("w", encoding="utf-8") as handle:
        subprocess.run(command, cwd=input_file.parent, stdout=handle, stderr=subprocess.STDOUT, check=True)


def parse_lammps_thermo_last_row(log_path: Path) -> dict[str, float]:
    header: list[str] | None = None
    last_row: dict[str, float] = {}
    with Path(log_path).open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            parts = raw.strip().split()
            if not parts:
                continue
            if parts[0] == "Step":
                header = parts
                continue
            if header is None:
                continue
            if parts[0] in {"Loop", "WARNING:", "ERROR:"}:
                header = None
                continue
            if len(parts) < len(header):
                continue
            try:
                last_row = {key: float(value) for key, value in zip(header, parts)}
            except ValueError:
                continue
    return last_row


def swap_diagnostics(log_path: Path) -> dict[str, float]:
    row = parse_lammps_thermo_last_row(log_path)
    attempts = sum(value for key, value in row.items() if key.startswith("f_swap_") and key.endswith("[1]"))
    accepts = sum(value for key, value in row.items() if key.startswith("f_swap_") and key.endswith("[2]"))
    return {
        "chunk_attempts": attempts,
        "chunk_accepts": accepts,
        "accept_rate": accepts / attempts if attempts else 0.0,
        "final_press_bar": row.get("Press", row.get("press", 0.0)),
        "final_pxx_bar": row.get("Pxx", row.get("pxx", 0.0)),
        "final_pyy_bar": row.get("Pyy", row.get("pyy", 0.0)),
        "final_pzz_bar": row.get("Pzz", row.get("pzz", 0.0)),
        "final_lx": row.get("Lx", row.get("lx", 0.0)),
        "final_ly": row.get("Ly", row.get("ly", 0.0)),
        "final_lz": row.get("Lz", row.get("lz", 0.0)),
    }


def minor_atom_count(input_row: dict[str, Any], data_path: Path) -> int:
    counts = input_row.get("counts") or {}
    if isinstance(counts, dict):
        n_re = int(counts.get("n_re", 0))
        n_anti = int(counts.get("n_anti", 0))
        if n_re + n_anti > 0:
            return n_re + n_anti
    type_counts: dict[int, int] = {}
    for atom_type in read_lammps_atom_types(data_path).values():
        type_counts[atom_type] = type_counts.get(atom_type, 0) + 1
    nonzero = [count for count in type_counts.values() if count > 0]
    return min(nonzero) if nonzero else 1


def write_csv_row(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def assert_sublattice_counts_unchanged(reference: dict, data_path: Path) -> None:
    current = {
        site: dict(counter)
        for site, counter in sublattice_type_counts(read_lammps_atom_types(data_path)).items()
    }
    if current != reference:
        raise RuntimeError(
            f"Sublattice occupancy drift detected in {data_path}. "
            f"reference={reference} current={current}"
        )


def render_pre_relax(case_dir: Path, input_data: Path, temperature: int, seed: int) -> Path:
    cfg = DEFAULT_CONFIG
    render_file(
        TEMPLATES_DIR / "in.pre_mcmd_relax.template",
        case_dir / "in.pre_mcmd_relax.lammps",
        {
            "LOG_FILE": "log.pre_mcmd_relax.lammps",
            "TEMP": temperature,
            "INPUT_DATA": input_data.name,
            "POTENTIAL_FILE": cfg.potential_file.name,
            "THERMO_STRIDE": cfg.md.thermo_stride,
            "TIMESTEP_PS": cfg.md.timestep_ps,
            "SEED": seed,
            "TEMP_DAMP_PS": cfg.pre_mcmd_relax.temp_damp_ps,
            "TARGET_PRESSURE_BAR": cfg.pre_mcmd_relax.target_pressure_bar,
            "PRESSURE_DAMP_PS": cfg.pre_mcmd_relax.pressure_damp_ps,
            "NPT_STEPS": cfg.pre_mcmd_relax.npt_steps,
        },
    )
    return case_dir / "in.pre_mcmd_relax.lammps"


def render_chunk(case_dir: Path, chunk_id: int, restart_file: Path, atom_types_source_data: Path, temperature: int, seed: int, chunk_steps: int) -> Path:
    cfg = DEFAULT_CONFIG
    atom_types = read_lammps_atom_types(atom_types_source_data)
    swap_fixes, thermo_swap_fields = render_sublattice_swap_fixes(atom_types, seed + chunk_id * 1000)
    chunk_label = f"{chunk_id:04d}"
    render_file(
        TEMPLATES_DIR / "in.mcmd_chunk.template",
        case_dir / f"in.mcmd_chunk_{chunk_label}.lammps",
        {
            "LOG_FILE": f"log.chunk_{chunk_label}.lammps",
            "TEMP": temperature,
            "CHUNK_STEPS": chunk_steps,
            "RESTART_FILE": restart_file.name,
            "POTENTIAL_FILE": cfg.potential_file.name,
            "TIMESTEP_PS": cfg.md.timestep_ps,
            "SWAP_FIXES": swap_fixes,
            "THERMO_SWAP_FIELDS": thermo_swap_fields,
            "THERMO_STRIDE": cfg.md.thermo_stride,
            "DUMP_STRIDE": cfg.md.dump_stride,
            "CHUNK_ID": chunk_label,
        },
    )
    return case_dir / f"in.mcmd_chunk_{chunk_label}.lammps"


def run_one_parent(args: argparse.Namespace, input_row: dict[str, Any], env_db: EnvironmentDatabase) -> dict[str, Any]:
    cfg = DEFAULT_CONFIG
    input_data_src = Path(input_row["data_path"])
    case_id = safe_label(str(input_row.get("case_id", input_data_src.stem)))
    case_dir = args.outdir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    input_data = case_dir / input_data_src.name
    potential = case_dir / cfg.potential_file.name
    if not input_data.exists():
        shutil.copy2(input_data_src, input_data)
    if not potential.exists():
        shutil.copy2(cfg.potential_file, potential)
    write_json(case_dir / "adaptive_input_metadata.json", input_row)

    reference_counts = {
        site: dict(counter)
        for site, counter in sublattice_type_counts(read_lammps_atom_types(input_data)).items()
    }
    minor_count = minor_atom_count(input_row, input_data)

    pre_input = render_pre_relax(case_dir, input_data, args.temperature, args.seed)
    pre_restart = case_dir / "pre_mcmd_relaxed.restart"
    pre_data = case_dir / "pre_mcmd_relaxed.data"
    if not pre_restart.exists() or args.rerun:
        run_lammps(args.lammps_bin, pre_input, case_dir / "pre_mcmd_relax.stdout.txt", args.dry_run, args.mpi, args.mpi_runner, args.mpi_nprocs)
    if args.dry_run:
        return {"case_id": case_id, "status": "rendered"}
    if not pre_restart.exists() or not pre_data.exists():
        raise RuntimeError(f"Pre-MCMD relaxation did not produce expected outputs in {case_dir}")
    assert_sublattice_counts_unchanged(reference_counts, pre_data)

    low_count = 0
    cumulative_accepted = 0.0
    previous_restart = pre_restart
    previous_data = pre_data
    final_status = "max_chunks"
    for chunk_id in range(1, args.max_chunks + 1):
        chunk_label = f"{chunk_id:04d}"
        chunk_input = render_chunk(case_dir, chunk_id, previous_restart, previous_data, args.temperature, args.seed, args.chunk_steps)
        run_lammps(args.lammps_bin, chunk_input, case_dir / f"chunk_{chunk_label}.stdout.txt", args.dry_run, args.mpi, args.mpi_runner, args.mpi_nprocs)
        chunk_data = case_dir / f"chunk_{chunk_label}.data"
        chunk_restart = case_dir / f"chunk_{chunk_label}.restart"
        chunk_log = case_dir / f"log.chunk_{chunk_label}.lammps"
        if not chunk_data.exists() or not chunk_restart.exists():
            raise RuntimeError(f"Chunk {chunk_label} did not produce expected outputs in {case_dir}")
        assert_sublattice_counts_unchanged(reference_counts, chunk_data)

        swap = swap_diagnostics(chunk_log)
        cumulative_accepted += swap["chunk_accepts"]
        candidates = scan_candidates(
            chunk_data,
            max_candidates=args.max_candidates,
            seed=args.seed + chunk_id,
            discrete_dedupe=True,
            signature_counts=env_db.signature_counts,
            signature_cap=args.signature_cap,
        )
        ingest = env_db.ingest_candidates(candidates, case_id, chunk_id, chunk_data)
        accepted_per_minor_atom = swap["chunk_accepts"] / max(1, minor_count)
        is_low_env_growth = ingest.n_new_acsf < args.min_new_acsf and ingest.n_new_rare_bin == 0
        early_stop_eligible = chunk_id >= args.min_chunks
        low_count = low_count + 1 if early_stop_eligible and is_low_env_growth else 0
        log_row = {
            "case_id": case_id,
            "chunk_id": chunk_id,
            "temperature": args.temperature,
            "chunk_steps": args.chunk_steps,
            "chunk_attempts": swap["chunk_attempts"],
            "chunk_accepts": swap["chunk_accepts"],
            "cumulative_accepted_swaps": cumulative_accepted,
            "accept_rate": swap["accept_rate"],
            "minor_atom_count": minor_count,
            "accepted_per_minor_atom": accepted_per_minor_atom,
            "n_scanned": ingest.n_scanned,
            "n_new_signature": ingest.n_new_signature,
            "n_new_acsf": ingest.n_new_acsf,
            "n_new_rare_bin": ingest.n_new_rare_bin,
            "new_signature_rate": ingest.new_signature_rate,
            "new_env_rate": ingest.new_env_rate,
            "new_rare_bin_rate": ingest.new_rare_bin_rate,
            "n_skipped_signature_cap": ingest.n_skipped_signature_cap,
            "n_skipped_acsf_close": ingest.n_skipped_acsf_close,
            "min_chunks": args.min_chunks,
            "min_new_acsf": args.min_new_acsf,
            "early_stop_eligible": early_stop_eligible,
            "low_env_growth": is_low_env_growth,
            "low_growth_streak": low_count,
            "final_press_bar": swap["final_press_bar"],
            "final_lx": swap["final_lx"],
            "final_ly": swap["final_ly"],
            "final_lz": swap["final_lz"],
        }
        write_csv_row(case_dir / "adaptive_mcmd_log.csv", log_row)
        write_csv_row(args.outdir / "adaptive_summary.csv", log_row)
        previous_restart = chunk_restart
        previous_data = chunk_data
        if low_count >= args.patience:
            final_status = "low_environment_growth"
            break

    return {"case_id": case_id, "status": final_status, "chunks_completed": chunk_id}


def main() -> None:
    cfg = DEFAULT_CONFIG.adaptive_mcmd
    parser = argparse.ArgumentParser(description="Run adaptive constrained MCMD sampling controlled by vacancy-environment novelty.")
    parser.add_argument("--input-data", default=None, type=Path)
    parser.add_argument("--input-manifest", default=None, type=Path)
    parser.add_argument("--case-id", default=None, help="Stable case id used when --input-data is provided.")
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "01_adaptive_mcmd", type=Path)
    parser.add_argument("--env-db-dir", default=DEFAULT_CONFIG.root / "02_env_database", type=Path)
    parser.add_argument("--temperature", default=1400, type=int)
    parser.add_argument("--chunk-steps", default=cfg.chunk_steps, type=int)
    parser.add_argument("--min-chunks", default=cfg.min_chunks, type=int)
    parser.add_argument("--max-chunks", default=cfg.max_chunks, type=int)
    parser.add_argument("--max-candidates", default=0, type=int, help="0 means scan all atoms.")
    parser.add_argument("--signature-cap", default=cfg.signature_cap, type=int)
    parser.add_argument("--min-acsf-distance", default=cfg.min_acsf_distance, type=float)
    parser.add_argument("--min-new-acsf", default=cfg.min_new_acsf, type=int)
    parser.add_argument("--patience", default=cfg.patience, type=int)
    parser.add_argument("--seed", default=20260720, type=int)
    parser.add_argument("--lammps-bin", default=DEFAULT_CONFIG.hpc.lammps_bin)
    parser.add_argument("--mpi", action="store_true", help="Run LAMMPS through mpirun, using PBS_NODEFILE when available.")
    parser.add_argument("--mpi-runner", default="mpirun")
    parser.add_argument("--mpi-nprocs", default=0, type=int, help="Override MPI process count. Default 0 uses PBS_NODEFILE line count.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    if args.min_chunks > args.max_chunks:
        raise SystemExit("--min-chunks must be <= --max-chunks.")
    if args.patience < 1:
        raise SystemExit("--patience must be >= 1.")
    if args.min_new_acsf < 0:
        raise SystemExit("--min-new-acsf must be >= 0.")

    env_db = EnvironmentDatabase(args.env_db_dir, signature_cap=args.signature_cap, min_acsf_distance=args.min_acsf_distance)
    rows = []
    for input_row in read_inputs(args.input_data, args.input_manifest, args.case_id):
        rows.append(run_one_parent(args, input_row, env_db))
    write_json(args.outdir / "adaptive_run_summary.json", rows)
    print(f"Adaptive MCMD complete. Summary: {args.outdir / 'adaptive_run_summary.json'}")
    print(f"Environment database: {env_db.env_path}")


if __name__ == "__main__":
    main()
