#!/usr/bin/env python3
"""Render Ni-Al-Re MCMD exploration jobs."""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, TEMPLATES_DIR, TYPE_TO_ELEMENT
from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_jsonl
from NiAlRe_vacancy_database.template_render import render_file


def safe_label(value: str) -> str:
    keep = []
    for char in value:
        keep.append(char if char.isalnum() or char in {"_", "-"} else "_")
    return "".join(keep).strip("_") or "input"


def read_lammps_atom_types(path: Path) -> dict[int, int]:
    types: dict[int, int] = {}
    in_atoms = False
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("Atoms"):
                in_atoms = True
                continue
            if not in_atoms:
                continue
            if line[0].isalpha():
                break
            parts = line.split()
            if len(parts) >= 2 and parts[0].lstrip("-").isdigit():
                types[int(parts[0])] = int(parts[1])
    if not types:
        raise ValueError(f"No atom types were parsed from {path}")
    return types


def sublattice_type_counts(atom_types: dict[int, int]) -> dict[str, Counter[int]]:
    counts = {"A": Counter(), "B": Counter()}
    for atom_id, atom_type in atom_types.items():
        site = "B" if atom_id % 4 == 0 else "A"
        counts[site][atom_type] += 1
    return counts


def render_sublattice_swap_fixes(
    atom_types: dict[int, int],
    seed: int,
    swap_interval: int | None = None,
    attempts_major: int | None = None,
    attempts_minor: int | None = None,
) -> tuple[str, str]:
    cfg = DEFAULT_CONFIG.adaptive_mcmd
    swap_interval = cfg.swap_interval if swap_interval is None else swap_interval
    attempts_major = cfg.swap_attempts_major if attempts_major is None else attempts_major
    attempts_minor = cfg.swap_attempts_minor if attempts_minor is None else attempts_minor
    counts = sublattice_type_counts(atom_types)
    lines: list[str] = []
    thermo_fields: list[str] = []
    pair_id = 0
    for site, group in (("A", "A_sites"), ("B", "B_sites")):
        for type_i, type_j in ((1, 2), (1, 3), (2, 3)):
            if counts[site][type_i] <= 0 or counts[site][type_j] <= 0:
                continue
            pair_id += 1
            fix_id = f"swap_{site}_{type_i}_{type_j}"
            attempts = attempts_major if {type_i, type_j} == {1, 2} else attempts_minor
            lines.append(
                f"fix             {fix_id} {group} atom/swap {swap_interval} {attempts} "
                f"{seed + 100 * pair_id} ${{T}} types {type_i} {type_j}"
            )
            thermo_fields.extend([f"f_{fix_id}[1]", f"f_{fix_id}[2]"])
    if not lines:
        lines.append("# No sublattice-internal type pairs are available for atom/swap.")
    return "\n".join(lines), " ".join(thermo_fields)


def render_mcmd_case(input_data: Path, outdir: Path, temperature: int, steps: int, seed: int, source_label: str | None = None) -> dict[str, object]:
    cfg = DEFAULT_CONFIG
    label = safe_label(source_label or Path(input_data).stem)
    case_id = f"{label}_mcmd_T{temperature}K_seed{seed}"
    case_dir = outdir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    input_dst = case_dir / Path(input_data).name
    pot_dst = case_dir / cfg.potential_file.name
    if not input_dst.exists():
        shutil.copy2(input_data, input_dst)
    if not pot_dst.exists():
        shutil.copy2(cfg.potential_file, pot_dst)

    atom_types = read_lammps_atom_types(input_dst)
    swap_fixes, thermo_swap_fields = render_sublattice_swap_fixes(atom_types, seed)
    type_counts = {
        site: {TYPE_TO_ELEMENT[type_id]: count for type_id, count in sorted(counter.items())}
        for site, counter in sublattice_type_counts(atom_types).items()
    }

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
            "SWAP_FIXES": swap_fixes,
            "THERMO_SWAP_FIELDS": thermo_swap_fields,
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
        "sublattice_type_counts": type_counts,
        "expected_data": str(case_dir / "mcmd_final.data"),
        "expected_restart": str(case_dir / "mcmd_final.restart"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Ni-Al-Re MCMD jobs.")
    parser.add_argument("--input-data", default=None, type=Path)
    parser.add_argument("--input-manifest", default=None, type=Path, help="initial_manifest.jsonl from build_initial_nialre_data.py.")
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "01_mcmd_configs", type=Path)
    parser.add_argument("--temperatures", default="1400", help="Comma-separated temperatures.")
    parser.add_argument("--steps", default=500_000, type=int)
    parser.add_argument("--seed", default=20260718, type=int)
    args = parser.parse_args()

    if args.input_data is None and args.input_manifest is None:
        raise SystemExit("Provide --input-data or --input-manifest.")
    if not DEFAULT_CONFIG.potential_file.exists():
        raise SystemExit(f"Potential file does not exist: {DEFAULT_CONFIG.potential_file}")

    temps = [int(part) for part in args.temperatures.split(",") if part.strip()]
    inputs: list[tuple[Path, str]] = []
    if args.input_data is not None:
        if not args.input_data.exists():
            raise SystemExit(f"Input data does not exist: {args.input_data}")
        inputs.append((args.input_data, args.input_data.stem))
    if args.input_manifest is not None:
        if not args.input_manifest.exists():
            raise SystemExit(f"Input manifest does not exist: {args.input_manifest}")
        for row in iter_jsonl(args.input_manifest):
            inputs.append((Path(row["data_path"]), str(row.get("case_id", Path(row["data_path"]).stem))))

    rows = []
    serial = 0
    for input_data, source_label in inputs:
        if not input_data.exists():
            raise SystemExit(f"Input data does not exist: {input_data}")
        for temp in temps:
            rows.append(render_mcmd_case(input_data, args.outdir, temp, args.steps, args.seed + serial, source_label))
            serial += 1
    manifest = args.outdir / "mcmd_manifest.jsonl"
    write_jsonl(manifest, rows)
    print(f"Wrote {len(rows)} MCMD case(s): {manifest}")


if __name__ == "__main__":
    main()
