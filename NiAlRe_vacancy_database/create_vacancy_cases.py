#!/usr/bin/env python3
"""Create real vacancy data files and relaxation jobs from selected candidates."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, ELEMENTS, TEMPLATES_DIR, TYPE_TO_Z
from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_json, write_jsonl
from NiAlRe_vacancy_database.template_render import render_file


def require_ase():
    try:
        from ase.geometry import get_distances
        from ase.io import read, write
    except ImportError as exc:
        raise SystemExit("create_vacancy_cases requires ase.") from exc
    return read, write, get_distances


def one_hot(element: str) -> list[int]:
    return [1 if element == item else 0 for item in ELEMENTS]


def graph_from_candidate(candidate: dict[str, Any], atoms) -> dict[str, Any]:
    _, _, get_distances = require_ase()
    vac_pos = np.array(candidate["position"], dtype=float)
    local_items = []
    for shell_name in ("shell1", "shell2"):
        for item in candidate.get(shell_name, []):
            idx = int(item["atom_index"])
            after_delete_index = idx if idx < int(candidate["atom_index"]) else idx - 1
            element = item["element"]
            rel_vec, rel_dist = get_distances(vac_pos[None, :], atoms.positions[idx : idx + 1], cell=atoms.cell, pbc=True)
            local_items.append(
                {
                    "atom_index": idx,
                    "atom_index_after_delete": after_delete_index,
                    "atom_id": int(atoms.arrays["id"][idx]) if "id" in atoms.arrays else idx + 1,
                    "atom_id_after_delete": after_delete_index + 1,
                    "element": element,
                    "element_onehot": one_hot(element),
                    "shell": "1NN" if shell_name == "shell1" else "2NN",
                    "relative_position_to_vacancy": rel_vec[0, 0].astype(float).tolist(),
                    "distance_to_vacancy": float(rel_dist[0, 0]),
                    "local_composition": candidate.get("local_composition", {}),
                    "ACSF": candidate.get("acsf", []),
                    "local_hydrostatic_stress_avg": 0.0,
                    "local_von_mises_stress_avg": 0.0,
                }
            )

    edges = []
    for i, left in enumerate(local_items):
        for right in local_items[i + 1 :]:
            idx_i = left["atom_index"]
            idx_j = right["atom_index"]
            vec, dist = get_distances(atoms.positions[idx_i : idx_i + 1], atoms.positions[idx_j : idx_j + 1], cell=atoms.cell, pbc=True)
            length = float(dist[0, 0])
            if length > 4.2:
                continue
            direction = vec[0, 0] / max(length, 1.0e-12)
            edges.append(
                {
                    "source_atom_id": int(left["atom_id"]),
                    "target_atom_id": int(right["atom_id"]),
                    "source_atom_id_after_delete": int(left["atom_id_after_delete"]),
                    "target_atom_id_after_delete": int(right["atom_id_after_delete"]),
                    "source_atom_index": int(idx_i),
                    "target_atom_index": int(idx_j),
                    "source_atom_index_after_delete": int(left["atom_index_after_delete"]),
                    "target_atom_index_after_delete": int(right["atom_index_after_delete"]),
                    "initial_bond_length": length,
                    "bond_direction_unit_vector": direction.astype(float).tolist(),
                    "bond_type": "-".join(sorted([left["element"], right["element"]])),
                    "ref": None,
                    "sigma": None,
                    "sigma_nn": None,
                    "shear_magnitude": None,
                }
            )

    return {
        "env_hash": candidate["env_hash"],
        "vacancy_position": candidate["position"],
        "deleted_atom_id": candidate["atom_id"],
        "deleted_atom_index": candidate["atom_index"],
        "deleted_element": candidate["deleted_element"],
        "nodes": local_items,
        "edges": edges,
    }


def create_case(candidate: dict[str, Any], outdir: Path) -> dict[str, Any]:
    read, write, _ = require_ase()
    source_data = Path(candidate["source_data"])
    atoms = read(source_data, format="lammps-data", atom_style="atomic", Z_of_type=TYPE_TO_Z, sort_by_id=True)
    atoms.pbc = True
    graph = graph_from_candidate(candidate, atoms)

    case_dir = outdir / f"case_{candidate['env_hash'][:16]}"
    case_dir.mkdir(parents=True, exist_ok=True)
    vacancy_atoms = atoms.copy()
    del vacancy_atoms[int(candidate["atom_index"])]
    vacancy_atoms.pbc = True
    vacancy_atoms.wrap()

    initial_data = case_dir / "initial.data"
    write(initial_data, vacancy_atoms, format="lammps-data", atom_style="atomic", specorder=list(ELEMENTS), units="metal", masses=True)

    pot_dst = case_dir / DEFAULT_CONFIG.potential_file.name
    if not pot_dst.exists():
        shutil.copy2(DEFAULT_CONFIG.potential_file, pot_dst)

    render_file(
        TEMPLATES_DIR / "in.relax.template",
        case_dir / "in.relax.lammps",
        {
            "INPUT_DATA": initial_data.name,
            "POTENTIAL_FILE": pot_dst.name,
            "TEMP": 300,
            "SEED": DEFAULT_CONFIG.md.velocity_seed,
            "STEPS": DEFAULT_CONFIG.md.relax_steps,
            "TIMESTEP_PS": DEFAULT_CONFIG.md.timestep_ps,
            "THERMO_STRIDE": DEFAULT_CONFIG.md.thermo_stride,
            "RESTART_FILE": "initial.restart",
            "FINAL_DATA_FILE": "initial_relaxed.data",
        },
    )
    render_file(
        TEMPLATES_DIR / "job_lammps.pbs.template",
        case_dir / "job.relax.pbs",
        {
            "JOB_NAME": f"RELAX_{candidate['env_hash'][:6]}",
            "NCPUS": DEFAULT_CONFIG.hpc.unbias_ncpus,
            "WALLTIME": DEFAULT_CONFIG.hpc.walltime_lammps,
            "CONDA_ENV": DEFAULT_CONFIG.hpc.conda_env_lammps,
            "LAMMPS_BIN": DEFAULT_CONFIG.hpc.lammps_bin,
            "LAMMPS_IN": "in.relax.lammps",
            "LOG_FILE": "relax.stdout.txt",
        },
    )
    write_json(case_dir / "env_fingerprint.json", candidate)
    write_json(case_dir / "local_graph_initial.json", graph)
    return {
        "env_hash": candidate["env_hash"],
        "case_dir": str(case_dir),
        "source_data": str(source_data),
        "initial_data": str(initial_data),
        "relaxed_data": str(case_dir / "initial_relaxed.data"),
        "initial_restart": str(case_dir / "initial.restart"),
        "local_graph": str(case_dir / "local_graph_initial.json"),
        "deleted_atom_id": candidate["atom_id"],
        "deleted_element": candidate["deleted_element"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Ni-Al-Re vacancy cases.")
    parser.add_argument("--selected", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "04_cases", type=Path)
    args = parser.parse_args()

    rows = [create_case(row, args.outdir) for row in iter_jsonl(args.selected)]
    manifest = args.outdir / "case_manifest.jsonl"
    write_jsonl(manifest, rows)
    print(f"Wrote {len(rows)} vacancy case(s): {manifest}")


if __name__ == "__main__":
    main()
