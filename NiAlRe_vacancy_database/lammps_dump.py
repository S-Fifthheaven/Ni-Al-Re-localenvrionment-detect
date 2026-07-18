#!/usr/bin/env python3
"""LAMMPS dump/log readers used by postprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class DumpFrame:
    step: int
    bounds: np.ndarray
    columns: list[str]
    atoms: dict[int, dict[str, float]]


def iter_dump_frames(path: Path) -> Iterable[DumpFrame]:
    path = Path(path)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        while True:
            line = handle.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                continue

            step = int(handle.readline().strip())
            if not handle.readline().startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"Unexpected dump format near timestep {step}")
            n_atoms = int(handle.readline().strip())

            box_header = handle.readline()
            if not box_header.startswith("ITEM: BOX BOUNDS"):
                raise ValueError(f"Unexpected BOX BOUNDS near timestep {step}")
            bounds = np.array([[float(x) for x in handle.readline().split()[:2]] for _ in range(3)], dtype=float)

            atom_header = handle.readline()
            if not atom_header.startswith("ITEM: ATOMS"):
                raise ValueError(f"Unexpected ATOMS header near timestep {step}")
            columns = atom_header.split()[2:]
            if "id" not in columns:
                raise ValueError("Dump ATOMS section must contain id")

            atoms: dict[int, dict[str, float]] = {}
            for _ in range(n_atoms):
                parts = handle.readline().split()
                row = {name: float(value) for name, value in zip(columns, parts)}
                atoms[int(row["id"])] = row
            yield DumpFrame(step=step, bounds=bounds, columns=columns, atoms=atoms)


def minimum_image_vector(delta: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    vector = np.array(delta, dtype=float, copy=True)
    lengths = bounds[:, 1] - bounds[:, 0]
    for dim in range(3):
        length = lengths[dim]
        if length > 0:
            vector[dim] -= np.rint(vector[dim] / length) * length
    return vector


def parse_lammps_log(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    header: list[str] | None = None
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if parts and parts[0] == "Step":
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
                rows.append({key: float(value) for key, value in zip(header, parts)})
            except ValueError:
                continue
    return rows


def stress_summary_from_log(path: Path) -> dict[str, object]:
    if not Path(path).exists():
        return {
            "global_cauchy_stress_tensor": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "hydrostatic_stress": 0.0,
            "deviatoric_stress": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
    rows = parse_lammps_log(path)
    if not rows:
        return stress_summary_from_log(Path("__missing__"))
    row = rows[-1]
    tensor = np.array(
        [
            [row.get("Pxx", row.get("pxx", 0.0)), row.get("Pxy", row.get("pxy", 0.0)), row.get("Pxz", row.get("pxz", 0.0))],
            [row.get("Pxy", row.get("pxy", 0.0)), row.get("Pyy", row.get("pyy", 0.0)), row.get("Pyz", row.get("pyz", 0.0))],
            [row.get("Pxz", row.get("pxz", 0.0)), row.get("Pyz", row.get("pyz", 0.0)), row.get("Pzz", row.get("pzz", 0.0))],
        ],
        dtype=float,
    )
    hydro = float(np.trace(tensor) / 3.0)
    deviatoric = tensor - np.eye(3) * hydro
    return {
        "global_cauchy_stress_tensor": tensor.tolist(),
        "hydrostatic_stress": hydro,
        "deviatoric_stress": deviatoric.tolist(),
    }

