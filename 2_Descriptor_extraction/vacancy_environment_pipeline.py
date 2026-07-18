#!/usr/bin/env python3
"""Single-snapshot vacancy-environment ACSF extraction for MCMD Ni3Al data.

This v1 pipeline reads an existing LAMMPS data file, randomly samples unique
atom sites, and computes the ACSF descriptor of each sampled atom. The selected
atom indices are stored so later stages can remove medoid-selected atoms.

The script intentionally does not run lattice MC. It is a validation-stage
feature extractor for an already available MCMD configuration.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


TYPE_TO_Z = {1: 13, 2: 28}
DEFAULT_RANDOM_SEED = 20260604
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent


DEFAULT_ACSF_PARAMETERS: dict[str, Any] = {
    "species": ["Al", "Ni"],
    "r_cut": 7.0,
    "g2_params": [[0.005, 0.0], [0.05, 2.0], [0.2, 3.0], [1.0, 4.0]],
    "g4_params": [[0.1, 1.0, 1], [0.1, 1.0, -1], [0.5, 2.0, 1], [0.5, 2.0, -1]],
    "periodic": True,
    "sparse": False,
}

def require_dependencies() -> tuple[Any, Any, Any]:
    """Import heavy dependencies lazily and print actionable errors."""
    missing: list[str] = []
    try:
        from ase.io import read, write
    except ImportError:
        missing.append("ase")
        read = None
        write = None
    try:
        from dscribe.descriptors import ACSF
    except ImportError:
        missing.append("dscribe")
        ACSF = None
    if missing:
        raise SystemExit(
            "Missing required package(s): "
            + ", ".join(missing)
            + "\nInstall them in your simulation environment, for example:\n"
            + "  pip install ase dscribe"
        )
    return read, write, ACSF


def load_json_override(value: str | None) -> dict[str, Any]:
    """Load ACSF parameters from a JSON string or JSON file path."""
    if not value:
        return {}

    candidate = Path(value)
    if candidate.exists():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return json.loads(value)


@dataclass(frozen=True)
class VacancySample:
    sample_id: int
    snapshot_id: int
    atom_index: int
    atom_id: int
    deleted_species: str
    x: float
    y: float
    z: float


class Ni3AlLatticeMC:
    """负责系统构建、LAMMPS挂载和川崎交换MC。

    v1 only uses load_mcmd_data() because the validation workflow starts from
    an existing MCMD output instead of generating new lattice-MC snapshots.
    """

    def __init__(self, size: tuple[int, int, int] = (20, 20, 20), potential_path: str | None = None):
        self.size = size
        self.potential_path = potential_path

    def build_l12_supercell(self):
        raise NotImplementedError("v1 starts from an existing mc_final.data file.")

    def run_kawasaki_mc(self, steps: int = 50000, temp: float = 1000.0, burn_in: int = 30000, sample_interval: int = 5000):
        raise NotImplementedError("v1 does not run lattice MC; use load_mcmd_data().")

    def load_mcmd_data(self, data_path: Path):
        read, _, _ = require_dependencies()
        atoms = read(
            data_path,
            format="lammps-data",
            atom_style="atomic",
            Z_of_type=TYPE_TO_Z,
            sort_by_id=True,
        )
        atoms.pbc = True
        return atoms


class VacancyEnvironmentExtractor:
    """负责虚拟空位打靶和 ACSF 特征提取。"""

    def __init__(
        self,
        acsf_parameters: dict[str, Any] | None = None,
        random_seed: int = DEFAULT_RANDOM_SEED,
    ):
        _, _, ACSF = require_dependencies()
        params = dict(DEFAULT_ACSF_PARAMETERS)
        if acsf_parameters:
            params.update(acsf_parameters)
        self.acsf_parameters = params
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        self.acsf = ACSF(**params)

    def _sample_indices(self, atoms, num_samples: int) -> np.ndarray:
        if num_samples > len(atoms):
            raise ValueError(f"num_samples={num_samples} exceeds atom count={len(atoms)}")
        return self.rng.choice(len(atoms), size=num_samples, replace=False)

    @staticmethod
    def _atom_id(atoms, atom_index: int) -> int:
        if "id" in atoms.arrays:
            return int(atoms.arrays["id"][atom_index])
        return atom_index + 1

    def _atom_acsf(self, atoms, atom_index: int) -> np.ndarray:
        arr = np.asarray(self.acsf.create(atoms, centers=[atom_index]))
        if arr.ndim == 1:
            return np.round(arr, decimals=4)
        return np.round(arr[0], decimals=4)

    def virtual_scan_snapshot(self, atoms, num_samples: int = 1000, snapshot_id: int = 0) -> tuple[np.ndarray, np.ndarray, list[VacancySample]]:
        indices = self._sample_indices(atoms, num_samples)
        feature_rows: list[np.ndarray] = []
        labels: list[str] = []
        metadata: list[VacancySample] = []

        for sample_id, atom_index in enumerate(indices):
            symbol = atoms[atom_index].symbol
            position = atoms.positions[atom_index]
            feature_vector = self._atom_acsf(atoms, int(atom_index))
            feature_rows.append(feature_vector)
            labels.append(symbol)
            metadata.append(
                VacancySample(
                    sample_id=sample_id,
                    snapshot_id=snapshot_id,
                    atom_index=int(atom_index),
                    atom_id=self._atom_id(atoms, int(atom_index)),
                    deleted_species=symbol,
                    x=float(position[0]),
                    y=float(position[1]),
                    z=float(position[2]),
                )
            )

            if (sample_id + 1) % 100 == 0 or sample_id + 1 == num_samples:
                print(f"Computed ACSF for {sample_id + 1}/{num_samples} virtual vacancies", flush=True)

        return np.vstack(feature_rows), np.asarray(labels), metadata


def write_metadata_csv(path: Path, metadata: list[VacancySample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(VacancySample.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in metadata:
            writer.writerow(row.__dict__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ACSF descriptors for virtual vacancy environments.")
    parser.add_argument("--input-data", type=Path, default=WORKSPACE_ROOT / "1_MCMD" / "mc_final.data")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--acsf-params-json", default=None, help="JSON string or JSON file path overriding default ACSF parameters.")
    parser.add_argument("--outdir", type=Path, default=SCRIPT_DIR / "data")
    args = parser.parse_args()

    if not args.input_data.exists():
        raise SystemExit(f"Input LAMMPS data file does not exist: {args.input_data}")

    acsf_override = load_json_override(args.acsf_params_json)
    lattice = Ni3AlLatticeMC()
    extractor = VacancyEnvironmentExtractor(acsf_override, random_seed=args.seed)
    _, write, _ = require_dependencies()

    atoms = lattice.load_mcmd_data(args.input_data)
    if len(atoms) != 32000:
        print(f"Warning: expected 32000 atoms, read {len(atoms)} atoms from {args.input_data}", file=sys.stderr)

    features, labels, metadata = extractor.virtual_scan_snapshot(atoms, num_samples=args.num_samples, snapshot_id=0)

    feature_dir = args.outdir / "features"
    trajectory_dir = args.outdir / "trajectories"
    feature_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    np.save(feature_dir / "acsf_matrix.npy", features)
    np.save(feature_dir / "species_labels.npy", labels)
    write_metadata_csv(feature_dir / "sample_metadata.csv", metadata)
    write(trajectory_dir / "snapshot_000.xyz", atoms)

    print(f"Wrote ACSF matrix: {feature_dir / 'acsf_matrix.npy'} shape={features.shape}")
    print(f"Wrote species labels: {feature_dir / 'species_labels.npy'}")
    print(f"Wrote sample metadata: {feature_dir / 'sample_metadata.csv'}")
    print(f"Wrote source snapshot: {trajectory_dir / 'snapshot_000.xyz'}")


if __name__ == "__main__":
    main()
