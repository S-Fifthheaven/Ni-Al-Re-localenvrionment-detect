#!/usr/bin/env python3
"""Build constrained L12 Ni-Al-Re LAMMPS data files.

The occupancy model is fixed by four integers:

    N_A_Re, N_B_Re, N_A_Al, N_B_Ni

where A is the Ni sublattice of L12-Ni3Al and B is the Al sublattice. The atom
ordering is intentionally stable: every conventional L12 cell contributes
three A-site atoms followed by one B-site atom. Therefore atom id % 4 != 0 is
an A site and atom id % 4 == 0 is a B site. The MCMD template relies on this
ordering to restrict swaps to one sublattice.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, ELEMENTS
from NiAlRe_vacancy_database.io_utils import write_json, write_jsonl


@dataclass(frozen=True)
class OccupancyCounts:
    n_total: int
    n_a_sites: int
    n_b_sites: int
    n_re: int
    n_anti: int
    n_a_re: int
    n_b_re: int
    n_a_al: int
    n_b_ni: int
    n_a_ni: int
    n_b_al: int


def require_ase():
    try:
        from ase import Atoms
        from ase.io import write
    except ImportError as exc:
        raise SystemExit("build_initial_nialre_data requires ase.") from exc
    return Atoms, write


def parse_float_list(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def occupancy_counts(
    repetitions: tuple[int, int, int],
    re_at_percent: float,
    re_a_fraction: float,
    anti_percent: float,
    anti_a_fraction: float,
) -> OccupancyCounts:
    n_cells = repetitions[0] * repetitions[1] * repetitions[2]
    n_total = 4 * n_cells
    n_a_sites = 3 * n_cells
    n_b_sites = n_cells
    n_re = round(re_at_percent / 100.0 * n_total)
    n_anti = round(anti_percent / 100.0 * n_total)
    n_a_re = round(re_a_fraction * n_re)
    n_b_re = n_re - n_a_re
    n_a_al = round(anti_a_fraction * n_anti)
    n_b_ni = n_anti - n_a_al
    if n_a_re + n_a_al > n_a_sites:
        raise ValueError("A sublattice occupancy exceeds capacity.")
    if n_b_re + n_b_ni > n_b_sites:
        raise ValueError("B sublattice occupancy exceeds capacity.")
    return OccupancyCounts(
        n_total=n_total,
        n_a_sites=n_a_sites,
        n_b_sites=n_b_sites,
        n_re=n_re,
        n_anti=n_anti,
        n_a_re=n_a_re,
        n_b_re=n_b_re,
        n_a_al=n_a_al,
        n_b_ni=n_b_ni,
        n_a_ni=n_a_sites - n_a_re - n_a_al,
        n_b_al=n_b_sites - n_b_re - n_b_ni,
    )


def case_id(re_at_percent: float, re_a_fraction: float, anti_percent: float, anti_a_fraction: float, seed: int) -> str:
    return (
        f"Re{re_at_percent:g}at_fA{re_a_fraction:g}_"
        f"anti{anti_percent:g}pct_fA{anti_a_fraction:g}_seed{seed}"
    ).replace(".", "p")


def build_l12_atoms(
    repetitions: tuple[int, int, int],
    lattice_constant: float,
    counts: OccupancyCounts,
    seed: int,
):
    Atoms, _ = require_ase()
    rng = np.random.default_rng(seed)
    nx, ny, nz = repetitions
    a = lattice_constant
    positions: list[tuple[float, float, float]] = []
    site_types: list[str] = []

    # Three A sites then one B site per conventional L12 cell. This gives the
    # id%4 sublattice invariant used by the constrained MCMD template.
    a_basis = ((0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))
    b_basis = ((0.0, 0.0, 0.0),)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                origin = np.array([ix, iy, iz], dtype=float)
                for basis in a_basis:
                    positions.append(tuple((origin + np.array(basis)) * a))
                    site_types.append("A")
                for basis in b_basis:
                    positions.append(tuple((origin + np.array(basis)) * a))
                    site_types.append("B")

    symbols = np.array(["Ni" if site == "A" else "Al" for site in site_types], dtype=object)
    a_indices = np.array([i for i, site in enumerate(site_types) if site == "A"], dtype=int)
    b_indices = np.array([i for i, site in enumerate(site_types) if site == "B"], dtype=int)

    a_re = rng.choice(a_indices, size=counts.n_a_re, replace=False) if counts.n_a_re else np.array([], dtype=int)
    b_re = rng.choice(b_indices, size=counts.n_b_re, replace=False) if counts.n_b_re else np.array([], dtype=int)
    symbols[a_re] = "Re"
    symbols[b_re] = "Re"

    a_remaining = np.setdiff1d(a_indices, a_re, assume_unique=False)
    b_remaining = np.setdiff1d(b_indices, b_re, assume_unique=False)
    a_al = rng.choice(a_remaining, size=counts.n_a_al, replace=False) if counts.n_a_al else np.array([], dtype=int)
    b_ni = rng.choice(b_remaining, size=counts.n_b_ni, replace=False) if counts.n_b_ni else np.array([], dtype=int)
    symbols[a_al] = "Al"
    symbols[b_ni] = "Ni"

    atoms = Atoms(symbols=symbols.tolist(), positions=positions, cell=[nx * a, ny * a, nz * a], pbc=True)
    atoms.arrays["site_type"] = np.asarray(site_types, dtype="U1")
    return atoms


def build_one_case(
    outdir: Path,
    repetitions: tuple[int, int, int],
    lattice_constant: float,
    re_at_percent: float,
    re_a_fraction: float,
    anti_percent: float,
    anti_a_fraction: float,
    seed: int,
) -> dict[str, object]:
    _, write = require_ase()
    counts = occupancy_counts(repetitions, re_at_percent, re_a_fraction, anti_percent, anti_a_fraction)
    cid = case_id(re_at_percent, re_a_fraction, anti_percent, anti_a_fraction, seed)
    case_dir = outdir / cid
    case_dir.mkdir(parents=True, exist_ok=True)
    atoms = build_l12_atoms(repetitions, lattice_constant, counts, seed)
    data_path = case_dir / "NiAlRe_initial.data"
    write(data_path, atoms, format="lammps-data", atom_style="atomic", specorder=list(ELEMENTS), units="metal", masses=True)

    metadata = {
        "case_id": cid,
        "data_path": str(data_path),
        "repetitions": list(repetitions),
        "lattice_constant": lattice_constant,
        "re_at_percent": re_at_percent,
        "re_a_fraction": re_a_fraction,
        "anti_percent": anti_percent,
        "anti_a_fraction": anti_a_fraction,
        "seed": seed,
        "counts": asdict(counts),
        "type_map": {"1": "Al", "2": "Ni", "3": "Re"},
        "site_id_rule": "A if atom_id % 4 != 0 else B",
    }
    write_json(case_dir / "initial_metadata.json", metadata)
    return metadata


def iter_grid(
    re_values: Iterable[float],
    re_a_fractions: Iterable[float],
    anti_values: Iterable[float],
    anti_a_fractions: Iterable[float],
    seeds: Iterable[int],
):
    for re_value in re_values:
        for re_a_fraction in re_a_fractions:
            for anti_value in anti_values:
                for anti_a_fraction in anti_a_fractions:
                    for seed in seeds:
                        yield re_value, re_a_fraction, anti_value, anti_a_fraction, seed


def main() -> None:
    cfg = DEFAULT_CONFIG.initial
    parser = argparse.ArgumentParser(description="Build constrained 20x20x20 L12 Ni-Al-Re initial data files.")
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "00_initial_structures", type=Path)
    parser.add_argument("--repetitions", default="20,20,20")
    parser.add_argument("--lattice-constant", default=cfg.lattice_constant, type=float)
    parser.add_argument("--re-at-percent", default=",".join(str(v) for v in cfg.re_at_percent_values))
    parser.add_argument("--re-a-fraction", default=",".join(str(v) for v in cfg.re_a_fractions))
    parser.add_argument("--anti-percent", default=",".join(str(v) for v in cfg.anti_percent_values))
    parser.add_argument("--anti-a-fraction", default=",".join(str(v) for v in cfg.anti_a_fractions))
    parser.add_argument("--seeds", default="20260719")
    args = parser.parse_args()

    repetitions = tuple(parse_int_list(args.repetitions))
    if len(repetitions) != 3:
        raise SystemExit("--repetitions must contain exactly three integers.")

    rows = [
        build_one_case(
            args.outdir,
            repetitions,  # type: ignore[arg-type]
            args.lattice_constant,
            re_value,
            re_a_fraction,
            anti_value,
            anti_a_fraction,
            seed,
        )
        for re_value, re_a_fraction, anti_value, anti_a_fraction, seed in iter_grid(
            parse_float_list(args.re_at_percent),
            parse_float_list(args.re_a_fraction),
            parse_float_list(args.anti_percent),
            parse_float_list(args.anti_a_fraction),
            parse_int_list(args.seeds),
        )
    ]
    manifest = args.outdir / "initial_manifest.jsonl"
    write_jsonl(manifest, rows)
    print(f"Wrote {len(rows)} initial structure(s): {manifest}")


if __name__ == "__main__":
    main()
