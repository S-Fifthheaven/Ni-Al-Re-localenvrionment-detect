#!/usr/bin/env python3
"""Scan virtual vacancy candidates and compute ACSF novelty fingerprints."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, ELEMENTS, TYPE_TO_Z
from NiAlRe_vacancy_database.io_utils import write_jsonl


def require_ase():
    try:
        from ase.geometry import get_distances
        from ase.io import read
    except ImportError as exc:
        raise SystemExit("candidate_scan requires ase. Install it in the analysis environment.") from exc
    return read, get_distances


def load_acsf():
    try:
        from dscribe.descriptors import ACSF
    except ImportError:
        return None
    cfg = DEFAULT_CONFIG.acsf
    return ACSF(
        species=list(ELEMENTS),
        r_cut=cfg.r_cut,
        g2_params=[list(row) for row in cfg.g2_params],
        g4_params=[list(row) for row in cfg.g4_params],
        periodic=True,
    )


def one_hot(symbol: str) -> list[int]:
    return [1 if symbol == element else 0 for element in ELEMENTS]


def composition(symbols: list[str]) -> dict[str, float]:
    counts = Counter(symbols)
    total = max(1, len(symbols))
    return {element: counts.get(element, 0) / total for element in ELEMENTS}


def stable_hash(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fallback_fingerprint(shell1: list[str], shell2: list[str], distances: list[float]) -> list[float]:
    counts = [shell1.count(el) / max(1, len(shell1)) for el in ELEMENTS]
    counts.extend(shell2.count(el) / max(1, len(shell2)) for el in ELEMENTS)
    counts.extend([float(np.mean(distances)), float(np.std(distances)), float(np.min(distances)), float(np.max(distances))])
    return [round(value, 6) for value in counts]


def scan_candidates(data_path: Path, max_candidates: int, seed: int) -> list[dict[str, Any]]:
    read, get_distances = require_ase()
    atoms = read(data_path, format="lammps-data", atom_style="atomic", Z_of_type=TYPE_TO_Z, sort_by_id=True)
    atoms.pbc = True
    acsf = load_acsf()
    rng = np.random.default_rng(seed)
    indices = np.arange(len(atoms))
    if max_candidates > 0 and max_candidates < len(indices):
        indices = rng.choice(indices, size=max_candidates, replace=False)

    rows: list[dict[str, Any]] = []
    positions = atoms.positions
    cell = atoms.cell
    for n, idx in enumerate(indices):
        idx = int(idx)
        center = positions[idx]
        _, dmat = get_distances(center[None, :], positions, cell=cell, pbc=True)
        distances = dmat[0]
        order = [int(i) for i in np.argsort(distances) if int(i) != idx]
        shell1_idx = order[: DEFAULT_CONFIG.acsf.shell1_count]
        shell2_idx = order[
            DEFAULT_CONFIG.acsf.shell1_count : DEFAULT_CONFIG.acsf.shell1_count + DEFAULT_CONFIG.acsf.shell2_count
        ]
        shell1_symbols = [atoms[i].symbol for i in shell1_idx]
        shell2_symbols = [atoms[i].symbol for i in shell2_idx]
        if acsf is not None:
            fp = np.asarray(acsf.create(atoms, centers=[idx])).reshape(-1)
            fingerprint = np.round(fp, 6).astype(float).tolist()
        else:
            fingerprint = fallback_fingerprint(shell1_symbols, shell2_symbols, [float(distances[i]) for i in shell1_idx + shell2_idx])

        summary = {
            "deleted_element": atoms[idx].symbol,
            "shell1_composition": composition(shell1_symbols),
            "shell2_composition": composition(shell2_symbols),
            "shell1_sequence": shell1_symbols,
            "shell2_sequence": shell2_symbols,
            "fingerprint": fingerprint,
        }
        env_hash = stable_hash(summary)
        rows.append(
            {
                "env_hash": env_hash,
                "source_data": str(data_path),
                "atom_index": idx,
                "atom_id": int(atoms.arrays["id"][idx]) if "id" in atoms.arrays else idx + 1,
                "deleted_element": atoms[idx].symbol,
                "position": [float(x) for x in center],
                "acsf": fingerprint,
                "shell1": [
                    {"atom_index": int(i), "element": atoms[i].symbol, "distance": float(distances[i])}
                    for i in shell1_idx
                ],
                "shell2": [
                    {"atom_index": int(i), "element": atoms[i].symbol, "distance": float(distances[i])}
                    for i in shell2_idx
                ],
                "local_composition": composition(shell1_symbols + shell2_symbols),
            }
        )
        if (n + 1) % 100 == 0:
            print(f"Scanned {n + 1}/{len(indices)} candidates", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan Ni-Al-Re virtual vacancy candidates.")
    parser.add_argument("--input-data", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "02_candidates", type=Path)
    parser.add_argument("--max-candidates", default=1000, type=int)
    parser.add_argument("--seed", default=20260718, type=int)
    args = parser.parse_args()

    rows = scan_candidates(args.input_data, args.max_candidates, args.seed)
    out = args.outdir / "candidates.jsonl"
    write_jsonl(out, rows)
    print(f"Wrote {len(rows)} candidates: {out}")


if __name__ == "__main__":
    main()

