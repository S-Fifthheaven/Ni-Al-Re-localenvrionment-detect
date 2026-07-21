#!/usr/bin/env python3
"""Scan virtual vacancy candidates and compute ACSF novelty fingerprints."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from NiAlRe_vacancy_database.config import BOND_TYPES, DEFAULT_CONFIG, ELEMENTS, TYPE_TO_Z
from NiAlRe_vacancy_database.io_utils import write_jsonl


def require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("candidate_scan requires numpy. Install it in the analysis environment.") from exc
    return np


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


def signature_key(signature: tuple[Any, ...]) -> str:
    return json.dumps(signature, sort_keys=True, separators=(",", ":"))


def fallback_fingerprint(shell1: list[str], shell2: list[str], distances: list[float]) -> list[float]:
    np = require_numpy()
    counts = [shell1.count(el) / max(1, len(shell1)) for el in ELEMENTS]
    counts.extend(shell2.count(el) / max(1, len(shell2)) for el in ELEMENTS)
    counts.extend([float(np.mean(distances)), float(np.std(distances)), float(np.min(distances)), float(np.max(distances))])
    return [round(value, 6) for value in counts]


def site_type_from_atom_id(atom_id: int) -> str:
    return "B" if atom_id % 4 == 0 else "A"


def is_antisite(site_type: str, element: str) -> bool:
    return (site_type == "A" and element == "Al") or (site_type == "B" and element == "Ni")


def bond_type(left: str, right: str) -> str:
    return "-".join(sorted([left, right]))


def edge_type_counts(atoms, local_indices: list[int], positions, cell, get_distances, cutoff: float = 4.2) -> dict[str, int]:
    counts = {name: 0 for name in BOND_TYPES}
    for pos_i, idx_i in enumerate(local_indices):
        for idx_j in local_indices[pos_i + 1 :]:
            _, dmat = get_distances(positions[idx_i : idx_i + 1], positions[idx_j : idx_j + 1], cell=cell, pbc=True)
            if float(dmat[0, 0]) <= cutoff:
                key = bond_type(atoms[idx_i].symbol, atoms[idx_j].symbol)
                counts[key] = counts.get(key, 0) + 1
    return counts


def discrete_signature(
    vacancy_site_type: str,
    vacancy_atom_type: str,
    shell1_symbols: list[str],
    shell2_symbols: list[str],
    target_edge_counts: dict[str, int],
) -> tuple[Any, ...]:
    return (
        vacancy_site_type,
        vacancy_atom_type,
        tuple(shell1_symbols.count(element) for element in ELEMENTS),
        tuple(shell2_symbols.count(element) for element in ELEMENTS),
        tuple(target_edge_counts.get(edge_type_name, 0) for edge_type_name in BOND_TYPES),
    )


def classify_rare_bins(
    vacancy_site_type: str,
    vacancy_element: str,
    shell1: list[dict[str, Any]],
    shell2: list[dict[str, Any]],
    target_edge_counts: dict[str, int],
) -> list[str]:
    bins: set[str] = set()
    local_shell = shell1 + shell2
    shell1_re = sum(1 for atom in shell1 if atom["element"] == "Re")
    shell2_re = sum(1 for atom in shell2 if atom["element"] == "Re")

    if vacancy_element == "Re":
        bins.add("removed_Re")
    if is_antisite(vacancy_site_type, vacancy_element):
        bins.add(f"removed_{vacancy_element}_{vacancy_site_type}")
    if shell1_re + shell2_re > 0:
        bins.add("near_Re")
    if target_edge_counts.get("Re-Re", 0) > 0:
        bins.add("near_Re_Re_edge")
    if shell1_re >= 2:
        bins.add("high_Re_1NN")
    if shell2_re >= 2:
        bins.add("high_Re_2NN")

    for atom in local_shell:
        element = atom["element"]
        site_type = atom["site_type"]
        if is_antisite(site_type, element):
            bins.add("near_anti")
        if site_type == "A" and element == "Al":
            bins.add("near_Al_A")
        if site_type == "B" and element == "Ni":
            bins.add("near_Ni_B")
    return sorted(bins)


def shell_atom_record(atoms, atom_index: int, distance: float) -> dict[str, Any]:
    atom_id = int(atoms.arrays["id"][atom_index]) if "id" in atoms.arrays else atom_index + 1
    site_type = site_type_from_atom_id(atom_id)
    element = atoms[atom_index].symbol
    return {
        "atom_index": int(atom_index),
        "atom_id": atom_id,
        "element": element,
        "site_type": site_type,
        "is_antisite": is_antisite(site_type, element),
        "distance": float(distance),
    }


def scan_candidates(
    data_path: Path,
    max_candidates: int,
    seed: int,
    discrete_dedupe: bool = True,
    signature_counts: dict[str, int] | None = None,
    signature_cap: int | None = None,
) -> list[dict[str, Any]]:
    np = require_numpy()
    read, get_distances = require_ase()
    atoms = read(data_path, format="lammps-data", atom_style="atomic", Z_of_type=TYPE_TO_Z, sort_by_id=True)
    atoms.pbc = True
    acsf = load_acsf()
    rng = np.random.default_rng(seed)
    indices = np.arange(len(atoms))
    if max_candidates > 0 and max_candidates < len(indices):
        indices = rng.choice(indices, size=max_candidates, replace=False)

    rows: list[dict[str, Any]] = []
    seen_signatures: set[tuple[Any, ...]] = set()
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
        local_indices = shell1_idx + shell2_idx
        atom_id = int(atoms.arrays["id"][idx]) if "id" in atoms.arrays else idx + 1
        vacancy_site_type = site_type_from_atom_id(atom_id)
        target_edge_counts = edge_type_counts(atoms, local_indices, positions, cell, get_distances)
        signature = discrete_signature(
            vacancy_site_type,
            atoms[idx].symbol,
            shell1_symbols,
            shell2_symbols,
            target_edge_counts,
        )
        sig_key = signature_key(signature)
        if discrete_dedupe and signature in seen_signatures:
            continue
        if signature_counts is not None and signature_cap is not None and signature_counts.get(sig_key, 0) >= signature_cap:
            continue

        if acsf is not None:
            fp = np.asarray(acsf.create(atoms, centers=[idx])).reshape(-1)
            fingerprint = np.round(fp, 6).astype(float).tolist()
        else:
            fingerprint = fallback_fingerprint(shell1_symbols, shell2_symbols, [float(distances[i]) for i in shell1_idx + shell2_idx])

        shell1_records = [shell_atom_record(atoms, i, float(distances[i])) for i in shell1_idx]
        shell2_records = [shell_atom_record(atoms, i, float(distances[i])) for i in shell2_idx]
        rare_bins = classify_rare_bins(
            vacancy_site_type,
            atoms[idx].symbol,
            shell1_records,
            shell2_records,
            target_edge_counts,
        )

        summary = {
            "deleted_element": atoms[idx].symbol,
            "shell1_composition": composition(shell1_symbols),
            "shell2_composition": composition(shell2_symbols),
            "shell1_sequence": shell1_symbols,
            "shell2_sequence": shell2_symbols,
            "rare_bins": rare_bins,
            "fingerprint": fingerprint,
        }
        env_hash = stable_hash(summary)
        rows.append(
            {
                "env_hash": env_hash,
                "source_data": str(data_path),
                "atom_index": idx,
                "atom_id": atom_id,
                "vacancy_site_type": vacancy_site_type,
                "deleted_element": atoms[idx].symbol,
                "position": [float(x) for x in center],
                "discrete_signature": list(signature),
                "discrete_signature_key": sig_key,
                "rare_bins": rare_bins,
                "target_edge_type_counts": target_edge_counts,
                "acsf": fingerprint,
                "shell1": shell1_records,
                "shell2": shell2_records,
                "local_composition": composition(shell1_symbols + shell2_symbols),
            }
        )
        seen_signatures.add(signature)
        if (n + 1) % 100 == 0:
            print(f"Scanned {n + 1}/{len(indices)} candidates", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan Ni-Al-Re virtual vacancy candidates.")
    parser.add_argument("--input-data", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "02_candidates", type=Path)
    parser.add_argument("--max-candidates", default=1000, type=int)
    parser.add_argument("--seed", default=20260718, type=int)
    parser.add_argument("--no-discrete-dedupe", action="store_true", help="Keep candidates even when the cheap discrete signature repeats.")
    args = parser.parse_args()

    rows = scan_candidates(args.input_data, args.max_candidates, args.seed, discrete_dedupe=not args.no_discrete_dedupe)
    out = args.outdir / "candidates.jsonl"
    write_jsonl(out, rows)
    print(f"Wrote {len(rows)} candidates: {out}")


if __name__ == "__main__":
    main()
