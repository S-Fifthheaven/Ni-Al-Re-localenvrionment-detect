#!/usr/bin/env python3
"""Merge unbias trajectories into graph samples for edge regression."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from NiAlRe_vacancy_database.config import ELEMENTS
from NiAlRe_vacancy_database.io_utils import append_jsonl, read_json, write_json
from NiAlRe_vacancy_database.lammps_dump import iter_dump_frames, minimum_image_vector, stress_summary_from_log


STRESS_COLUMNS = ("c_satom[1]", "c_satom[2]", "c_satom[3]", "c_satom[4]", "c_satom[5]", "c_satom[6]")


def von_mises_from_tensor(tensor: np.ndarray) -> float:
    hydro = np.trace(tensor) / 3.0
    dev = tensor - np.eye(3) * hydro
    return float(math.sqrt(1.5 * np.sum(dev * dev)))


def row_position(row: dict[str, float]) -> np.ndarray:
    return np.array([row.get("x", 0.0), row.get("y", 0.0), row.get("z", 0.0)], dtype=float)


def row_stress_tensor(row: dict[str, float]) -> np.ndarray | None:
    if not all(name in row for name in STRESS_COLUMNS):
        return None
    return np.array(
        [
            [row[STRESS_COLUMNS[0]], row[STRESS_COLUMNS[3]], row[STRESS_COLUMNS[4]]],
            [row[STRESS_COLUMNS[3]], row[STRESS_COLUMNS[1]], row[STRESS_COLUMNS[5]]],
            [row[STRESS_COLUMNS[4]], row[STRESS_COLUMNS[5]], row[STRESS_COLUMNS[2]]],
        ],
        dtype=float,
    )


def get_atom_row(frame_atoms: dict[int, dict[str, float]], primary_id: int, fallback_id: int) -> dict[str, float] | None:
    return frame_atoms.get(primary_id) or frame_atoms.get(fallback_id)


def graphml_safe(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def write_graphml(path: Path, graph: dict[str, Any]) -> None:
    try:
        import networkx as nx
    except ImportError:
        return
    g = nx.Graph()
    for node in graph["nodes"]:
        g.add_node(str(node["atom_id_after_delete"]), **{key: graphml_safe(value) for key, value in node.items()})
    for edge in graph["edges"]:
        g.add_edge(
            str(edge["source_atom_id_after_delete"]),
            str(edge["target_atom_id_after_delete"]),
            **{key: graphml_safe(value) for key, value in edge.items()},
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(g, path)


def postprocess(input_path: Path) -> dict[str, Any]:
    payload = read_json(input_path)
    run_dir = Path(payload.get("run_dir", input_path.parent))
    env_hash = payload["env_hash"]
    temp = int(payload["temperature"])
    graph = read_json(run_dir / payload["local_graph"])
    dump_path = run_dir / payload["dump_file"]
    log_path = run_dir / payload["log_file"]
    if not dump_path.exists():
        raise SystemExit(f"Dump file does not exist: {dump_path}")

    edge_distances: dict[int, list[float]] = defaultdict(list)
    edge_sigma_nn: dict[int, list[float]] = defaultdict(list)
    edge_shear: dict[int, list[float]] = defaultdict(list)
    node_hydro: dict[int, list[float]] = defaultdict(list)
    node_vm: dict[int, list[float]] = defaultdict(list)
    n_frames = 0

    for frame in iter_dump_frames(dump_path):
        n_frames += 1
        for node_idx, node in enumerate(graph["nodes"]):
            row = get_atom_row(frame.atoms, int(node["atom_id"]), int(node["atom_id_after_delete"]))
            if row is None:
                continue
            tensor = row_stress_tensor(row)
            if tensor is not None:
                hydro = float(np.trace(tensor) / 3.0)
                node_hydro[node_idx].append(hydro)
                node_vm[node_idx].append(von_mises_from_tensor(tensor))

        for edge_idx, edge in enumerate(graph["edges"]):
            left = get_atom_row(frame.atoms, int(edge["source_atom_id"]), int(edge["source_atom_id_after_delete"]))
            right = get_atom_row(frame.atoms, int(edge["target_atom_id"]), int(edge["target_atom_id_after_delete"]))
            if left is None or right is None:
                continue
            delta = minimum_image_vector(row_position(right) - row_position(left), frame.bounds)
            length = float(np.linalg.norm(delta))
            if length <= 0:
                continue
            nvec = delta / length
            edge_distances[edge_idx].append(length)

            stress_l = row_stress_tensor(left)
            stress_r = row_stress_tensor(right)
            if stress_l is not None and stress_r is not None:
                avg = 0.5 * (stress_l + stress_r)
                sigma_nn = float(nvec @ avg @ nvec)
                traction = avg @ nvec
                shear = float(np.linalg.norm(traction - sigma_nn * nvec))
                edge_sigma_nn[edge_idx].append(sigma_nn)
                edge_shear[edge_idx].append(shear)

    for node_idx, node in enumerate(graph["nodes"]):
        node["local_hydrostatic_stress_avg"] = float(np.mean(node_hydro[node_idx])) if node_hydro[node_idx] else 0.0
        node["local_von_mises_stress_avg"] = float(np.mean(node_vm[node_idx])) if node_vm[node_idx] else 0.0

    for edge_idx, edge in enumerate(graph["edges"]):
        distances = edge_distances[edge_idx]
        edge["ref"] = float(np.mean(distances)) if distances else None
        edge["sigma"] = float(np.std(distances)) if distances else None
        edge["distance"] = edge["ref"]
        edge["sigma_nn"] = float(np.mean(edge_sigma_nn[edge_idx])) if edge_sigma_nn[edge_idx] else None
        edge["shear_magnitude"] = float(np.mean(edge_shear[edge_idx])) if edge_shear[edge_idx] else None

    graph_attrs = stress_summary_from_log(log_path)
    sample = {
        "env_hash": env_hash,
        "temperature": temp,
        "source_case": str(run_dir.parent),
        "n_frames": n_frames,
        "graph_attributes": graph_attrs,
        "nodes": graph["nodes"],
        "edges": graph["edges"],
    }

    out_dir = run_dir / payload.get("output_dir", "graphs")
    out_json = out_dir / f"sample_{env_hash[:16]}_{temp}K.json"
    out_graphml = out_dir / f"sample_{env_hash[:16]}_{temp}K.graphml"
    write_json(out_json, sample)
    write_graphml(out_graphml, sample)

    manifest_row = {
        "env_hash": env_hash,
        "temperature": temp,
        "sample_json": str(out_json),
        "sample_graphml": str(out_graphml),
        "n_nodes": len(sample["nodes"]),
        "n_edges": len(sample["edges"]),
        "n_frames": n_frames,
    }
    append_jsonl(run_dir.parents[1] / "dataset_manifest.jsonl", [manifest_row])

    summary_csv = run_dir.parents[1] / "dataset_summary.csv"
    exists = summary_csv.exists()
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_row))
        if not exists:
            writer.writeheader()
        writer.writerow(manifest_row)
    return manifest_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Postprocess one Ni-Al-Re unbias run into a graph sample.")
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    row = postprocess(args.input)
    print(f"Wrote graph sample: {row['sample_json']}")


if __name__ == "__main__":
    main()

