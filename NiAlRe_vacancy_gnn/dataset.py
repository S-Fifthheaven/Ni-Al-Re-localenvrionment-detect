#!/usr/bin/env python3
"""Read frozen Ni-Al-Re graph samples as PyTorch Geometric Data objects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


ELEMENTS = ("Ni", "Al", "Re")
BOND_TYPES = ("Al-Al", "Al-Ni", "Al-Re", "Ni-Ni", "Ni-Re", "Re-Re")


def iter_jsonl(path: Path) -> Iterable[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def one_hot(value: str, choices: tuple[str, ...]) -> list[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def node_features(node: dict) -> list[float]:
    comp = node.get("local_composition", {})
    return (
        [float(x) for x in node.get("element_onehot", one_hot(node.get("element", ""), ELEMENTS))]
        + [1.0 if node.get("shell") == "1NN" else 0.0]
        + [float(x) for x in node.get("relative_position_to_vacancy", [0.0, 0.0, 0.0])]
        + [float(node.get("distance_to_vacancy", 0.0))]
        + [float(comp.get(el, 0.0)) for el in ELEMENTS]
        + [float(node.get("local_hydrostatic_stress_avg", 0.0)), float(node.get("local_von_mises_stress_avg", 0.0))]
    )


def edge_features(edge: dict) -> list[float]:
    return (
        [float(edge.get("initial_bond_length", 0.0))]
        + [float(x) for x in edge.get("bond_direction_unit_vector", [0.0, 0.0, 0.0])]
        + one_hot(edge.get("bond_type", ""), BOND_TYPES)
        + [float(edge.get("sigma_nn") or 0.0), float(edge.get("shear_magnitude") or 0.0)]
    )


def graph_features(sample: dict) -> list[float]:
    attrs = sample.get("graph_attributes", {})
    tensor = np.asarray(attrs.get("global_cauchy_stress_tensor", np.zeros((3, 3))), dtype=float)
    return (
        [float(sample.get("temperature", 0.0)) / 1400.0]
        + [float(attrs.get("hydrostatic_stress", 0.0))]
        + [float(tensor[0, 0]), float(tensor[1, 1]), float(tensor[2, 2]), float(tensor[0, 1]), float(tensor[0, 2]), float(tensor[1, 2])]
    )


def load_graph_sample(path: Path):
    try:
        import torch
        from torch_geometric.data import Data
    except ImportError as exc:
        raise SystemExit("Training requires torch and torch_geometric.") from exc

    sample = json.loads(Path(path).read_text(encoding="utf-8"))
    nodes = sample["nodes"]
    edges = [edge for edge in sample["edges"] if edge.get("ref") is not None and edge.get("sigma") is not None]
    id_to_row = {int(node["atom_id_after_delete"]): i for i, node in enumerate(nodes)}

    x = torch.tensor([node_features(node) for node in nodes], dtype=torch.float32)
    edge_index_rows = []
    edge_attr_rows = []
    y_rows = []
    for edge in edges:
        src = id_to_row.get(int(edge["source_atom_id_after_delete"]))
        dst = id_to_row.get(int(edge["target_atom_id_after_delete"]))
        if src is None or dst is None:
            continue
        feat = edge_features(edge)
        target = [float(edge["ref"]), float(edge["sigma"])]
        edge_index_rows.extend([[src, dst], [dst, src]])
        edge_attr_rows.extend([feat, feat])
        y_rows.extend([target, target])

    if not edge_index_rows:
        raise ValueError(f"Sample has no labeled edges: {path}")

    edge_index = torch.tensor(edge_index_rows, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr_rows, dtype=torch.float32)
    y = torch.tensor(y_rows, dtype=torch.float32)
    graph_x = torch.tensor([graph_features(sample)], dtype=torch.float32)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, graph_x=graph_x)
    data.env_hash = sample["env_hash"]
    data.temperature = int(sample["temperature"])
    data.sample_path = str(path)
    return data


def load_manifest(manifest: Path) -> list:
    samples = []
    for row in iter_jsonl(manifest):
        path = Path(row["sample_json"])
        if path.exists():
            samples.append(load_graph_sample(path))
    if not samples:
        raise ValueError(f"No graph samples were loaded from manifest: {manifest}")
    return samples

