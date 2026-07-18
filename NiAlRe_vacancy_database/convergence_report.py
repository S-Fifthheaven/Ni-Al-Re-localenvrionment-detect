#!/usr/bin/env python3
"""Summarize database coverage and simple convergence indicators."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, ELEMENTS
from NiAlRe_vacancy_database.io_utils import iter_jsonl, read_json, write_json


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def std(values: list[float]) -> float | None:
    avg = mean(values)
    if avg is None:
        return None
    return math.sqrt(sum((value - avg) ** 2 for value in values) / len(values))


def acsf_distance(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def summarize(manifest: Path, selected_manifest: Path | None = None) -> dict:
    rows = list(iter_jsonl(manifest))
    samples = [read_json(Path(row["sample_json"])) for row in rows if Path(row["sample_json"]).exists()]
    edge_types = Counter()
    refs = []
    sigmas = []
    temp_counts = Counter()
    for sample in samples:
        temp_counts[int(sample["temperature"])] += 1
        for edge in sample["edges"]:
            edge_types[edge.get("bond_type", "unknown")] += 1
            if edge.get("ref") is not None:
                refs.append(float(edge["ref"]))
            if edge.get("sigma") is not None:
                sigmas.append(float(edge["sigma"]))

    acsf_min_distances = []
    if selected_manifest and selected_manifest.exists():
        selected = list(iter_jsonl(selected_manifest))
        fps = [[float(x) for x in row.get("acsf", [])] for row in selected if row.get("acsf")]
        for i, fp in enumerate(fps):
            previous = fps[:i]
            if previous:
                acsf_min_distances.append(min(acsf_distance(fp, old) for old in previous))

    shell_coverage = Counter()
    if selected_manifest and selected_manifest.exists():
        for row in iter_jsonl(selected_manifest):
            s1 = tuple(sum(1 for item in row.get("shell1", []) if item.get("element") == el) for el in ELEMENTS)
            s2 = tuple(sum(1 for item in row.get("shell2", []) if item.get("element") == el) for el in ELEMENTS)
            shell_coverage[(row.get("deleted_element", ""), s1, s2)] += 1

    return {
        "n_samples": len(samples),
        "n_env_hashes": len({sample["env_hash"] for sample in samples}),
        "temperature_counts": dict(sorted(temp_counts.items())),
        "edge_type_counts": dict(sorted(edge_types.items())),
        "ref_mean": mean(refs),
        "ref_std": std(refs),
        "sigma_mean": mean(sigmas),
        "sigma_std": std(sigmas),
        "unique_shell_compositions": len(shell_coverage),
        "mean_selected_min_acsf_distance": mean(acsf_min_distances),
        "new_environment_ratio_threshold": 0.05,
        "notes": "Use this report after each database round; freeze the database when new ACSF coverage and edge-label distributions stabilize.",
    }


def write_summary_csv(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value"])
        for key, value in report.items():
            writer.writerow([key, value])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Ni-Al-Re database convergence report.")
    parser.add_argument("--manifest", default=DEFAULT_CONFIG.root / "05_unbias" / "dataset_manifest.jsonl", type=Path)
    parser.add_argument("--selected-manifest", default=DEFAULT_CONFIG.root / "03_selected" / "selected_env_manifest.jsonl", type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "06_reports", type=Path)
    args = parser.parse_args()

    report = summarize(args.manifest, args.selected_manifest)
    write_json(args.outdir / "convergence_report.json", report)
    write_summary_csv(args.outdir / "convergence_report.csv", report)
    print(f"Wrote convergence report: {args.outdir / 'convergence_report.json'}")


if __name__ == "__main__":
    main()
