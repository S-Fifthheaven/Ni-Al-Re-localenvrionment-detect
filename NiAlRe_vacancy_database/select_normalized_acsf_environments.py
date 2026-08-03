#!/usr/bin/env python3
"""Select vacancy environments with feature-wise standardized ACSF distances."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, ELEMENTS
from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_json, write_jsonl


def euclidean(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(left, right)))


def composition_key(row: dict[str, Any]) -> tuple[Any, ...]:
    shell1 = row.get("shell1", [])
    shell2 = row.get("shell2", [])
    return tuple(
        [row.get("vacancy_site_type", ""), row.get("deleted_element", "")]
        + [sum(1 for item in shell1 if item.get("element") == element) for element in ELEMENTS]
        + [sum(1 for item in shell2 if item.get("element") == element) for element in ELEMENTS]
    )


def rare_bin_key(row: dict[str, Any]) -> str:
    bins = row.get("rare_bins", [])
    return "|".join(sorted(str(item) for item in bins)) if bins else "common"


def load_rows_with_acsf(path: Path) -> tuple[list[dict[str, Any]], int, int, int]:
    rows: list[dict[str, Any]] = []
    n_total = 0
    n_missing_acsf = 0
    n_bad_length = 0
    expected_dim: int | None = None

    for row in iter_jsonl(path):
        n_total += 1
        acsf = [float(value) for value in row.get("acsf", [])]
        if not acsf:
            n_missing_acsf += 1
            continue
        if expected_dim is None:
            expected_dim = len(acsf)
        if len(acsf) != expected_dim:
            n_bad_length += 1
            continue
        out = dict(row)
        out["_acsf_raw_float"] = acsf
        rows.append(out)
    return rows, n_total, n_missing_acsf, n_bad_length


def feature_stats(rows: list[dict[str, Any]]) -> tuple[list[float], list[float], list[float]]:
    if not rows:
        return [], [], []

    n = len(rows)
    dim = len(rows[0]["_acsf_raw_float"])
    means = [0.0] * dim
    for row in rows:
        for idx, value in enumerate(row["_acsf_raw_float"]):
            means[idx] += value
    means = [value / n for value in means]

    variances = [0.0] * dim
    for row in rows:
        for idx, value in enumerate(row["_acsf_raw_float"]):
            diff = value - means[idx]
            variances[idx] += diff * diff
    stds = [math.sqrt(value / max(1, n - 1)) for value in variances]
    safe_stds = [std if std > 0.0 else 1.0 for std in stds]
    return means, stds, safe_stds


def attach_standardized_acsf(
    rows: list[dict[str, Any]],
    means: list[float],
    safe_stds: list[float],
    precision: int,
) -> list[dict[str, Any]]:
    standardized_rows: list[dict[str, Any]] = []
    for row in rows:
        raw = row.pop("_acsf_raw_float")
        standardized = [(value - means[idx]) / safe_stds[idx] for idx, value in enumerate(raw)]
        out = dict(row)
        out["acsf_standardized"] = [round(value, precision) for value in standardized]
        out["acsf_distance_metric"] = "l2_euclidean_on_featurewise_standardized_acsf"
        out["composition_key"] = list(composition_key(row))
        out["rare_bin_key"] = rare_bin_key(row)
        standardized_rows.append(out)
    return standardized_rows


def closest_distance(acsf_standardized: list[float], selected: list[list[float]]) -> float:
    return min((euclidean(acsf_standardized, old) for old in selected), default=float("inf"))


def select_rows(
    rows: list[dict[str, Any]],
    min_standardized_distance: float,
    max_select: int,
    per_composition_limit: int,
    per_rare_bin_limit: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    selected_fps: list[list[float]] = []
    composition_counts: Counter[tuple[Any, ...]] = Counter()
    rare_bin_counts: Counter[str] = Counter()

    for row in rows:
        fp = row["acsf_standardized"]
        comp_key = tuple(row["composition_key"])
        rare_key = str(row["rare_bin_key"])
        if per_composition_limit > 0 and composition_counts[comp_key] >= per_composition_limit:
            continue
        if per_rare_bin_limit > 0 and rare_bin_counts[rare_key] >= per_rare_bin_limit:
            continue

        nearest = closest_distance(fp, selected_fps)
        if nearest < min_standardized_distance:
            continue

        out = dict(row)
        out["novelty_min_standardized_acsf_distance"] = None if math.isinf(nearest) else nearest
        selected.append(out)
        selected_fps.append(fp)
        composition_counts[comp_key] += 1
        rare_bin_counts[rare_key] += 1
        if max_select > 0 and len(selected) >= max_select:
            break
    return selected


def write_preview(path: Path, rows: list[dict[str, Any]], preview_count: int, vector_items: int) -> None:
    preview = []
    for row in rows[:preview_count]:
        preview.append(
            {
                "env_hash": row.get("env_hash"),
                "deleted_element": row.get("deleted_element"),
                "vacancy_site_type": row.get("vacancy_site_type"),
                "acsf_standardized_first_values": row.get("acsf_standardized", [])[:vector_items],
                "composition_key": row.get("composition_key"),
                "rare_bins": row.get("rare_bins", []),
            }
        )
    write_json(path, preview)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardize ACSF by feature dimension and select diverse Ni-Al-Re vacancy environments.")
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "03_selected_standardized_acsf", type=Path)
    parser.add_argument("--min-standardized-acsf-distance", default=5.0, type=float)
    parser.add_argument("--max-select", default=1000, type=int)
    parser.add_argument("--per-composition-limit", default=10, type=int)
    parser.add_argument("--per-rare-bin-limit", default=0, type=int, help="0 disables rare-bin caps.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before selection to avoid manifest-order bias.")
    parser.add_argument("--seed", default=20260731, type=int)
    parser.add_argument("--preview-count", default=5, type=int)
    parser.add_argument("--preview-vector-items", default=12, type=int)
    parser.add_argument("--standardized-precision", default=8, type=int)
    parser.add_argument("--write-standardized-pool", action="store_true", help="Also write all standardized rows. This can be large.")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    raw_rows, n_total, n_missing_acsf, n_bad_length = load_rows_with_acsf(args.candidates)
    means, stds, safe_stds = feature_stats(raw_rows)
    rows = attach_standardized_acsf(raw_rows, means, safe_stds, args.standardized_precision)
    if args.shuffle:
        random.Random(args.seed).shuffle(rows)

    selected = select_rows(
        rows,
        min_standardized_distance=args.min_standardized_acsf_distance,
        max_select=args.max_select,
        per_composition_limit=args.per_composition_limit,
        per_rare_bin_limit=args.per_rare_bin_limit,
    )

    selected_path = args.outdir / "selected_env_manifest.jsonl"
    preview_path = args.outdir / "acsf_standardized_preview.json"
    stats_path = args.outdir / "acsf_feature_standardization.json"
    summary_path = args.outdir / "selection_summary.json"
    write_jsonl(selected_path, selected)
    write_preview(preview_path, rows, args.preview_count, args.preview_vector_items)
    write_json(
        stats_path,
        {
            "n_features": len(means),
            "mean": means,
            "std": stds,
            "safe_std": safe_stds,
            "standardization": "X_standardized[:, k] = (X[:, k] - mean_k) / std_k",
        },
    )
    if args.write_standardized_pool:
        write_jsonl(args.outdir / "standardized_env_database.jsonl", rows)

    summary = {
        "input": str(args.candidates),
        "n_input_rows": n_total,
        "n_rows_with_acsf": len(rows),
        "n_missing_or_zero_acsf": n_missing_acsf,
        "n_bad_acsf_length": n_bad_length,
        "n_acsf_features": len(means),
        "n_selected": len(selected),
        "min_standardized_acsf_distance": args.min_standardized_acsf_distance,
        "max_select": args.max_select,
        "per_composition_limit": args.per_composition_limit,
        "per_rare_bin_limit": args.per_rare_bin_limit,
        "shuffle": args.shuffle,
        "seed": args.seed,
        "distance_metric": "l2_euclidean_on_featurewise_standardized_acsf",
        "selected_manifest": str(selected_path),
        "preview": str(preview_path),
        "feature_standardization": str(stats_path),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
