#!/usr/bin/env python3
"""Select non-duplicate, chemically diverse vacancy environments."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, ELEMENTS
from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_jsonl


def euclidean(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def composition_key(row: dict) -> tuple:
    s1 = row.get("shell1", [])
    s2 = row.get("shell2", [])
    return tuple([row.get("deleted_element", "")] + [sum(1 for item in s1 if item["element"] == el) for el in ELEMENTS] + [sum(1 for item in s2 if item["element"] == el) for el in ELEMENTS])


def select_novel(rows: list[dict], max_select: int, min_acsf_distance: float, per_composition_limit: int) -> list[dict]:
    selected: list[dict] = []
    selected_fps: list[list[float]] = []
    comp_counts: Counter[tuple] = Counter()

    for row in rows:
        key = composition_key(row)
        if comp_counts[key] >= per_composition_limit:
            continue
        fp = [float(value) for value in row.get("acsf", [])]
        if not fp:
            continue
        min_dist = min((euclidean(fp, old) for old in selected_fps), default=float("inf"))
        if min_dist < min_acsf_distance:
            continue
        out = dict(row)
        out["novelty_min_acsf_distance"] = None if math.isinf(min_dist) else min_dist
        out["composition_key"] = list(key)
        selected.append(out)
        selected_fps.append(fp)
        comp_counts[key] += 1
        if max_select > 0 and len(selected) >= max_select:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Select novel Ni-Al-Re vacancy environments.")
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "03_selected", type=Path)
    parser.add_argument("--max-select", default=100, type=int)
    parser.add_argument("--min-acsf-distance", default=0.05, type=float)
    parser.add_argument("--per-composition-limit", default=5, type=int)
    args = parser.parse_args()

    rows = list(iter_jsonl(args.candidates))
    selected = select_novel(rows, args.max_select, args.min_acsf_distance, args.per_composition_limit)
    out = args.outdir / "selected_env_manifest.jsonl"
    write_jsonl(out, selected)
    print(f"Selected {len(selected)} / {len(rows)} candidate environments: {out}")


if __name__ == "__main__":
    main()

