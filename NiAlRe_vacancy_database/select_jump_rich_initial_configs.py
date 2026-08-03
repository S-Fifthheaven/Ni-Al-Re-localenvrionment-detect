#!/usr/bin/env python3
"""Select high-temperature pilot vacancy cases with rich one-hop environments."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from NiAlRe_vacancy_database.config import DEFAULT_CONFIG, ELEMENTS
from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_json, write_jsonl


RE_RICH_BINS = {"near_Re", "high_Re_1NN", "high_Re_2NN", "near_Re_Re_edge"}
ANTI_RICH_BINS = {"near_anti", "near_Al_A", "near_Ni_B", "removed_Ni_B", "removed_Al_A"}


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


def rare_bins(row: dict[str, Any]) -> set[str]:
    return {str(item) for item in row.get("rare_bins", [])}


class RunningStats:
    def __init__(self) -> None:
        self.n = 0
        self.mean: list[float] = []
        self.m2: list[float] = []

    def update(self, values: list[float]) -> None:
        if not self.mean:
            self.mean = [0.0] * len(values)
            self.m2 = [0.0] * len(values)
        if len(values) != len(self.mean):
            return
        self.n += 1
        for idx, value in enumerate(values):
            delta = value - self.mean[idx]
            self.mean[idx] += delta / self.n
            delta2 = value - self.mean[idx]
            self.m2[idx] += delta * delta2

    @property
    def std(self) -> list[float]:
        if self.n <= 1:
            return [1.0] * len(self.mean)
        return [math.sqrt(value / (self.n - 1)) for value in self.m2]

    @property
    def safe_std(self) -> list[float]:
        return [value if value > 0.0 else 1.0 for value in self.std]


def read_acsf(row: dict[str, Any]) -> list[float]:
    return [float(value) for value in row.get("acsf", [])]


def standardized_acsf(row: dict[str, Any], mean: list[float], safe_std: list[float]) -> list[float]:
    acsf = read_acsf(row)
    if len(acsf) != len(mean):
        return []
    return [(value - mean[idx]) / safe_std[idx] for idx, value in enumerate(acsf)]


def compute_feature_stats(raw_env_db: Path) -> RunningStats:
    stats = RunningStats()
    for row in iter_jsonl(raw_env_db):
        acsf = read_acsf(row)
        if acsf:
            stats.update(acsf)
    if stats.n == 0:
        raise SystemExit(f"No ACSF rows found in {raw_env_db}")
    return stats


def source_data_key(value: Any) -> str:
    return str(value)


def build_raw_index(
    raw_env_db: Path,
    mean: list[float],
    safe_std: list[float],
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, dict[str, Any]]]:
    raw_index: dict[tuple[str, int], dict[str, Any]] = {}
    source_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"composition_keys": set(), "rare_bins": set(), "n_envs": 0}
    )

    for row in iter_jsonl(raw_env_db):
        acsf_std = standardized_acsf(row, mean, safe_std)
        if not acsf_std:
            continue
        source_data = source_data_key(row.get("source_data", ""))
        atom_id = int(row.get("atom_id", -1))
        comp_key = composition_key(row)
        rbins = rare_bins(row)
        compact = {
            "env_hash": row.get("env_hash"),
            "source_config": row.get("source_config", ""),
            "source_data": source_data,
            "atom_id": atom_id,
            "deleted_element": row.get("deleted_element", ""),
            "vacancy_site_type": row.get("vacancy_site_type", ""),
            "composition_key": comp_key,
            "rare_bins": rbins,
            "acsf_standardized": acsf_std,
        }
        raw_index[(source_data, atom_id)] = compact
        source_stats[source_data]["composition_keys"].add(comp_key)
        source_stats[source_data]["rare_bins"].update(rbins)
        source_stats[source_data]["n_envs"] += 1
    return raw_index, source_stats


def acsf_spread(rows: list[dict[str, Any]]) -> float:
    if len(rows) <= 1:
        return 0.0
    dim = len(rows[0]["acsf_standardized"])
    center = [0.0] * dim
    for row in rows:
        for idx, value in enumerate(row["acsf_standardized"]):
            center[idx] += float(value)
    center = [value / len(rows) for value in center]
    return sum(euclidean(row["acsf_standardized"], center) for row in rows) / len(rows)


def source_snapshot_diversity_bonus(source_stat: dict[str, Any]) -> float:
    n_comp = len(source_stat.get("composition_keys", set()))
    n_rare = len(source_stat.get("rare_bins", set()))
    return min(10.0, 0.1 * n_comp + float(n_rare))


def reachable_envs(candidate: dict[str, Any], raw_index: dict[tuple[str, int], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[int]]:
    source_data = source_data_key(candidate.get("source_data", ""))
    found: list[dict[str, Any]] = []
    missing_atom_ids: list[int] = []
    seen_atom_ids: set[int] = set()
    for item in candidate.get("shell1", []):
        if "atom_id" not in item:
            continue
        atom_id = int(item["atom_id"])
        if atom_id in seen_atom_ids:
            continue
        seen_atom_ids.add(atom_id)
        env = raw_index.get((source_data, atom_id))
        if env is None:
            missing_atom_ids.append(atom_id)
            continue
        found.append(env)
    return found, missing_atom_ids


def score_candidate(
    candidate: dict[str, Any],
    raw_index: dict[tuple[str, int], dict[str, Any]],
    source_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    reach, missing = reachable_envs(candidate, raw_index)
    comp_keys = {row["composition_key"] for row in reach}
    rbins: set[str] = set()
    n_re_rich = 0
    n_anti_rich = 0
    for row in reach:
        row_bins = set(row["rare_bins"])
        rbins.update(row_bins)
        if row_bins & RE_RICH_BINS:
            n_re_rich += 1
        if row_bins & ANTI_RICH_BINS:
            n_anti_rich += 1
    spread = acsf_spread(reach)
    source_data = source_data_key(candidate.get("source_data", ""))
    bonus = source_snapshot_diversity_bonus(source_stats.get(source_data, {}))
    score = (
        3.0 * len(comp_keys)
        + 2.0 * len(rbins)
        + 2.0 * n_re_rich
        + 1.5 * n_anti_rich
        + spread
        + bonus
    )

    out = dict(candidate)
    out["jump_rich_score"] = score
    out["n_reachable_envs"] = len(reach)
    out["missing_reachable_atom_ids"] = missing
    out["n_missing_reachable_envs"] = len(missing)
    out["n_unique_reachable_composition_keys"] = len(comp_keys)
    out["reachable_composition_keys"] = [list(key) for key in sorted(comp_keys, key=str)]
    out["n_unique_reachable_rare_bins"] = len(rbins)
    out["reachable_rare_bins"] = sorted(rbins)
    out["n_reachable_re_rich"] = n_re_rich
    out["n_reachable_anti_rich"] = n_anti_rich
    out["reachable_acsf_spread"] = spread
    out["source_snapshot_diversity_bonus"] = bonus
    return out


def marginal_gain(candidate: dict[str, Any], covered_comp: set[tuple[Any, ...]], covered_rare: set[str]) -> tuple[float, int, int, float]:
    comp_keys = {tuple(key) for key in candidate.get("reachable_composition_keys", [])}
    rbins = set(candidate.get("reachable_rare_bins", []))
    new_comp = len(comp_keys - covered_comp)
    new_rare = len(rbins - covered_rare)
    gain = 1000.0 * new_rare + 100.0 * new_comp + float(candidate.get("jump_rich_score", 0.0))
    return gain, new_rare, new_comp, float(candidate.get("jump_rich_score", 0.0))


def select_greedy(
    scored: list[dict[str, Any]],
    target_count: int,
    max_per_source_config: int,
    max_per_source_data: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    selected_hashes: set[str] = set()
    source_config_counts: Counter[str] = Counter()
    source_data_counts: Counter[str] = Counter()
    covered_comp: set[tuple[Any, ...]] = set()
    covered_rare: set[str] = set()

    def try_select(enforce_source_config: bool) -> None:
        nonlocal covered_comp, covered_rare
        while len(selected) < target_count:
            best: dict[str, Any] | None = None
            best_key: tuple[float, int, int, float, str] | None = None
            for candidate in scored:
                env_hash = str(candidate.get("env_hash", ""))
                if env_hash in selected_hashes:
                    continue
                source_config = str(candidate.get("source_config", ""))
                source_data = source_data_key(candidate.get("source_data", ""))
                if source_data_counts[source_data] >= max_per_source_data:
                    continue
                if enforce_source_config and source_config_counts[source_config] >= max_per_source_config:
                    continue
                gain, new_rare, new_comp, score = marginal_gain(candidate, covered_comp, covered_rare)
                key = (gain, new_rare, new_comp, score, env_hash)
                if best_key is None or key > best_key:
                    best = candidate
                    best_key = key
            if best is None:
                break
            selected.append(best)
            selected_hashes.add(str(best.get("env_hash", "")))
            source_config_counts[str(best.get("source_config", ""))] += 1
            source_data_counts[source_data_key(best.get("source_data", ""))] += 1
            covered_comp.update(tuple(key) for key in best.get("reachable_composition_keys", []))
            covered_rare.update(str(item) for item in best.get("reachable_rare_bins", []))

    try_select(enforce_source_config=True)
    if len(selected) < target_count:
        try_select(enforce_source_config=False)
    return selected


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "env_hash",
        "source_config",
        "source_data",
        "deleted_element",
        "vacancy_site_type",
        "atom_id",
        "n_reachable_envs",
        "n_missing_reachable_envs",
        "n_unique_reachable_composition_keys",
        "n_unique_reachable_rare_bins",
        "reachable_rare_bins",
        "n_reachable_re_rich",
        "n_reachable_anti_rich",
        "reachable_acsf_spread",
        "source_snapshot_diversity_bonus",
        "jump_rich_score",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "env_hash": row.get("env_hash"),
                    "source_config": row.get("source_config", ""),
                    "source_data": row.get("source_data", ""),
                    "deleted_element": row.get("deleted_element", ""),
                    "vacancy_site_type": row.get("vacancy_site_type", ""),
                    "atom_id": row.get("atom_id", ""),
                    "n_reachable_envs": row.get("n_reachable_envs", 0),
                    "n_missing_reachable_envs": row.get("n_missing_reachable_envs", 0),
                    "n_unique_reachable_composition_keys": row.get("n_unique_reachable_composition_keys", 0),
                    "n_unique_reachable_rare_bins": row.get("n_unique_reachable_rare_bins", 0),
                    "reachable_rare_bins": "|".join(row.get("reachable_rare_bins", [])),
                    "n_reachable_re_rich": row.get("n_reachable_re_rich", 0),
                    "n_reachable_anti_rich": row.get("n_reachable_anti_rich", 0),
                    "reachable_acsf_spread": row.get("reachable_acsf_spread", 0.0),
                    "source_snapshot_diversity_bonus": row.get("source_snapshot_diversity_bonus", 0.0),
                    "jump_rich_score": row.get("jump_rich_score", 0.0),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Select jump-rich high-temperature pilot vacancy initial configurations.")
    parser.add_argument("--raw-env-db", required=True, type=Path)
    parser.add_argument("--candidate-selected", required=True, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_CONFIG.root / "03_selected_jump_rich8", type=Path)
    parser.add_argument("--target-count", default=8, type=int)
    parser.add_argument("--max-per-source-config", default=2, type=int)
    parser.add_argument("--max-per-source-data", default=1, type=int)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    feature_stats = compute_feature_stats(args.raw_env_db)
    raw_index, source_stats = build_raw_index(args.raw_env_db, feature_stats.mean, feature_stats.safe_std)
    candidates = list(iter_jsonl(args.candidate_selected))
    scored = [
        score_candidate(candidate, raw_index, source_stats)
        for candidate in candidates
    ]
    scored.sort(
        key=lambda row: (
            float(row.get("jump_rich_score", 0.0)),
            int(row.get("n_unique_reachable_rare_bins", 0)),
            int(row.get("n_unique_reachable_composition_keys", 0)),
            str(row.get("env_hash", "")),
        ),
        reverse=True,
    )
    selected = select_greedy(
        scored,
        target_count=args.target_count,
        max_per_source_config=args.max_per_source_config,
        max_per_source_data=args.max_per_source_data,
    )

    selected_path = args.outdir / "selected_env_manifest.jsonl"
    csv_path = args.outdir / "jump_rich_selection_summary.csv"
    json_path = args.outdir / "jump_rich_selection_summary.json"
    write_jsonl(selected_path, selected)
    write_summary_csv(csv_path, selected)
    summary = {
        "raw_env_db": str(args.raw_env_db),
        "candidate_selected": str(args.candidate_selected),
        "n_raw_index": len(raw_index),
        "n_source_snapshots": len(source_stats),
        "n_candidates": len(candidates),
        "n_scored": len(scored),
        "n_selected": len(selected),
        "target_count": args.target_count,
        "max_per_source_config": args.max_per_source_config,
        "max_per_source_data": args.max_per_source_data,
        "selected_manifest": str(selected_path),
        "selection_csv": str(csv_path),
        "score_formula": (
            "3*n_unique_reachable_composition_keys + 2*n_unique_reachable_rare_bins "
            "+ 2*n_reachable_re_rich + 1.5*n_reachable_anti_rich "
            "+ reachable_acsf_spread + source_snapshot_diversity_bonus"
        ),
    }
    write_json(json_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
