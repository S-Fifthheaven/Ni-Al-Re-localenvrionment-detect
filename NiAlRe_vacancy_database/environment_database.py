#!/usr/bin/env python3
"""Global vacancy-environment database for adaptive MCMD sampling."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from NiAlRe_vacancy_database.io_utils import append_jsonl, iter_jsonl, read_json, write_json


def euclidean(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(left, right)))


@dataclass(frozen=True)
class IngestStats:
    n_scanned: int
    n_new_signature: int
    n_new_acsf: int
    n_new_rare_bin: int
    n_skipped_signature_cap: int
    n_skipped_acsf_close: int

    @property
    def new_signature_rate(self) -> float:
        return self.n_new_signature / self.n_scanned if self.n_scanned else 0.0

    @property
    def new_env_rate(self) -> float:
        return self.n_new_acsf / self.n_scanned if self.n_scanned else 0.0

    @property
    def new_rare_bin_rate(self) -> float:
        return self.n_new_rare_bin / self.n_scanned if self.n_scanned else 0.0


class EnvironmentDatabase:
    """Append-only database keyed by cheap signature plus ACSF distance."""

    def __init__(
        self,
        root: Path,
        signature_cap: int,
        min_acsf_distance: float,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.env_path = self.root / "env_database.jsonl"
        self.signature_counts_path = self.root / "signature_counts.json"
        self.rare_bin_counts_path = self.root / "rare_bin_counts.json"
        self.acsf_index_path = self.root / "acsf_index.json"
        self.lock_path = self.root / ".env_database.lock"
        self.signature_cap = signature_cap
        self.min_acsf_distance = min_acsf_distance
        self.signature_counts = self._load_signature_counts()
        self.rare_bin_counts = self._load_rare_bin_counts()
        self.acsf_index = self._load_acsf_index()
        self.env_hashes = {row.get("env_hash") for row in iter_jsonl(self.env_path)}

    def _reload(self) -> None:
        self.signature_counts = self._load_signature_counts()
        self.rare_bin_counts = self._load_rare_bin_counts()
        self.acsf_index = self._load_acsf_index()
        self.env_hashes = {row.get("env_hash") for row in iter_jsonl(self.env_path)}

    def acquire_lock(self, timeout_seconds: float = 600.0, poll_seconds: float = 2.0) -> None:
        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(f"pid={os.getpid()}\n")
                return
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for environment database lock: {self.lock_path}")
                time.sleep(poll_seconds)

    def release_lock(self) -> None:
        try:
            self.lock_path.unlink()
        except FileNotFoundError:
            pass

    def _load_signature_counts(self) -> dict[str, int]:
        if self.signature_counts_path.exists():
            return {str(key): int(value) for key, value in read_json(self.signature_counts_path).items()}
        return {}

    def _load_rare_bin_counts(self) -> dict[str, int]:
        if self.rare_bin_counts_path.exists():
            return {str(key): int(value) for key, value in read_json(self.rare_bin_counts_path).items()}
        return {}

    def _load_acsf_index(self) -> list[dict[str, Any]]:
        if self.acsf_index_path.exists():
            return list(read_json(self.acsf_index_path))
        return []

    def save(self) -> None:
        write_json(self.signature_counts_path, self.signature_counts)
        write_json(self.rare_bin_counts_path, self.rare_bin_counts)
        write_json(self.acsf_index_path, self.acsf_index)

    def signature_is_full(self, signature_key: str) -> bool:
        return self.signature_counts.get(signature_key, 0) >= self.signature_cap

    def closest_acsf_distance(self, acsf: list[float]) -> float:
        distances = [
            euclidean(acsf, row["acsf"])
            for row in self.acsf_index
            if len(row.get("acsf", [])) == len(acsf)
        ]
        return min(distances, default=float("inf"))

    def ingest_candidates(
        self,
        candidates: list[dict[str, Any]],
        source_config: str,
        chunk_id: int,
        chunk_data: Path,
    ) -> IngestStats:
        self.acquire_lock()
        try:
            self._reload()
            return self._ingest_candidates_locked(candidates, source_config, chunk_id, chunk_data)
        finally:
            self.release_lock()

    def _ingest_candidates_locked(
        self,
        candidates: list[dict[str, Any]],
        source_config: str,
        chunk_id: int,
        chunk_data: Path,
    ) -> IngestStats:
        new_rows: list[dict[str, Any]] = []
        n_new_signature = 0
        n_new_acsf = 0
        n_new_rare_bin = 0
        n_skipped_signature_cap = 0
        n_skipped_acsf_close = 0

        for candidate in candidates:
            signature_key = str(candidate.get("discrete_signature_key") or json.dumps(candidate.get("discrete_signature", []), sort_keys=True))
            if self.signature_is_full(signature_key):
                n_skipped_signature_cap += 1
                continue
            if self.signature_counts.get(signature_key, 0) == 0:
                n_new_signature += 1

            acsf = [float(value) for value in candidate.get("acsf", [])]
            closest = self.closest_acsf_distance(acsf) if acsf else float("inf")
            if closest < self.min_acsf_distance:
                self.signature_counts[signature_key] = self.signature_counts.get(signature_key, 0) + 1
                n_skipped_acsf_close += 1
                continue
            if candidate.get("env_hash") in self.env_hashes:
                self.signature_counts[signature_key] = self.signature_counts.get(signature_key, 0) + 1
                n_skipped_acsf_close += 1
                continue

            row = dict(candidate)
            row["source_config"] = source_config
            row["source_chunk_id"] = chunk_id
            row["source_data"] = str(chunk_data)
            row["acsf_nearest_distance"] = None if math.isinf(closest) else closest
            new_rows.append(row)
            self.env_hashes.add(row.get("env_hash"))
            self.acsf_index.append({"env_hash": row.get("env_hash"), "acsf": acsf})
            self.signature_counts[signature_key] = self.signature_counts.get(signature_key, 0) + 1
            rare_bins = [str(label) for label in row.get("rare_bins", [])]
            if rare_bins:
                n_new_rare_bin += 1
            for label in rare_bins:
                self.rare_bin_counts[label] = self.rare_bin_counts.get(label, 0) + 1
            n_new_acsf += 1

        if new_rows:
            append_jsonl(self.env_path, new_rows)
        self.save()
        return IngestStats(
            n_scanned=len(candidates),
            n_new_signature=n_new_signature,
            n_new_acsf=n_new_acsf,
            n_new_rare_bin=n_new_rare_bin,
            n_skipped_signature_cap=n_skipped_signature_cap,
            n_skipped_acsf_close=n_skipped_acsf_close,
        )
