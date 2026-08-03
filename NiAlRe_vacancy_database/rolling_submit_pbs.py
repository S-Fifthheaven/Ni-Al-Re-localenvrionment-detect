#!/usr/bin/env python3
"""Rolling PBS submitter with a simple core budget."""

from __future__ import annotations

import argparse
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from NiAlRe_vacancy_database.io_utils import iter_jsonl, write_jsonl


@dataclass
class ActiveJob:
    job_id: str
    pbs_path: str
    ncpus: int


def qsub(path: Path, submit: bool) -> str:
    if not submit:
        print(f"[dry-run] cd {path.parent} && qsub {path.name}")
        return f"DRYRUN_{path.parent.name}_{path.stem}"
    result = subprocess.run(["qsub", path.name], cwd=path.parent, text=True, capture_output=True, check=True)
    return result.stdout.strip().split()[0]


def job_is_active(job_id: str, submit: bool) -> bool:
    if not submit:
        return False
    result = subprocess.run(["qstat", job_id], text=True, capture_output=True)
    return result.returncode == 0


def read_jobs(manifest: Path, pbs_key: str) -> list[dict[str, Any]]:
    jobs = []
    for row in iter_jsonl(manifest):
        if pbs_key not in row:
            raise SystemExit(f"Manifest row does not contain key '{pbs_key}': {row}")
        jobs.append(row)
    if not jobs:
        raise SystemExit(f"No jobs found in manifest: {manifest}")
    return jobs


def rolling_submit(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.ncpus <= 0:
        raise SystemExit("--ncpus must be positive.")
    if args.max_cores < args.ncpus:
        raise SystemExit("--max-cores must be >= --ncpus.")

    pending = read_jobs(args.manifest, args.pbs_key)
    if args.limit > 0:
        pending = pending[: args.limit]
    active: list[ActiveJob] = []
    submitted_rows: list[dict[str, Any]] = []

    max_jobs = max(1, args.max_cores // args.ncpus)
    print(
        f"Rolling submit budget: max_cores={args.max_cores}, "
        f"ncpus/job={args.ncpus}, max_concurrent_jobs={max_jobs}"
    )

    while pending:
        active = [job for job in active if job_is_active(job.job_id, args.submit)]
        used_cores = sum(job.ncpus for job in active)

        submitted_this_round = 0
        while pending and used_cores + args.ncpus <= args.max_cores:
            row = pending.pop(0)
            pbs_path = Path(row[args.pbs_key])
            if not pbs_path.exists():
                raise SystemExit(f"PBS file does not exist: {pbs_path}")
            job_id = qsub(pbs_path, args.submit)
            active.append(ActiveJob(job_id=job_id, pbs_path=str(pbs_path), ncpus=args.ncpus))
            used_cores += args.ncpus
            submitted_this_round += 1
            out_row = dict(row)
            out_row.update({"job_id": job_id, "ncpus": args.ncpus, "submit_status": "submitted" if args.submit else "dry_run"})
            submitted_rows.append(out_row)
            print(f"submitted {job_id}: {pbs_path}")
            if args.submit_delay_seconds > 0 and pending:
                time.sleep(args.submit_delay_seconds)

        if not pending:
            break
        if submitted_this_round == 0:
            print(
                f"Budget full: active_jobs={len(active)}, used_cores={used_cores}. "
                f"Sleeping {args.poll_seconds}s..."
            )
            time.sleep(args.poll_seconds)

    write_jsonl(args.out, submitted_rows)
    return submitted_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Rolling-submit PBS jobs while keeping a core budget.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--pbs-key", default="pbs_path")
    parser.add_argument("--max-cores", default=320, type=int)
    parser.add_argument("--ncpus", default=32, type=int)
    parser.add_argument("--poll-seconds", default=60, type=int)
    parser.add_argument("--submit-delay-seconds", default=0.0, type=float, help="Sleep after each qsub to avoid scheduler-side burst throttling.")
    parser.add_argument("--limit", default=0, type=int, help="Submit only the first N jobs. 0 means all.")
    parser.add_argument("--out", default=Path("NiAlRe_vacancy_database/runs/rolling_submit_manifest.jsonl"), type=Path)
    parser.add_argument("--submit", action="store_true", help="Actually call qsub. Default is dry-run.")
    args = parser.parse_args()

    rows = rolling_submit(args)
    print(f"Wrote submit manifest with {len(rows)} row(s): {args.out}")


if __name__ == "__main__":
    main()
