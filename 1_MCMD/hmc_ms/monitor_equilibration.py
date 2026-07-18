#!/usr/bin/env python3
"""Plot HMC/MS equilibration diagnostics from hmc_ms_log.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


PLOT_COLUMNS = [
    ("potential_energy", "Potential energy (eV)", "potential_energy.png"),
    ("acceptance_ratio", "Acceptance ratio", "acceptance_ratio.png"),
    ("LRO", "Long-range order", "lro.png"),
    ("alpha1_NiAl", "Ni-Al SRO alpha1", "alpha1_NiAl.png"),
    ("alpha2_NiAl", "Ni-Al SRO alpha2", "alpha2_NiAl.png"),
    ("antisite_Al_on_Ni_sublattice", "Al on Ni sublattice", "antisite_Al_on_Ni.png"),
    ("antisite_Ni_on_Al_sublattice", "Ni on Al sublattice", "antisite_Ni_on_Al.png"),
]


def read_log(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows.append({key: float(value) for key, value in raw.items()})
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def rolling_mean(values: list[float], window: int) -> list[float]:
    if window <= 1:
        return values
    output = []
    running = 0.0
    queue: list[float] = []
    for value in values:
        queue.append(value)
        running += value
        if len(queue) > window:
            running -= queue.pop(0)
        output.append(running / len(queue))
    return output


def write_rolling_csv(path: Path, rows: list[dict[str, float]], window: int) -> None:
    fields = ["mc_step"] + [column for column, _label, _file in PLOT_COLUMNS if column in rows[0]]
    series = {field: [row[field] for row in rows] for field in fields}
    for field in fields:
        if field != "mc_step":
            series[field] = rolling_mean(series[field], window)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(len(rows)):
            writer.writerow({field: series[field][i] for field in fields})


def plot_column(rows: list[dict[str, float]], column: str, ylabel: str, outpath: Path, window: int) -> None:
    steps = [row["mc_step"] for row in rows]
    values = [row[column] for row in rows]
    smoothed = rolling_mean(values, window)

    plt.figure(figsize=(8, 5))
    plt.plot(steps, values, linewidth=0.8, alpha=0.35, label="raw")
    plt.plot(steps, smoothed, linewidth=1.6, label=f"rolling mean ({window})")
    plt.xlabel("MC step")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor HMC/MS equilibration from CSV logs.")
    parser.add_argument("--log", type=Path, default=Path("hmc_ms_run/hmc_ms_log.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("hmc_ms_run/monitor"))
    parser.add_argument("--rolling-window", type=int, default=20)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = read_log(args.log)
    write_rolling_csv(args.outdir / "rolling_mean.csv", rows, args.rolling_window)
    for column, ylabel, filename in PLOT_COLUMNS:
        if column in rows[0]:
            plot_column(rows, column, ylabel, args.outdir / filename, args.rolling_window)

    print(f"Wrote monitor outputs to: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
