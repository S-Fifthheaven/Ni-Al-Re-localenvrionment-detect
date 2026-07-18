#!/usr/bin/env python3
"""
Analyze MC/MD atom-swap output for Ni3Al-like ordered structures.

What this script can do:
1. Compare a perfect LAMMPS data file and a final data file by atom ID.
2. Count antisite defects on the two initial sublattices.
3. Parse LAMMPS thermo output and plot energy / swap statistics.
4. If a dump trajectory with "id type" is available, compute real antisite
   and ideal configurational entropy curves.

Entropy model:
    S_conf = kB * [N_A h(c_A) + N_B h(c_B)]
where h(c) = -c ln(c) - (1-c) ln(1-c). This is an ideal sublattice mixing
estimate, not a full thermodynamic entropy from sampling.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


KB_EV_PER_K = 8.617333262145e-5


def read_lammps_data_types(path: Path) -> dict[int, int]:
    """Read atom id -> atom type from a LAMMPS data file with an Atoms section."""
    types: dict[int, int] = {}
    in_atoms = False

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("Atoms"):
                in_atoms = True
                continue
            if not in_atoms:
                continue
            if line[0].isalpha():
                break

            parts = line.split()
            if len(parts) >= 2 and parts[0].lstrip("-").isdigit():
                types[int(parts[0])] = int(parts[1])

    if not types:
        raise ValueError(f"No atoms were parsed from {path}")
    return types


def count_antisites(
    reference: dict[int, int],
    current: dict[int, int],
    type_a: int,
    type_b: int,
) -> dict[str, float]:
    """Count atoms whose type differs from the reference ordered sublattice."""
    missing = set(reference) - set(current)
    if missing:
        sample = ", ".join(str(i) for i in sorted(missing)[:5])
        raise ValueError(f"{len(missing)} atom IDs from reference are missing in current file: {sample}")

    a_sites = 0
    b_sites = 0
    a_on_b = 0
    b_on_a = 0
    unchanged = 0
    changed = 0

    for atom_id, ref_type in reference.items():
        cur_type = current[atom_id]
        if ref_type == type_a:
            a_sites += 1
            if cur_type == type_b:
                b_on_a += 1
        elif ref_type == type_b:
            b_sites += 1
            if cur_type == type_a:
                a_on_b += 1

        if cur_type == ref_type:
            unchanged += 1
        else:
            changed += 1

    return {
        "n_atoms": len(reference),
        "type_a": type_a,
        "type_b": type_b,
        "a_sites": a_sites,
        "b_sites": b_sites,
        "b_on_a_sites": b_on_a,
        "a_on_b_sites": a_on_b,
        "total_wrong_atoms": b_on_a + a_on_b,
        "antisite_pairs_if_conserved": min(b_on_a, a_on_b),
        "changed_by_id": changed,
        "unchanged_by_id": unchanged,
        "frac_wrong_atoms": (b_on_a + a_on_b) / len(reference),
        "frac_b_on_a_sites": b_on_a / a_sites if a_sites else 0.0,
        "frac_a_on_b_sites": a_on_b / b_sites if b_sites else 0.0,
    }


def binary_mixing_entropy(n_sites: int, n_wrong: int) -> float:
    """Ideal binary mixing entropy in eV/K for one sublattice."""
    if n_sites <= 0 or n_wrong <= 0 or n_wrong >= n_sites:
        if n_wrong == 0 or n_wrong == n_sites:
            return 0.0
        raise ValueError(f"Invalid entropy inputs: n_sites={n_sites}, n_wrong={n_wrong}")

    c = n_wrong / n_sites
    h = -c * math.log(c) - (1.0 - c) * math.log(1.0 - c)
    return KB_EV_PER_K * n_sites * h


def configurational_entropy_ev_per_k(stats: dict[str, float]) -> float:
    """Ideal two-sublattice configurational entropy in eV/K."""
    s_a = binary_mixing_entropy(int(stats["a_sites"]), int(stats["b_on_a_sites"]))
    s_b = binary_mixing_entropy(int(stats["b_sites"]), int(stats["a_on_b_sites"]))
    return s_a + s_b


def parse_lammps_log(path: Path) -> list[dict[str, float]]:
    """Parse thermo tables from a LAMMPS log file."""
    rows: list[dict[str, float]] = []
    header: list[str] | None = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            stripped = raw.strip()
            if not stripped:
                continue

            parts = stripped.split()
            if parts and parts[0] == "Step":
                header = parts
                continue

            if header is None:
                continue

            if parts[0] in {"Loop", "WARNING:", "ERROR:"}:
                header = None
                continue

            if len(parts) < len(header):
                continue

            try:
                values = [float(x) for x in parts[: len(header)]]
            except ValueError:
                continue

            rows.append(dict(zip(header, values)))

    if not rows:
        raise ValueError(f"No thermo rows were parsed from {path}")
    return rows


def write_rows_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, rows: list[tuple[str, float | int | str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value"])
        writer.writerows(rows)


def plot_log_curves(rows: list[dict[str, float]], outdir: Path) -> None:
    steps = [row["Step"] for row in rows]

    energy_cols = [name for name in ("PotEng", "TotEng", "KinEng") if name in rows[0]]
    if energy_cols:
        plt.figure(figsize=(8, 5))
        for col in energy_cols:
            plt.plot(steps, [row[col] for row in rows], label=col, linewidth=1.2)
        plt.xlabel("Step")
        plt.ylabel("Energy (eV)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "energy_curve.png", dpi=200)
        plt.close()

    swap_cols = [name for name in ("f_mc[1]", "f_mc[2]") if name in rows[0]]
    if swap_cols:
        plt.figure(figsize=(8, 5))
        for col in swap_cols:
            plt.plot(steps, [row[col] for row in rows], label=col, linewidth=1.2)
        plt.xlabel("Step")
        plt.ylabel("Cumulative count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "swap_counts.png", dpi=200)
        plt.close()

    if "f_mc[1]" in rows[0] and "f_mc[2]" in rows[0]:
        ratios = [
            row["f_mc[2]"] / row["f_mc[1]"] if row["f_mc[1]"] > 0 else 0.0
            for row in rows
        ]
        plt.figure(figsize=(8, 5))
        plt.plot(steps, ratios, linewidth=1.2)
        plt.xlabel("Step")
        plt.ylabel("Accepted swaps / attempted swaps")
        plt.tight_layout()
        plt.savefig(outdir / "swap_acceptance_ratio.png", dpi=200)
        plt.close()

    if "Temp" in rows[0]:
        plt.figure(figsize=(8, 5))
        plt.plot(steps, [row["Temp"] for row in rows], linewidth=1.2)
        plt.xlabel("Step")
        plt.ylabel("Temperature (K)")
        plt.tight_layout()
        plt.savefig(outdir / "temperature_curve.png", dpi=200)
        plt.close()


def iter_lammps_dump_frames(path: Path):
    """Yield (step, {atom_id: atom_type}) from a custom dump containing id and type."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        while True:
            line = handle.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                continue

            step = int(handle.readline().strip())

            line = handle.readline()
            if not line.startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"Unexpected dump format near timestep {step}")
            n_atoms = int(handle.readline().strip())

            line = handle.readline()
            if not line.startswith("ITEM: BOX BOUNDS"):
                raise ValueError(f"Unexpected dump format near timestep {step}")
            handle.readline()
            handle.readline()
            handle.readline()

            line = handle.readline()
            if not line.startswith("ITEM: ATOMS"):
                raise ValueError(f"Unexpected dump format near timestep {step}")
            columns = line.split()[2:]
            try:
                id_idx = columns.index("id")
                type_idx = columns.index("type")
            except ValueError as exc:
                raise ValueError("Dump must contain both 'id' and 'type' columns") from exc

            frame: dict[int, int] = {}
            for _ in range(n_atoms):
                parts = handle.readline().split()
                frame[int(parts[id_idx])] = int(parts[type_idx])
            yield step, frame


def nearest_log_row_by_step(rows: list[dict[str, float]]) -> dict[int, dict[str, float]]:
    return {int(row["Step"]): row for row in rows}


def analyze_dump_entropy(
    dump_path: Path,
    reference: dict[int, int],
    type_a: int,
    type_b: int,
    log_rows: list[dict[str, float]] | None,
    energy_column: str,
) -> list[dict[str, float]]:
    log_by_step = nearest_log_row_by_step(log_rows) if log_rows else {}
    rows: list[dict[str, float]] = []

    for step, frame_types in iter_lammps_dump_frames(dump_path):
        stats = count_antisites(reference, frame_types, type_a, type_b)
        entropy = configurational_entropy_ev_per_k(stats)
        row = {
            "Step": float(step),
            "b_on_a_sites": stats["b_on_a_sites"],
            "a_on_b_sites": stats["a_on_b_sites"],
            "total_wrong_atoms": stats["total_wrong_atoms"],
            "antisite_pairs_if_conserved": stats["antisite_pairs_if_conserved"],
            "S_conf_eV_per_K": entropy,
            "S_conf_kB": entropy / KB_EV_PER_K,
            "S_conf_eV_per_K_per_atom": entropy / stats["n_atoms"],
        }

        log_row = log_by_step.get(step)
        if log_row:
            temp = log_row.get("Temp")
            energy = log_row.get(energy_column)
            if temp is not None:
                row["Temp"] = temp
            if energy is not None:
                row[energy_column] = energy
            if temp is not None and energy is not None:
                row[f"{energy_column}_minus_T_Sconf_eV"] = energy - temp * entropy

        rows.append(row)

    if not rows:
        raise ValueError(f"No frames were parsed from {dump_path}")
    return rows


def plot_entropy_curves(rows: list[dict[str, float]], outdir: Path, energy_column: str) -> None:
    steps = [row["Step"] for row in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(steps, [row["total_wrong_atoms"] for row in rows], label="wrong atoms", linewidth=1.2)
    plt.plot(steps, [row["antisite_pairs_if_conserved"] for row in rows], label="antisite pairs", linewidth=1.2)
    plt.xlabel("Step")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "antisite_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(steps, [row["S_conf_eV_per_K"] for row in rows], linewidth=1.2)
    plt.xlabel("Step")
    plt.ylabel("Ideal configurational entropy (eV/K)")
    plt.tight_layout()
    plt.savefig(outdir / "configurational_entropy_curve.png", dpi=200)
    plt.close()

    free_col = f"{energy_column}_minus_T_Sconf_eV"
    free_rows = [row for row in rows if free_col in row]
    if free_rows:
        plt.figure(figsize=(8, 5))
        plt.plot([row["Step"] for row in free_rows], [row[free_col] for row in free_rows], linewidth=1.2)
        plt.xlabel("Step")
        plt.ylabel(f"{energy_column} - T*S_conf (eV)")
        plt.tight_layout()
        plt.savefig(outdir / "free_energy_proxy_curve.png", dpi=200)
        plt.close()


def summarize_entropy_rows(rows: list[dict[str, float]]) -> list[tuple[str, float | int]]:
    """Summarize the trajectory-level antisite counts from dump frames."""
    last = rows[-1]
    wrong_counts = [row["total_wrong_atoms"] for row in rows]
    pair_counts = [row["antisite_pairs_if_conserved"] for row in rows]
    entropy_values = [row["S_conf_eV_per_K"] for row in rows]

    return [
        ("dump_first_step", int(rows[0]["Step"])),
        ("dump_last_step", int(last["Step"])),
        ("dump_last_wrong_atoms", int(last["total_wrong_atoms"])),
        ("dump_last_antisite_pairs", int(last["antisite_pairs_if_conserved"])),
        ("dump_max_wrong_atoms", int(max(wrong_counts))),
        ("dump_max_antisite_pairs", int(max(pair_counts))),
        ("dump_mean_wrong_atoms", sum(wrong_counts) / len(wrong_counts)),
        ("dump_mean_antisite_pairs", sum(pair_counts) / len(pair_counts)),
        ("dump_last_S_conf_eV_per_K", last["S_conf_eV_per_K"]),
        ("dump_max_S_conf_eV_per_K", max(entropy_values)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze LAMMPS MC/MD atom-swap results.")
    parser.add_argument("--initial", default="Ni3Al_202020.lmp", type=Path)
    parser.add_argument("--final", default="mc_continue_final.data", type=Path)
    parser.add_argument("--log", default="log.lammps", type=Path)
    parser.add_argument("--dump", default=None, type=Path, help="Optional dump trajectory, e.g. mc.lammpstrj")
    parser.add_argument("--type-a", default=1, type=int, help="Type on the first ordered sublattice, e.g. Al=1")
    parser.add_argument("--type-b", default=2, type=int, help="Type on the second ordered sublattice, e.g. Ni=2")
    parser.add_argument("--energy-column", default="PotEng", choices=["PotEng", "TotEng", "KinEng"])
    parser.add_argument("--outdir", default="continue_mcmd_analysis", type=Path)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    reference = read_lammps_data_types(args.initial)
    final = read_lammps_data_types(args.final)
    final_stats = count_antisites(reference, final, args.type_a, args.type_b)
    final_entropy = configurational_entropy_ev_per_k(final_stats)

    summary: list[tuple[str, float | int | str]] = [(key, value) for key, value in final_stats.items()]
    summary.extend(
        [
            ("S_conf_final_eV_per_K", final_entropy),
            ("S_conf_final_kB", final_entropy / KB_EV_PER_K),
            ("S_conf_final_eV_per_K_per_atom", final_entropy / final_stats["n_atoms"]),
        ]
    )

    log_rows = None
    if args.log.exists():
        log_rows = parse_lammps_log(args.log)
        write_rows_csv(args.outdir / "thermo.csv", log_rows)
        plot_log_curves(log_rows, args.outdir)

        last = log_rows[-1]
        summary.extend(
            [
                ("log_last_step", int(last["Step"])),
                ("log_last_temperature_K", last.get("Temp", "")),
                ("log_last_potential_energy_eV", last.get("PotEng", "")),
                ("log_last_total_energy_eV", last.get("TotEng", "")),
                ("log_last_swap_attempts_f_mc_1", last.get("f_mc[1]", "")),
                ("log_last_swap_accepts_f_mc_2", last.get("f_mc[2]", "")),
            ]
        )

        if "Temp" in last and args.energy_column in last:
            final_f_proxy = last[args.energy_column] - last["Temp"] * final_entropy
            summary.append((f"final_{args.energy_column}_minus_T_Sconf_eV", final_f_proxy))

    dump_path = args.dump
    if dump_path is None:
        candidates = [
            Path("mc.lammpstrj"),
            args.final.parent / "mc.lammpstrj",
            args.log.parent / "mc.lammpstrj",
        ]
        dump_path = next((candidate for candidate in candidates if candidate.exists()), None)

    if dump_path is not None and dump_path.exists():
        entropy_rows = analyze_dump_entropy(
            dump_path=dump_path,
            reference=reference,
            type_a=args.type_a,
            type_b=args.type_b,
            log_rows=log_rows,
            energy_column=args.energy_column,
        )
        write_rows_csv(args.outdir / "antisite_entropy_curve.csv", entropy_rows)
        plot_entropy_curves(entropy_rows, args.outdir, args.energy_column)
        summary.append(("dump_frames_analyzed", len(entropy_rows)))
        summary.extend(summarize_entropy_rows(entropy_rows))
    else:
        summary.append(
            (
                "entropy_curve_note",
                "No dump trajectory was found; only final entropy was computed. "
                "Save a dump with id and type to get a real entropy curve.",
            )
        )

    write_summary_csv(args.outdir / "summary.csv", summary)

    print(f"Wrote analysis outputs to: {args.outdir.resolve()}")
    print(f"Final wrong atoms: {int(final_stats['total_wrong_atoms'])}")
    print(f"Final antisite pairs: {int(final_stats['antisite_pairs_if_conserved'])}")
    print(f"Final S_conf: {final_entropy:.8e} eV/K")
    if dump_path is not None and dump_path.exists():
        last_entropy = entropy_rows[-1]
        max_pairs = max(row["antisite_pairs_if_conserved"] for row in entropy_rows)
        print(f"Dump last antisite pairs: {int(last_entropy['antisite_pairs_if_conserved'])}")
        print(f"Dump max antisite pairs: {int(max_pairs)}")


if __name__ == "__main__":
    main()
