#!/usr/bin/env python3
"""Analyze native LAMMPS MC/MD loop atom-swap output.

This script combines thermo data from loop_mcmd.txt with type/position frames
from mc_loop.lammpstrj and computes:
- potential_energy
- acceptance_ratio = f_mc[2] / f_mc[1]
- LRO
- alpha1_NiAl
- alpha2_NiAl
- antisite counts on the fixed L12 reference sublattices
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


TYPE_AL = 1
TYPE_NI = 2


def read_lammps_data_types(path: Path) -> dict[int, int]:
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


def parse_lammps_log(path: Path) -> list[dict[str, float]]:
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


def iter_lammps_dump_frames(path: Path):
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
            xlo, xhi = [float(x) for x in handle.readline().split()[:2]]
            ylo, yhi = [float(x) for x in handle.readline().split()[:2]]
            zlo, zhi = [float(x) for x in handle.readline().split()[:2]]
            box = (xlo, xhi, ylo, yhi, zlo, zhi)

            line = handle.readline()
            if not line.startswith("ITEM: ATOMS"):
                raise ValueError(f"Unexpected dump format near timestep {step}")
            columns = line.split()[2:]
            id_idx = columns.index("id")
            type_idx = columns.index("type")
            x_idx = columns.index("x")
            y_idx = columns.index("y")
            z_idx = columns.index("z")

            types: dict[int, int] = {}
            positions: dict[int, tuple[float, float, float]] = {}
            for _ in range(n_atoms):
                parts = handle.readline().split()
                atom_id = int(parts[id_idx])
                types[atom_id] = int(parts[type_idx])
                positions[atom_id] = (float(parts[x_idx]), float(parts[y_idx]), float(parts[z_idx]))
            yield step, types, positions, box


def compute_LRO(reference_types: dict[int, int], current_types: dict[int, int]) -> float:
    al_sublattice = [atom_id for atom_id, ref_type in reference_types.items() if ref_type == TYPE_AL]
    n_total = len(reference_types)
    n_al = sum(1 for atom_type in current_types.values() if atom_type == TYPE_AL)
    c_al = n_al / n_total
    p_al = sum(1 for atom_id in al_sublattice if current_types[atom_id] == TYPE_AL) / len(al_sublattice)
    return (p_al - c_al) / (1.0 - c_al) if c_al < 1.0 else 0.0


def compute_antisite(reference_types: dict[int, int], current_types: dict[int, int]) -> tuple[int, int]:
    al_on_ni = 0
    ni_on_al = 0
    for atom_id, ref_type in reference_types.items():
        cur_type = current_types[atom_id]
        if ref_type == TYPE_NI and cur_type == TYPE_AL:
            al_on_ni += 1
        elif ref_type == TYPE_AL and cur_type == TYPE_NI:
            ni_on_al += 1
    return al_on_ni, ni_on_al


def minimum_image_delta(delta: float, length: float) -> float:
    return delta - round(delta / length) * length


def compute_SRO(
    current_types: dict[int, int],
    positions: dict[int, tuple[float, float, float]],
    box: tuple[float, float, float, float, float, float],
    shell1_cutoff: float,
    shell2_cutoff: float,
) -> tuple[float, float]:
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise RuntimeError("SRO calculation requires scipy. Install scipy in lmp_plmd_py.") from exc

    atom_ids = sorted(current_types)
    xlo, xhi, ylo, yhi, zlo, zhi = box
    lx = xhi - xlo
    ly = yhi - ylo
    lz = zhi - zlo
    coords = [((positions[i][0] - xlo) % lx, (positions[i][1] - ylo) % ly, (positions[i][2] - zlo) % lz) for i in atom_ids]
    tree = cKDTree(coords, boxsize=(lx, ly, lz))

    n_al = sum(1 for atom_type in current_types.values() if atom_type == TYPE_AL)
    c_al = n_al / len(current_types)
    if c_al <= 0.0:
        return 0.0, 0.0

    shell_total = [0, 0]
    shell_al = [0, 0]
    id_to_index = {atom_id: i for i, atom_id in enumerate(atom_ids)}
    ni_indices = [id_to_index[atom_id] for atom_id in atom_ids if current_types[atom_id] == TYPE_NI]

    for i in ni_indices:
        xi, yi, zi = coords[i]
        for j in tree.query_ball_point(coords[i], shell2_cutoff):
            if j == i:
                continue
            xj, yj, zj = coords[j]
            dx = minimum_image_delta(xi - xj, lx)
            dy = minimum_image_delta(yi - yj, ly)
            dz = minimum_image_delta(zi - zj, lz)
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            neighbor_type = current_types[atom_ids[j]]
            if dist <= shell1_cutoff:
                shell_total[0] += 1
                if neighbor_type == TYPE_AL:
                    shell_al[0] += 1
            elif dist <= shell2_cutoff:
                shell_total[1] += 1
                if neighbor_type == TYPE_AL:
                    shell_al[1] += 1

    def alpha(shell_id: int) -> float:
        if shell_total[shell_id] == 0:
            return 0.0
        p_al = shell_al[shell_id] / shell_total[shell_id]
        return 1.0 - p_al / c_al

    return alpha(0), alpha(1)


def write_rows_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_series(rows: list[dict[str, float]], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("potential_energy", "Potential energy (eV)", "potential_energy.png"),
        ("acceptance_ratio", "Acceptance ratio", "acceptance_ratio.png"),
        ("LRO", "LRO", "lro.png"),
        ("alpha1_NiAl", "alpha1_NiAl", "alpha1_NiAl.png"),
        ("alpha2_NiAl", "alpha2_NiAl", "alpha2_NiAl.png"),
        ("antisite_Al_on_Ni_sublattice", "Al on Ni sublattice", "antisite_Al_on_Ni.png"),
        ("antisite_Ni_on_Al_sublattice", "Ni on Al sublattice", "antisite_Ni_on_Al.png"),
    ]
    steps = [row["mc_step"] for row in rows]
    for key, ylabel, filename in specs:
        plt.figure(figsize=(8, 5))
        plt.plot(steps, [row[key] for row in rows], linewidth=1.2)
        plt.xlabel("MC/MD step")
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(outdir / filename, dpi=200)
        plt.close()

    plt.figure(figsize=(8, 5))
    for key in ("antisite_Al_on_Ni_sublattice", "antisite_Ni_on_Al_sublattice"):
        plt.plot(steps, [row[key] for row in rows], label=key, linewidth=1.2)
    plt.xlabel("MC/MD step")
    plt.ylabel("Antisite count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "antisites.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze native LAMMPS loop MC/MD atom-swap output.")
    parser.add_argument("--reference", type=Path, default=Path("Ni3Al_202020.lmp"))
    parser.add_argument("--log", type=Path, default=Path("loop_mcmd.txt"))
    parser.add_argument("--dump", type=Path, default=Path("mc_loop.lammpstrj"))
    parser.add_argument("--outdir", type=Path, default=Path("loop2_mcmd_analysis"))
    parser.add_argument("--shell1-cutoff", type=float, default=3.1)
    parser.add_argument("--shell2-cutoff", type=float, default=4.2)
    parser.add_argument("--sro-stride", type=int, default=1, help="Compute SRO every N dump frames; use 0 to skip SRO.")
    parser.add_argument("--progress-every", type=int, default=10, help="Print progress every N processed dump frames.")
    args = parser.parse_args()

    print(f"Reading reference: {args.reference}", flush=True)
    reference_types = read_lammps_data_types(args.reference)
    print(f"Reading thermo log: {args.log}", flush=True)
    thermo_rows = parse_lammps_log(args.log)
    thermo_by_step = {int(row["Step"]): row for row in thermo_rows}
    print(f"Parsed thermo rows: {len(thermo_rows)}", flush=True)
    print(f"Reading dump trajectory: {args.dump}", flush=True)

    rows: list[dict[str, float]] = []
    first_step: int | None = None
    for frame_index, (step, current_types, positions, box) in enumerate(iter_lammps_dump_frames(args.dump)):
        if first_step is None:
            first_step = step
        relative_step = step - first_step
        thermo = thermo_by_step.get(step)
        if thermo is None:
            continue
        lro = compute_LRO(reference_types, current_types)
        al_on_ni, ni_on_al = compute_antisite(reference_types, current_types)
        if args.sro_stride > 0 and frame_index % args.sro_stride == 0:
            alpha1, alpha2 = compute_SRO(current_types, positions, box, args.shell1_cutoff, args.shell2_cutoff)
        else:
            alpha1, alpha2 = float("nan"), float("nan")
        attempts = thermo.get("f_mc[1]", 0.0)
        accepts = thermo.get("f_mc[2]", 0.0)
        rows.append(
            {
                "mc_step": float(relative_step),
                "mc_step_absolute": float(step),
                "potential_energy": thermo["PotEng"],
                "acceptance_ratio": accepts / attempts if attempts > 0 else 0.0,
                "LRO": lro,
                "alpha1_NiAl": alpha1,
                "alpha2_NiAl": alpha2,
                "antisite_Al_on_Ni_sublattice": float(al_on_ni),
                "antisite_Ni_on_Al_sublattice": float(ni_on_al),
            }
        )
        if args.progress_every > 0 and len(rows) % args.progress_every == 0:
            print(f"Processed matched frames: {len(rows)} at absolute step {step}", flush=True)

    if not rows:
        raise SystemExit("No matching dump/log steps were found. Check --log, --dump, thermo, and dump frequencies.")

    print(f"Writing outputs to: {args.outdir}", flush=True)
    write_rows_csv(args.outdir / "loop_order_parameters.csv", rows)
    plot_series(rows, args.outdir)
    print(f"Wrote loop MCMD analysis to: {args.outdir.resolve()}")
    print(f"Rows: {len(rows)}")


if __name__ == "__main__":
    main()
