#!/usr/bin/env python3
"""Hybrid Monte Carlo / molecular statics swaps for L12-Ni3Al.

The workflow uses batch HMC/MS proposals:
- propose many Al(type 1) / Ni(type 2) type swaps in Python
- relax the whole proposed batch by conjugate-gradient minimization once
- accept/reject the entire batch with the Metropolis rule
- restore the exact pre-batch type/position/box state on rejection

Run a short smoke test before production:
    python run_hmc_ms.py --max-trials 100 --batch-size 10 --log-every 10
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from ctypes import c_double, c_int
from dataclasses import dataclass
from pathlib import Path
from typing import Any


KB_EV_PER_K = 8.617333262e-5
TYPE_AL = 1
TYPE_NI = 2
CSV_FIELDS = [
    "mc_step",
    "accepted",
    "rejected",
    "acceptance_ratio",
    "potential_energy",
    "dE",
    "LRO",
    "alpha1_NiAl",
    "alpha2_NiAl",
    "antisite_Al_on_Ni_sublattice",
    "antisite_Ni_on_Al_sublattice",
    "accepted_swaps_total",
]


def init_mpi():
    """Return (comm, rank, size), failing safely if launched in parallel without mpi4py."""
    parallel_size = int(
        os.environ.get("OMPI_COMM_WORLD_SIZE")
        or os.environ.get("PMI_SIZE")
        or os.environ.get("SLURM_NTASKS")
        or "1"
    )
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        return comm, comm.Get_rank(), comm.Get_size()
    except ImportError:
        if parallel_size > 1:
            raise SystemExit(
                "This script was launched with multiple MPI ranks but mpi4py is not available. "
                "Install mpi4py in lmp_plmd_py or run serial without mpirun."
            )
        return None, 0, 1


def bcast(comm, value, root: int = 0):
    if comm is None:
        return value
    return comm.bcast(value, root=root)


def recursive_tuple(value):
    if isinstance(value, list):
        return tuple(recursive_tuple(item) for item in value)
    return value


def is_rank0(rank: int) -> bool:
    return rank == 0


def read_lammps_data_types(path: Path) -> dict[int, int]:
    """Read atom id -> atom type from a LAMMPS atomic data file."""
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
        raise ValueError(f"No Atoms section was parsed from {path}")
    return types


def ctypes_int_array(values: list[int]):
    return (c_int * len(values))(*values)


def ctypes_double_array(values: list[float]):
    return (c_double * len(values))(*values)


def ptr_to_int_list(ptr, n: int) -> list[int]:
    return [int(ptr[i]) for i in range(n)]


def ptr_to_float_list(ptr, n: int) -> list[float]:
    return [float(ptr[i]) for i in range(n)]


@dataclass
class BoxState:
    boxlo: list[float]
    boxhi: list[float]
    xy: float
    yz: float
    xz: float


def extract_box_state(lmp) -> BoxState:
    boxlo, boxhi, xy, yz, xz, _periodicity, _box_change = lmp.extract_box()
    return BoxState(
        boxlo=[float(boxlo[i]) for i in range(3)],
        boxhi=[float(boxhi[i]) for i in range(3)],
        xy=float(xy),
        yz=float(yz),
        xz=float(xz),
    )


def restore_box(lmp, box: BoxState) -> None:
    cmd = (
        "change_box all "
        f"x final {box.boxlo[0]:.16g} {box.boxhi[0]:.16g} "
        f"y final {box.boxlo[1]:.16g} {box.boxhi[1]:.16g} "
        f"z final {box.boxlo[2]:.16g} {box.boxhi[2]:.16g} "
        "units box"
    )
    lmp.command(cmd)
    if abs(box.xy) > 1e-14 or abs(box.yz) > 1e-14 or abs(box.xz) > 1e-14:
        lmp.command(
            f"change_box all xy final {box.xy:.16g} yz final {box.yz:.16g} "
            f"xz final {box.xz:.16g} units box"
        )


def gather_types(lmp, natoms: int) -> list[int]:
    return ptr_to_int_list(lmp.gather_atoms("type", 0, 1), natoms)


def gather_positions(lmp, natoms: int) -> list[float]:
    return ptr_to_float_list(lmp.gather_atoms("x", 1, 3), 3 * natoms)


def scatter_types(lmp, values: list[int]) -> None:
    lmp.scatter_atoms("type", 0, 1, ctypes_int_array(values))


def scatter_positions(lmp, values: list[float]) -> None:
    lmp.scatter_atoms("x", 1, 3, ctypes_double_array(values))


def get_potential_energy(lmp) -> float:
    return float(lmp.get_thermo("pe"))


def compute_antisite(reference_types: dict[int, int], current_types: list[int]) -> tuple[int, int]:
    al_on_ni = 0
    ni_on_al = 0
    for atom_id, ref_type in reference_types.items():
        cur_type = current_types[atom_id - 1]
        if ref_type == TYPE_NI and cur_type == TYPE_AL:
            al_on_ni += 1
        elif ref_type == TYPE_AL and cur_type == TYPE_NI:
            ni_on_al += 1
    return al_on_ni, ni_on_al


def compute_LRO(reference_types: dict[int, int], current_types: list[int]) -> float:
    al_sublattice = [atom_id for atom_id, ref_type in reference_types.items() if ref_type == TYPE_AL]
    if not al_sublattice:
        raise ValueError("Reference contains no Al sublattice atoms.")
    n_total = len(current_types)
    n_al = sum(1 for atom_type in current_types if atom_type == TYPE_AL)
    c_al = n_al / n_total
    p_al = sum(1 for atom_id in al_sublattice if current_types[atom_id - 1] == TYPE_AL) / len(al_sublattice)
    if abs(1.0 - c_al) < 1e-14:
        return 0.0
    return (p_al - c_al) / (1.0 - c_al)


def wrap_positions(positions: list[float], box: BoxState) -> tuple[list[tuple[float, float, float]], tuple[float, float, float]]:
    lx = box.boxhi[0] - box.boxlo[0]
    ly = box.boxhi[1] - box.boxlo[1]
    lz = box.boxhi[2] - box.boxlo[2]
    wrapped = []
    for i in range(0, len(positions), 3):
        x = (positions[i] - box.boxlo[0]) % lx
        y = (positions[i + 1] - box.boxlo[1]) % ly
        z = (positions[i + 2] - box.boxlo[2]) % lz
        wrapped.append((x, y, z))
    return wrapped, (lx, ly, lz)


def compute_SRO(
    current_types: list[int],
    positions: list[float],
    box: BoxState,
    shell1_cutoff: float = 3.1,
    shell2_cutoff: float = 4.2,
) -> tuple[float, float]:
    """Compute Warren-Cowley alpha_NiAl = 1 - P(Al around Ni)/c_Al for 1NN/2NN shells."""
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise RuntimeError("compute_SRO requires scipy.spatial.cKDTree. Install scipy in the run environment.") from exc

    n_total = len(current_types)
    n_al = sum(1 for atom_type in current_types if atom_type == TYPE_AL)
    c_al = n_al / n_total
    if c_al <= 0.0:
        return 0.0, 0.0

    wrapped, lengths = wrap_positions(positions, box)
    tree = cKDTree(wrapped, boxsize=lengths)

    shell_totals = [0, 0]
    shell_al = [0, 0]
    ni_indices = [i for i, atom_type in enumerate(current_types) if atom_type == TYPE_NI]
    for i in ni_indices:
        neighbors = tree.query_ball_point(wrapped[i], shell2_cutoff)
        for j in neighbors:
            if j == i:
                continue
            distance = math.dist(
                (
                    min(abs(wrapped[i][0] - wrapped[j][0]), lengths[0] - abs(wrapped[i][0] - wrapped[j][0])),
                    min(abs(wrapped[i][1] - wrapped[j][1]), lengths[1] - abs(wrapped[i][1] - wrapped[j][1])),
                    min(abs(wrapped[i][2] - wrapped[j][2]), lengths[2] - abs(wrapped[i][2] - wrapped[j][2])),
                ),
                (0.0, 0.0, 0.0),
            )
            if distance <= shell1_cutoff:
                shell_totals[0] += 1
                if current_types[j] == TYPE_AL:
                    shell_al[0] += 1
            elif distance <= shell2_cutoff:
                shell_totals[1] += 1
                if current_types[j] == TYPE_AL:
                    shell_al[1] += 1

    def alpha(shell_id: int) -> float:
        if shell_totals[shell_id] == 0:
            return 0.0
        p_al = shell_al[shell_id] / shell_totals[shell_id]
        return 1.0 - p_al / c_al

    return alpha(0), alpha(1)


def save_final_restart(lmp, outdir: Path) -> str:
    outdir.mkdir(parents=True, exist_ok=True)
    restart = outdir / "hmc_ms_final.restart"
    lmp.command(f"write_restart {restart.as_posix()}")
    return str(restart)


def write_checkpoint(path: Path, payload: dict[str, Any], rank: int) -> None:
    if not is_rank0(rank):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def read_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def append_log_row(path: Path, row: dict[str, Any], rank: int) -> None:
    if not is_rank0(rank):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def init_lammps(args, input_path: Path, comm):
    from lammps import lammps

    kwargs = {}
    if comm is not None:
        kwargs["comm"] = comm
    lmp = lammps(cmdargs=["-screen", "none", "-log", args.lammps_log], **kwargs)
    suffix = input_path.suffix.lower()
    if suffix == ".restart":
        lmp.command(f"read_restart {input_path.as_posix()}")
    else:
        lmp.command("units metal")
        lmp.command("atom_style atomic")
        lmp.command("boundary p p p")
        lmp.command(f"read_data {input_path.as_posix()}")
    lmp.command("neighbor 1.0 bin")
    lmp.command("neigh_modify every 1 delay 0 check yes")
    lmp.command("pair_style eam/alloy")
    lmp.command(f"pair_coeff * * {Path(args.potential).as_posix()} Al Ni")
    lmp.command("thermo 0")
    lmp.command("min_style cg")
    lmp.command(f"minimize {args.etol:g} {args.ftol:g} {args.maxiter:d} {args.maxeval:d}")
    lmp.command("run 0 post no")
    return lmp


def choose_swap_pair(types: list[int], rng: random.Random) -> tuple[int, int]:
    al_positions = [i for i, atom_type in enumerate(types) if atom_type == TYPE_AL]
    ni_positions = [i for i, atom_type in enumerate(types) if atom_type == TYPE_NI]
    if not al_positions or not ni_positions:
        raise ValueError("Cannot choose Al/Ni swap pair because one type is absent.")
    return rng.choice(al_positions), rng.choice(ni_positions)


def propose_batch_swaps(types: list[int], n_swaps: int, rng: random.Random) -> list[int]:
    """Return a type vector after n random Al/Ni swaps without calling LAMMPS."""
    trial_types = types.copy()
    al_positions = [i for i, atom_type in enumerate(trial_types) if atom_type == TYPE_AL]
    ni_positions = [i for i, atom_type in enumerate(trial_types) if atom_type == TYPE_NI]
    if not al_positions or not ni_positions:
        raise ValueError("Cannot propose Al/Ni swaps because one type is absent.")

    for _ in range(n_swaps):
        al_slot = rng.randrange(len(al_positions))
        ni_slot = rng.randrange(len(ni_positions))
        al_idx = al_positions[al_slot]
        ni_idx = ni_positions[ni_slot]
        trial_types[al_idx] = TYPE_NI
        trial_types[ni_idx] = TYPE_AL
        al_positions[al_slot] = ni_idx
        ni_positions[ni_slot] = al_idx
    return trial_types


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid MC/MS Al-Ni atom swaps for L12-Ni3Al.")
    parser.add_argument("--input", default="mc_continue.5000000.restart", type=Path)
    parser.add_argument("--reference", default="Ni3Al_202020.lmp", type=Path)
    parser.add_argument("--potential", default="Mishin-Ni-Al-2009.eam.alloy")
    parser.add_argument("--temperature", default=1400.0, type=float)
    parser.add_argument("--max-trials", default=10000, type=int)
    parser.add_argument("--target-trials", default=5000000, type=int)
    parser.add_argument("--batch-size", default=10000, type=int, help="Number of proposed swaps before one CG minimization.")
    parser.add_argument("--seed", default=20260609, type=int)
    parser.add_argument("--log-every", default=100, type=int)
    parser.add_argument("--dump-every", default=0, type=int, help="Deprecated; intermediate snapshots are disabled.")
    parser.add_argument("--output-dir", default="hmc_ms_run", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", default=None, type=Path)
    parser.add_argument("--etol", default=1e-10, type=float)
    parser.add_argument("--ftol", default=1e-10, type=float)
    parser.add_argument("--maxiter", default=1000, type=int)
    parser.add_argument("--maxeval", default=10000, type=int)
    parser.add_argument("--shell1-cutoff", default=3.1, type=float)
    parser.add_argument("--shell2-cutoff", default=4.2, type=float)
    parser.add_argument("--lammps-log", default="lammps_hmc_ms.log")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be a positive integer.")
    if args.max_trials <= 0:
        raise SystemExit("--max-trials must be a positive integer.")
    comm, rank, _size = init_mpi()
    args.output_dir.mkdir(parents=True, exist_ok=True) if is_rank0(rank) else None
    log_path = args.output_dir / "hmc_ms_log.csv"
    checkpoint_path = args.output_dir / "checkpoint.json"

    checkpoint = read_checkpoint(checkpoint_path) if args.resume and is_rank0(rank) else None
    checkpoint = bcast(comm, checkpoint, root=0)

    input_path = args.input
    if args.resume_from is not None:
        input_path = args.resume_from
    elif checkpoint and checkpoint.get("last_restart"):
        input_path = Path(checkpoint["last_restart"])

    if not input_path.exists():
        raise SystemExit(f"Input structure does not exist: {input_path}")
    if not args.reference.exists():
        raise SystemExit(f"Reference data file does not exist: {args.reference}")
    if not Path(args.potential).exists():
        raise SystemExit(f"Potential file does not exist: {args.potential}")

    reference_types = read_lammps_data_types(args.reference)
    lmp = init_lammps(args, input_path, comm)
    natoms = int(lmp.get_natoms())
    rng = random.Random(args.seed)
    start_step = 1
    accepted = 0
    rejected = 0
    accepted_swaps_total = 0
    last_restart = ""

    if checkpoint:
        start_step = int(checkpoint["mc_step"]) + 1
        accepted = int(checkpoint["accepted"])
        rejected = int(checkpoint["rejected"])
        accepted_swaps_total = int(checkpoint["accepted_swaps_total"])
        rng.setstate(recursive_tuple(checkpoint["rng_state"]))
        last_restart = str(checkpoint.get("last_restart", ""))

    current_energy = get_potential_energy(lmp)
    end_step = min(args.target_trials, start_step + args.max_trials - 1)
    mc_step = start_step

    while mc_step <= end_step:
        current_batch_size = min(args.batch_size, end_step - mc_step + 1)
        before_types = gather_types(lmp, natoms)
        before_positions = gather_positions(lmp, natoms)
        before_box = extract_box_state(lmp)
        before_energy = current_energy

        if is_rank0(rank):
            trial_types = propose_batch_swaps(before_types, current_batch_size, rng)
        else:
            trial_types = []
        trial_types = bcast(comm, trial_types, root=0)

        scatter_types(lmp, trial_types)
        lmp.command("run 0 post no")
        lmp.command(f"minimize {args.etol:g} {args.ftol:g} {args.maxiter:d} {args.maxeval:d}")
        lmp.command("run 0 post no")
        after_energy = get_potential_energy(lmp)
        dE = after_energy - before_energy

        if is_rank0(rank):
            accept_prob = 1.0 if dE <= 0.0 else math.exp(-dE / (KB_EV_PER_K * args.temperature))
            accept = rng.random() < accept_prob
        else:
            accept = False
        accept = bcast(comm, accept, root=0)

        if accept:
            accepted += current_batch_size
            accepted_swaps_total += current_batch_size
            current_energy = after_energy
        else:
            rejected += current_batch_size
            restore_box(lmp, before_box)
            scatter_types(lmp, before_types)
            scatter_positions(lmp, before_positions)
            lmp.command("run 0 post no")
            current_energy = before_energy

        batch_end_step = mc_step + current_batch_size - 1
        should_log = (batch_end_step % args.log_every == 0) or mc_step == start_step or batch_end_step == end_step
        if should_log:
            current_types = gather_types(lmp, natoms)
            current_positions = gather_positions(lmp, natoms)
            current_box = extract_box_state(lmp)
            lro = compute_LRO(reference_types, current_types)
            al_on_ni, ni_on_al = compute_antisite(reference_types, current_types)
            alpha1, alpha2 = compute_SRO(
                current_types,
                current_positions,
                current_box,
                shell1_cutoff=args.shell1_cutoff,
                shell2_cutoff=args.shell2_cutoff,
            )
            total_trials = accepted + rejected
            row = {
                "mc_step": batch_end_step,
                "accepted": accepted,
                "rejected": rejected,
                "acceptance_ratio": accepted / total_trials if total_trials else 0.0,
                "potential_energy": current_energy,
                "dE": dE,
                "LRO": lro,
                "alpha1_NiAl": alpha1,
                "alpha2_NiAl": alpha2,
                "antisite_Al_on_Ni_sublattice": al_on_ni,
                "antisite_Ni_on_Al_sublattice": ni_on_al,
                "accepted_swaps_total": accepted_swaps_total,
            }
            append_log_row(log_path, row, rank)

        if should_log:
            checkpoint_payload = {
                "mc_step": batch_end_step,
                "accepted": accepted,
                "rejected": rejected,
                "accepted_swaps_total": accepted_swaps_total,
                "last_restart": last_restart,
                "last_energy": current_energy,
                "rng_state": list(rng.getstate()),
            }
            write_checkpoint(checkpoint_path, checkpoint_payload, rank)

        mc_step = batch_end_step + 1

    final_restart = save_final_restart(lmp, args.output_dir)
    write_checkpoint(
        checkpoint_path,
        {
            "mc_step": end_step,
            "accepted": accepted,
            "rejected": rejected,
            "accepted_swaps_total": accepted_swaps_total,
            "last_restart": final_restart,
            "last_energy": current_energy,
            "rng_state": list(rng.getstate()),
        },
        rank,
    )
    if is_rank0(rank):
        print(f"HMC/MS finished. Log: {log_path}")
        print(f"Final restart: {final_restart}")


if __name__ == "__main__":
    main()
