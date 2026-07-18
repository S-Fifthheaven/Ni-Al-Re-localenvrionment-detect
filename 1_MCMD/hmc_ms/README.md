# Ni3Al HMC/MS Swap Equilibration

This directory contains a Python + LAMMPS-library workflow for Hybrid Monte
Carlo / molecular statics equilibration of Al/Ni atom-type swaps in L12-Ni3Al.
The current implementation proposes a batch of swaps first, then runs one CG
minimization and accepts/rejects the whole batch.

## Files

- `run_hmc_ms.py`: main HMC/MS driver.
- `monitor_equilibration.py`: plots CSV diagnostics and rolling means.
- `submit.pbs`: PBS job script matching the current server style.
- `submit.slurm`: SLURM template for other clusters.

## Required input files

Place these files in the run directory or pass explicit paths on the command line:

- `mc_continue.5000000.restart`
- `Ni3Al_202020.lmp`
- `Mishin-Ni-Al-2009.eam.alloy`

LAMMPS type mapping is fixed:

- type 1 = Al
- type 2 = Ni

## Smoke test

Run this before any production job:

```bash
python run_hmc_ms.py \
  --input mc_continue.5000000.restart \
  --reference Ni3Al_202020.lmp \
  --potential Mishin-Ni-Al-2009.eam.alloy \
  --max-trials 100 \
  --batch-size 10 \
  --log-every 10
```

Expected outputs:

- `hmc_ms_run/hmc_ms_log.csv`
- `hmc_ms_run/checkpoint.json`
- `hmc_ms_run/hmc_ms_final.restart`

## PBS submission

```bash
qsub submit.pbs
```

The PBS script uses:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate lmp_plmd_py
mpirun -machinefile $PBS_NODEFILE -np $NPROCS python run_hmc_ms.py ...
```

If running with multiple MPI ranks, `mpi4py` must be installed in the same
environment as the LAMMPS Python module.

## Resume

The script writes only the final restart, `hmc_ms_run/hmc_ms_final.restart`.
To continue after a completed run:

```bash
python run_hmc_ms.py --resume --max-trials 10000 --batch-size 10000
```

To resume from a specific restart:

```bash
python run_hmc_ms.py --resume-from hmc_ms_run/hmc_ms_final.restart
```

If a job is killed before normal completion, no intermediate restart is written.
This avoids heavy I/O but means the last completed final restart is the restart
point.

## Diagnostics

```bash
python monitor_equilibration.py \
  --log hmc_ms_run/hmc_ms_log.csv \
  --outdir hmc_ms_run/monitor \
  --rolling-window 20
```

The monitor script plots:

- potential energy
- acceptance ratio
- LRO
- alpha1_NiAl
- alpha2_NiAl
- Al-on-Ni antisites
- Ni-on-Al antisites

## Physical definitions

LRO uses the perfect L12 data file as a fixed sublattice reference:

```text
L = (p_Al - c_Al) / (1 - c_Al)
```

where `c_Al = N_Al / N_total` and `p_Al` is the fraction of reference Al
sublattice sites currently occupied by Al.

SRO uses the Warren-Cowley form around Ni centers:

```text
alpha_NiAl = 1 - P(Al around Ni) / c_Al
```

Default shell cutoffs:

- 1NN: distance <= 3.1 Angstrom
- 2NN: 3.1 < distance <= 4.2 Angstrom

## Cost warning

The expensive operation is the CG minimization. With the default
`--batch-size 10000`, one job with `--max-trials 10000` performs 10,000 proposed
Al/Ni swaps followed by one minimization. This is much cheaper than minimizing
after every individual swap, but the Metropolis accept/reject decision now
applies to the whole batch, not to each swap independently.
