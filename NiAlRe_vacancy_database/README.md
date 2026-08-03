# Ni-Al-Re vacancy database workflow

This workflow builds a frozen database first, then trains a separate GNN.
ACSF is used for vacancy-environment novelty and de-duplication, not as the
primary supervised target.

## Fixed physics

- Potential: `EAM/NiAlRe.eam.alloy`
- LAMMPS style: `pair_style eam/alloy`
- LAMMPS type order: `pair_coeff * * NiAlRe.eam.alloy Al Ni Re`
- Type map: `1=Al, 2=Ni, 3=Re`
- Temperature grid: `300, 350, ..., 1400 K`
- Default HPC budget: `max_cores=320`, `unbias_ncpus=32`

## Pipeline

Run commands from the workspace root.

0. Build constrained L12 Ni-Al-Re parent data files:

```powershell
python -m NiAlRe_vacancy_database.build_initial_nialre_data `
  --re-at-percent 0,1,2,3,4,6 `
  --re-a-fraction 0,0.25,0.5,0.75,1 `
  --anti-percent 0.005,0.15,0.5,0.75,1.5 `
  --anti-a-fraction 0,0.5,1 `
  --seeds 20260719
```

The builder creates 20x20x20 L12 conventional cells by default:

- `N_total=32000`
- `N_A=24000`, nominal Ni sublattice
- `N_B=8000`, nominal Al sublattice

Each case is controlled by `(c_Re, f_Re_A, c_anti, f_anti_A, seed)` and writes:

- `NiAlRe_initial.data`
- `initial_metadata.json`
- `initial_manifest.jsonl`

The atom id ordering is part of the contract: every conventional cell writes
three A-site atoms then one B-site atom. Therefore `atom_id % 4 != 0` means A
site and `atom_id % 4 == 0` means B site.

1. Run adaptive sublattice-constrained MCMD sampling:

```bash
python -m NiAlRe_vacancy_database.adaptive_mcmd_sampler \
  --input-manifest NiAlRe_vacancy_database/runs/00_initial_structures/initial_manifest.jsonl \
  --temperature 1400 \
  --chunk-steps 20000 \
  --min-chunks 5 \
  --max-chunks 25 \
  --patience 5 \
  --min-new-acsf 3
```

For a small Linux/HPC smoke test:

```bash
python -m NiAlRe_vacancy_database.adaptive_mcmd_sampler \
  --input-manifest NiAlRe_vacancy_database/runs/00_initial_structures/initial_manifest.jsonl \
  --temperature 1400 \
  --chunk-steps 100 \
  --max-chunks 2 \
  --max-candidates 200
```

The adaptive sampler first runs `minimize + NPT` to the target temperature and
zero pressure, then fixes the relaxed box and runs constrained `NVT +
atom/swap` chunks. MCMD swaps are restricted to A-site-internal and
B-site-internal type swaps, preserving `N_A_Re`, `N_B_Re`, `N_A_Al`, and
`N_B_Ni`.

Each chunk is scanned immediately. Early stopping is driven by vacancy local
environment coverage, not by MCMD acceptance rate. After at least 5 chunks, the
sampler stops a parent configuration when 5 consecutive chunks satisfy both:

- fewer than 3 newly accepted ACSF environments
- no newly accepted rare-bin environment

Rare bins mark scarce local chemistry, including Re near the vacancy,
anti-site atoms near the vacancy, Re-Re local edges, Al on A sites, Ni on B
sites, and high Re counts in the 1NN/2NN shells. Swap attempts, swap accepts,
acceptance rate, pressure, and box lengths are still logged as diagnostics.

The global environment database is written to:

- `NiAlRe_vacancy_database/runs/02_env_database/env_database.jsonl`
- `NiAlRe_vacancy_database/runs/02_env_database/signature_counts.json`
- `NiAlRe_vacancy_database/runs/01_adaptive_mcmd/adaptive_summary.csv`

To render one adaptive PBS job per parent structure instead of running in the
login shell:

```bash
python -m NiAlRe_vacancy_database.render_adaptive_mcmd_jobs \
  --input-manifest NiAlRe_vacancy_database/runs/00_initial_structures/initial_manifest.jsonl \
  --temperature 1400 \
  --chunk-steps 20000 \
  --min-chunks 5 \
  --max-chunks 25 \
  --patience 5 \
  --min-new-acsf 3 \
  --ncpus 32
```

Submit the generated `job.adaptive_mcmd.pbs` files with your cluster-side
rolling submit script. Concurrent jobs are allowed; `env_database.jsonl` is
protected by a simple file lock.

The built-in rolling submitter can keep the adaptive MCMD budget under 320
cores. With 32 cores per job it submits at most 10 jobs at a time:

```bash
python -m NiAlRe_vacancy_database.rolling_submit_pbs \
  --manifest NiAlRe_vacancy_database/runs/01_adaptive_mcmd_jobs/adaptive_job_manifest.jsonl \
  --max-cores 320 \
  --ncpus 32 \
  --poll-seconds 60 \
  --submit
```

Omit `--submit` for a dry run. Adaptive PBS jobs run LAMMPS through `mpirun` by
default, using the number of processes from `$PBS_NODEFILE`.

2. Optional one-shot candidate scan for debugging:

```bash
python -m NiAlRe_vacancy_database.candidate_scan --input-data path/to/chunk_0001.data --max-candidates 2000
```

Candidate scanning first de-duplicates a cheap discrete signature:

- vacancy site type: A/B
- vacancy atom type: Ni/Al/Re
- 1NN counts: Ni/Al/Re
- 2NN counts: Ni/Al/Re
- local edge type counts: Al-Al, Al-Ni, Al-Re, Ni-Ni, Ni-Re, Re-Re
- rare-bin labels for Re/anti-site-rich local environments

Only candidates with new signatures need ACSF/hash refinement.

3. Optional offline selection from a manually scanned candidate file:

```bash
python -m NiAlRe_vacancy_database.select_novel_environments --candidates NiAlRe_vacancy_database/runs/02_candidates/candidates.jsonl --max-select 100
```

For the adaptive MCMD environment pool, first select a small frozen subset with
feature-wise standardized ACSF distances. The standardization is computed over
the full candidate pool as `X_std[:, k] = (X[:, k] - mean_k) / std_k`. Do not
send the full `env_database.jsonl` directly to vacancy relaxation if it contains
hundreds of thousands of environments:

```bash
python -m NiAlRe_vacancy_database.select_normalized_acsf_environments \
  --candidates NiAlRe_vacancy_database/runs/02_env_database/env_database.jsonl \
  --outdir NiAlRe_vacancy_database/runs/03_selected_std_d5_n1000 \
  --min-standardized-acsf-distance 5.0 \
  --max-select 1000 \
  --per-composition-limit 10 \
  --shuffle
```

This writes:

- `selected_env_manifest.jsonl`
- `acsf_standardized_preview.json`
- `acsf_feature_standardization.json`
- `selection_summary.json`

Use the selected manifest, not the raw environment database, in the vacancy
case creation step.

For a very small high-temperature unbiased jump pilot, select initial vacancy
cases whose one-hop reachable environments are chemically rich:

```bash
python -m NiAlRe_vacancy_database.select_jump_rich_initial_configs \
  --raw-env-db NiAlRe_vacancy_database/runs/02_env_database/env_database.jsonl \
  --candidate-selected NiAlRe_vacancy_database/runs/03_selected_std_d5_n1000/selected_env_manifest.jsonl \
  --outdir NiAlRe_vacancy_database/runs/03_selected_jump_rich8 \
  --target-count 8
```

This writes `selected_env_manifest.jsonl`,
`jump_rich_selection_summary.csv`, and `jump_rich_selection_summary.json`.

4. Create real vacancy cases and relaxation jobs:

```bash
python -m NiAlRe_vacancy_database.create_vacancy_cases --selected NiAlRe_vacancy_database/runs/03_selected_std_d5_n1000/selected_env_manifest.jsonl
```

Run each generated `job.relax.pbs`. The unbias stage expects
`initial.restart` in each case directory.

5. Render unbias MD and postprocess jobs:

```powershell
python -m NiAlRe_vacancy_database.submit_unbias_md --case-manifest NiAlRe_vacancy_database\runs\04_cases\case_manifest.jsonl --temperatures all
```

By default this only renders PBS files. Add `--submit` only on the HPC login
node if you want the script to call `qsub`.

6. Run postprocess jobs after unbias trajectories finish:

Each temperature directory contains `job.postprocess_<T>K.pbs`. The
postprocess output is:

- `graphs/sample_<env_hash>_<T>K.json`
- `graphs/sample_<env_hash>_<T>K.graphml`
- `NiAlRe_vacancy_database/runs/05_unbias/dataset_manifest.jsonl`
- `NiAlRe_vacancy_database/runs/05_unbias/dataset_summary.csv`

7. Check database coverage:

```powershell
python -m NiAlRe_vacancy_database.convergence_report
```

Freeze the database when ACSF novelty, shell composition coverage, edge-type
counts, and ref/sigma distributions stop changing materially.

## GNN training

The training module is intentionally separate:

```powershell
python -m NiAlRe_vacancy_gnn.train_edge_regression --manifest NiAlRe_vacancy_database\runs\05_unbias\dataset_manifest.jsonl
```

The split is by `env_hash`, so the same vacancy environment at different
temperatures does not leak across train/validation/test.
