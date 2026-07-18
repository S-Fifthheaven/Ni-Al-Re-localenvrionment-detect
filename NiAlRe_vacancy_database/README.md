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
- Default HPC budget: `max_cores=300`, `unbias_ncpus=16`

## Pipeline

Run commands from the workspace root.

1. Render MCMD exploration jobs:

```powershell
python -m NiAlRe_vacancy_database.generate_mcmd_configs --input-data path\to\NiAlRe_initial.data --temperatures 1400 --steps 500000
```

Run the generated PBS jobs on the server. Their expected output is
`mcmd_final.data`.

2. Scan vacancy candidates:

```powershell
python -m NiAlRe_vacancy_database.candidate_scan --input-data NiAlRe_vacancy_database\runs\01_mcmd_configs\mcmd_T1400K_seed20260718\mcmd_final.data --max-candidates 2000
```

3. Select novel local environments:

```powershell
python -m NiAlRe_vacancy_database.select_novel_environments --candidates NiAlRe_vacancy_database\runs\02_candidates\candidates.jsonl --max-select 100
```

4. Create real vacancy cases and relaxation jobs:

```powershell
python -m NiAlRe_vacancy_database.create_vacancy_cases --selected NiAlRe_vacancy_database\runs\03_selected\selected_env_manifest.jsonl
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
