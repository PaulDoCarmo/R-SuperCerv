# SLURM jobs

Cluster version of the first experiments (stage 1 on ICH only, hyperparameter grid, data conversion, LLM inference, TotalSegmentator). The results of the main README come from the `run_*.sh` scripts in `rsuper_train/`.

Submit from the repository root, after setting `--account` in the header and adapting the `module load` lines:

```bash
export RSUPER_DATA=/path/to/data && mkdir -p logs
sbatch scripts/slurm/train_ich.sh
```

| Script | Role |
|---|---|
| `create_rsuper_env.sh`, `create_nnunet_env.sh` | Python environments from the cluster wheels |
| `resample_ich.sh`, `npz_ich.sh` | data conversion |
| `smoke_train_ich.sh`, `train_ich.sh`, `eval_ich.sh` | short test, stage 1 training, evaluation |
| `launch_grid.sh`, `train_one.sh`, `eval_grid.sh` | hyperparameter grid |
| `LaunchMonoGPU.sh` | LLM inference on the reports |
| `LaunchTotalSegmentator.sh` | brain structures |
