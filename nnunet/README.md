# nnunet: nnU-Net baseline

Trains nnU-Net v2 on the RSNA masks (ICH, IVH, PHE), with the same 305 / 54 split as MedFormer.

These jobs were written for a SLURM cluster. Submit them from the repository root and set `--account` in each header.

```bash
bash nnunet/create_nnunet_env.local.sh        # environment in ~/envs/nnunet
export RSUPER_DATA=/path/to/data && mkdir -p logs
source nnunet/nnunet_paths.sh                 # nnUNet_raw, nnUNet_preprocessed, nnUNet_results

python nnunet/make_nnunet_dataset.py          # Dataset001_ICH
sbatch nnunet/preprocess.sh
bash nnunet/launch_nnunet_folds.sh            # five folds, one GPU each
sbatch nnunet/predict.sh                      # 54 test scans
python nnunet/compare_methods.py              # ICH Dice against MedFormer, on the same 1 mm grid
```

**Reading the comparison:** nnU-Net trains at the native resolution and MedFormer at 1 mm, so a gap between them mixes architecture and preprocessing.
