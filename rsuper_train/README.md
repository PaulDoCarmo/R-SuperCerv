# rsuper_train: training and evaluation

Trains the 3D MedFormer in two stages, then evaluates it on RSNA and CHUM.

- **Stage 1**: masks only (`--dataset ich`).
- **Stage 2**: fine-tuning from a stage 1 checkpoint, on masks and reports (`--dataset ich_ufo`).

## Setup

```bash
bash create_env.local.sh          # Python 3.10 environment in ~/envs/rsuper
export RSUPER_DATA=/path/to/data  # every script reads and writes under this folder
```

Data preparation is described in [`dataset_conversion/`](dataset_conversion/README.md).

## Experiments

One script per experiment. Each one skips the runs that are already done and writes its logs in `$RSUPER_DATA/logs/`.

| Script | Experiment | `--loss` |
|---|---|---|
| `run_sweep15.sh` | Stage 1, 15 classes, 5 to 305 masks | none |
| `run_sweep.sh` | Original R-Super losses (13 classes: 12 structures + ICH) | `ball_dice_last` |
| `run_reports_experiments.sh` | ICH size loss with intensity anchor, 85 anchored reports | `size_anchor_last` |
| `run_ich_oracle_report.sh` | ICH, true volume vs report volume, 38 anchored scans | `size_anchor_last` |
| `run_ivh_presence.sh` | IVH presence loss | `ivh_presence` |
| `run_ivh_size.sh`, `run_ivh_overnight.sh` | IVH size loss with the true volume; control without the loss and sweep of its weight | `ivhvol` |
| `run_ivh_reportonly_night.sh` | IVH size loss with bounds from the reports | `ivhbounds` |

Exploratory runs: `run_sizeloss.sh` (no anchor), `run_sizeloss_anchor.sh` (96-voxel crops), `run_sizeloss_x5.sh` (5 masks), `run_ivh_oracle_rsna.sh` (adds RSNA reports), `run_mbh_eval.sh` (detection on the MBH dataset).

`--loss` is matched by keyword in `calculate_loss`: `size` turns on the ICH size loss, `anchor` adds the anchor, and `last` applies the report loss to the final output only.

## Evaluation

| Script | Output |
|---|---|
| `eval_ich3_gen.py` | Dice per lesion on RSNA and CHUM, for the stage 1 sweep (all 65 CHUM scans with a mask: stage 1 never saw CHUM data) |
| `eval_sizeloss.py` | Dice per lesion for the ICH report experiments and their baselines, on RSNA and on the held-out CHUM scans only (about 10, from `splits/reports_baseline0_test_ids.csv`) |
| `eval_ivh_size_cli.py` | IVH Dice and volume ratio |
| `eval_ivh_detection.py`, `eval_si_pushed.py` | IVH detection and presence score on all report scans, training ones included; add `--heldout` to keep only `splits/reports_all_test_ids.csv` |
| `eval_ich.py`, `eval_ich_reports.py` | 13-class models: Dice, NSD and HD95; detection against the reports |

```bash
export CHUM_MASKS=/path/to/chum/masks   # reference masks, <ID>.nii.gz
python eval_ich3_gen.py
```

`eval_sizeloss.py` stops if `splits/reports_baseline0_test_ids.csv` is missing or shares a scan with `splits/reports_all_train_ids.csv`. Both files are written by `dataset_conversion/make_reports_split.py`.

## Key files

| File | Content |
|---|---|
| `train_ddp.py` | training loop and command-line options |
| `training/size_loss.py` | size constraint of Kervadec et al., with a tolerance band and a bounded version |
| `training/ivh_presence_loss.py` | LogSumExp pooling around the ventricles, asymmetric hinge, background term |
| `training/losses_foundation.py` | R-Super losses; `calculate_loss` also builds the intensity anchor and calls the two losses above |
| `training/dataset/dim3/dataset_ich.py` | stage 1 dataset (masks) |
| `training/dataset/dim3/dataset_ich_reports.py` | stage 2 dataset (masks and reports) |
| `config/` | network and training settings; data paths are given on the command line |

Both custom losses have a self-test that runs on CPU:

```bash
python training/size_loss.py
python -m training.ivh_presence_loss
```

## Inputs without a script

These files were prepared outside the repository. The scripts above expect them under `$RSUPER_DATA`:

| File | Columns or content |
|---|---|
| `splits/reports_anchored_train_ids.csv`, `splits/reports_anchored38_0_ids.csv` | `BDMAP_ID` of the reports with a valid pseudo-mask |
| `report_extraction/metadata/ich_per_tumor_metadata_ORACLE38.csv` | report metadata with the ICH volume read from the mask |
| `report_extraction/metadata_prompt6/ivh_oracle_volumes.csv` | `BDMAP_ID, ivh_ml` |
| `report_extraction/metadata_prompt6/ivh_bounds_{floor,tiered}.csv` | `BDMAP_ID, a_ml, b_ml` |
| `report_extraction/valid_mask_ids.csv` | `BDMAP_ID` of the CHUM scans used for evaluation |
