#!/bin/bash
# eval_ich.sh -- Evaluation du stage 1 sur le set de TEST held-out (54 cas).
# Job Slurm GPU (Trillium / Alliance). A lancer quand l'entrainement a produit un checkpoint.
#
#   sbatch scripts/slurm/eval_ich.sh
#
#SBATCH --job-name=ich_eval
#SBATCH --account=def-yourgroup
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

: "${RSUPER_DATA:?Set RSUPER_DATA to the data folder}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"   # submit from the repository root
module purge
module load StdEnv/2023 python/3.10
source "$HOME/envs/rsuper/bin/activate"

RTRAIN="$REPO/rsuper_train"
cd "$RTRAIN"

CKPT="$RSUPER_DATA/exp/ich/ich_stage1/fold_0_latest.pth"

python eval_ich.py \
    --load "$CKPT" \
    --npz_dir "$RSUPER_DATA/dataset_ich_npz" \
    --ids     "$RSUPER_DATA/splits/test_ids.csv" \
    --config  config/ich/medformer_3d.yaml \
    --class_list "$RSUPER_DATA/dataset_ich_npz/list/label_names.yaml" \
    --save_csv "$RSUPER_DATA/eval/test_metrics.csv" \
    --gpu 0 --threshold 0.5 --nsd_tol 1.0
