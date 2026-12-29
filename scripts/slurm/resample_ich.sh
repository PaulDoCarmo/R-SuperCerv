#!/bin/bash
# resample_ich.sh -- Etape C-1 a l'echelle : resampling 1x1x1 mm des 359 cas ICH.
# Job Slurm (Compute Canada / Alliance) : CPU only (SimpleITK), pas de GPU.
#
#   sbatch scripts/slurm/resample_ich.sh
#
#SBATCH --job-name=resample_ich
#SBATCH --account=def-yourgroup
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

: "${RSUPER_DATA:?Set RSUPER_DATA to the data folder}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"   # submit from the repository root
module purge
module load StdEnv/2023 python/3.10

source "$HOME/envs/rsuper/bin/activate"

CONV_DIR="$REPO/rsuper_train/dataset_conversion"
cd "$CONV_DIR"

python resample_ich_3d.py \
    --src_path  "$RSUPER_DATA/dataset_ich" \
    --label_path "$RSUPER_DATA/dataset_ich" \
    --tgt_path  "$RSUPER_DATA/dataset_ich_1mm" \
    --label_yaml "$RSUPER_DATA/dataset_ich/label_names_ich.yaml" \
    --spacing 1.0 1.0 1.0 \
    --workers 16
