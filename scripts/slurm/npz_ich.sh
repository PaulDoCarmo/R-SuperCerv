#!/bin/bash
# npz_ich.sh -- Etape C-2 a l'echelle : nii (1mm) -> npz, fenetre cerveau [0,100] + z-score.
# Job Slurm (Compute Canada / Alliance) : CPU only. A lancer APRES resample_ich.sh.
#
#   sbatch scripts/slurm/npz_ich.sh
#
#SBATCH --job-name=npz_ich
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

python nii_to_npz_ich.py \
    --src_path "$RSUPER_DATA/dataset_ich_1mm" \
    --tgt_path "$RSUPER_DATA/dataset_ich_npz" \
    --hu_min 0 --hu_max 100 \
    --workers 16
