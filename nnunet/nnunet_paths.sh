# nnunet_paths.sh -- variables communes nnU-Net (a "source" dans chaque job).
: "${RSUPER_DATA:?Set RSUPER_DATA to the data folder}"
module load StdEnv/2023 python/3.10
source "$HOME/envs/nnunet/bin/activate"

export nnUNet_raw=$RSUPER_DATA/nnUNet_raw
export nnUNet_preprocessed=$RSUPER_DATA/nnUNet_preprocessed
export nnUNet_results=$RSUPER_DATA/nnUNet_results
mkdir -p "$nnUNet_preprocessed" "$nnUNet_results"

# Desactive torch.compile (pas de Triton dans l'env CC -> sinon RuntimeError).
# nnU-Net tourne alors en mode eager (un peu plus lent, mais fonctionne).
export nnUNet_compile=f

export DATASET_ID=1
export DATASET_NAME=ICH
