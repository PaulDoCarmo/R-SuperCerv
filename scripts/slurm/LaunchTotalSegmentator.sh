#!/bin/bash
#SBATCH --job-name=TotalSeg_R-SuperCerv       # Nom du job
#SBATCH --account=def-yourgroup
#SBATCH --time=05:00:00                       # Temps alloué (1 heure est large pour un ou deux scans)
#SBATCH --nodes=1                             # Un seul nœud
#SBATCH --gpus-per-node=1                     # Demande 1 GPU (essentiel pour TotalSegmentator)
#SBATCH --cpus-per-task=8                     # 8 cœurs CPU pour accélérer le prétraitement et la lecture NIfTI
#SBATCH --output=logs/%x-%j.out                    # Fichier de log standard (NomDuJob-ID.out)
#SBATCH --error=logs/%x-%j.err                     # Fichier de log d'erreur (NomDuJob-ID.err)

: "${RSUPER_DATA:?Set RSUPER_DATA to the data folder}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"   # submit from the repository root
module purge

module load StdEnv/2023 gcc/12.3 python/3.11 arrow/17.0.0 cuda/12.2 vtk

source "$HOME/envs/totalseg/bin/activate"

export HOME="$RSUPER_DATA/organ_masks"

# source $REPO/organ_masks/secrets.sh
# totalseg_set_license -l "$TOTALSEG_LICENSE"

WEIGHTS_DIR="$RSUPER_DATA/organ_masks"
DOSSIER_ENTREE="$RSUPER_DATA/rsna_masks/NIFTI/vols"
DOSSIER_SORTIE="$RSUPER_DATA/organ_masks/segmentations_organes"
FICHIER_SCAN=""                               # --scan <ID>.nii.gz avec --dossier-scan ""
DOSSIER_SCAN="$RSUPER_DATA/rsna_masks/NIFTI/vols"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --weights-dir)   WEIGHTS_DIR="$2";    shift 2 ;;
        --entree)        DOSSIER_ENTREE="$2"; shift 2 ;;
        --sortie)        DOSSIER_SORTIE="$2"; shift 2 ;;
        --scan)          FICHIER_SCAN="$2";   shift 2 ;;
        --dossier-scan)  DOSSIER_SCAN="$2";   shift 2 ;;
        *) echo "Argument inconnu: $1"; exit 1 ;;
    esac
done

mkdir -p "$WEIGHTS_DIR" "$DOSSIER_SORTIE"
export TOTALSEG_WEIGHTS_DIR="$WEIGHTS_DIR"

run_totalsegmentator() {
    local fichier_entree="$1"
    local nom_scan
    nom_scan=$(basename "$fichier_entree")

    echo "Début de la segmentation pour $nom_scan à $(date)"

    # Lancement de la tâche cerveau avec fusion des labels (--ml) et aperçu 3D (--preview)
    TotalSegmentator -i "$fichier_entree" \
                     -o "$DOSSIER_SORTIE/segmented_organs_$nom_scan" \
                     -ta brain_structures \
                     --preview

    # Lancement de la tâche saignements
    # TotalSegmentator -i "$fichier_entree" \
    #                  -o "$DOSSIER_SORTIE/saignements_$nom_scan" \
    #                  -ta cerebral_bleed \
    #                  --ml

    echo "Fin de la segmentation pour $nom_scan à $(date)"
}

if [[ -n "$DOSSIER_SCAN" ]]; then
    # Mode dossier : traiter tous les .nii.gz dans DOSSIER_SCAN
    shopt -s nullglob
    scans=("$DOSSIER_SCAN"/*.nii.gz)
    if [[ ${#scans[@]} -eq 0 ]]; then
        echo "Aucun fichier .nii.gz trouvé dans $DOSSIER_SCAN"
        exit 1
    fi
    echo "${#scans[@]} fichier(s) trouvé(s) dans $DOSSIER_SCAN"
    for scan in "${scans[@]}"; do
        run_totalsegmentator "$scan"
    done
else
    # Mode fichier : traiter un seul scan
    run_totalsegmentator "$DOSSIER_ENTREE/$FICHIER_SCAN"
fi