#!/bin/bash
D="${RSUPER_DATA:?Set RSUPER_DATA to the data folder}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "=== BATCH TotalSeg debut $(date) ==="
bash "$REPO/organ_masks/run_totalseg_local.sh" "$D/rsna_masks/NIFTI/vols"
bash "$REPO/organ_masks/run_totalseg_local.sh" "$D/reports_ct"
echo "=== BATCH TotalSeg FIN $(date) ==="
