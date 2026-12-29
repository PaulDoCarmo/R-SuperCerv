# dataset_conversion: from CT and masks to training files

Turns NIfTI scans into the `.npz` files read by the training code. CPU only.

```
assemble  ->  resample to 1 mm  ->  brain window [0, 100] HU + z-score  ->  <ID>.npz, <ID>_gt.npz
```

`<ID>.npz` holds the image and `<ID>_gt.npz` one binary channel per class. Channels follow the alphabetical order of `list/label_names.yaml`.

The commands below run from this folder, with `D=$RSUPER_DATA`. Brain structures must be segmented first, see [`organ_masks/`](../../organ_masks/README.md).

## Masks (RSNA)

```bash
# 13 classes: 12 brain structures + ICH
python build_ich_dataset.py --vols_dir $D/rsna_masks/NIFTI/vols --masks_dir $D/rsna_masks/NIFTI/masks \
    --organ_masks_dir $D/organ_masks/segmentations --out_dir $D/dataset_ich_full \
    --keep_report_cases --with_structures
python resample_ich_3d.py --src_path $D/dataset_ich_full --label_path $D/dataset_ich_full \
    --tgt_path $D/dataset_ich_full_1mm --label_yaml $D/dataset_ich_full/label_names_ich_full.yaml
python nii_to_npz_ich.py --src_path $D/dataset_ich_full_1mm --tgt_path $D/dataset_ich_full_npz

# 305 train / 54 test, then nested subsets
python make_split.py --npz_dir $D/dataset_ich_full_npz --manifest $D/dataset_ich_full/manifest_ich.csv \
    --trainval_dir $D/dataset_ich_full_npz_trainval --splits_dir $D/splits
python make_mask_subsets.py --trainval_dir $D/dataset_ich_full_npz_trainval \
    --manifest $D/dataset_ich_full/manifest_ich.csv --out_root $D/subsets --sizes 25 50 100

# 15 classes: add IVH and PHE
python make_ich3_dataset.py --src_npz $D/dataset_ich_full_npz --masks_1mm $D/dataset_ich_full_1mm \
    --raw_masks $D/rsna_masks/NIFTI/masks --out $D/dataset_ich3_full_npz \
    --add_labels 2:ivh_lesion,3:phe_lesion \
    --trainval_ids $D/splits/trainval_ids.csv --trainval_out $D/dataset_ich3_full_npz_trainval \
    --subset_src $D/subsets --subset_out $D/subsets3 --subset_sizes 25,50,100
```

`run_sweep15.sh` adds the 5 and 10 mask subsets.

## Reports (CHUM)

```bash
# 12 brain structures, no lesion mask
python build_ich_reports_dataset.py --vols_dir $D/reports_ct \
    --totalseg_dir $D/organ_masks/segmentations --out_dir $D/dataset_ich_reports
python resample_ich_3d.py --src_path $D/dataset_ich_reports --label_path $D/dataset_ich_reports \
    --tgt_path $D/dataset_ich_reports_1mm --label_yaml label_names_ich_organs.yaml
python nii_to_npz_ich.py --src_path $D/dataset_ich_reports_1mm --tgt_path $D/dataset_ich_reports_npz

# split by patient: the initial and follow-up scans of a patient stay on the same side
python make_reports_split.py --npz_dir $D/dataset_ich_reports_npz --splits_dir $D/splits

# intensity pseudo-masks, used as an anchor by the size loss
python make_ich_pseudomasks.py --reports_npz $D/dataset_ich_reports_npz --reports_1mm $D/dataset_ich_reports_1mm \
    --organ_masks $D/organ_masks/segmentations \
    --reports_csv $D/report_extraction/metadata/ich_per_tumor_metadata.csv \
    --out $D/dataset_ich_reports_pseudo_gated_npz
```

The scan `<ID>` must match the `BDMAP_ID` column of the report metadata.

## Other files

- `build_reports_npz_incremental.sh`, `update_reports_split.py`: add a new batch of reports without changing the test patients.
- `make_mbh_npz.py`, `aggregate_mbh.py`: MBH detection evaluation.
- `aggregate_sweep.py`: tables and curves of `run_sweep.sh`.
- `resample_utils.py`: resampling helpers adapted from R-Super.

**Why nearest neighbor along Z:** native slices are about 5 mm thick. Interpolating between them would create detail that was never scanned.
