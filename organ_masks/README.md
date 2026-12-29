# organ_masks: brain structures

Runs [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (`brain_structures` task) on every CT. The 12 structures below are output classes of the network, and the reports refer to them to locate a lesion.

> brainstem, caudate nucleus, cerebellum, frontal lobe, insular cortex, internal capsule, lentiform nucleus, occipital lobe, parietal lobe, temporal lobe, thalamus, ventricle

## Run

Needs a GPU and a TotalSegmentator license. Put the license in `organ_masks/secrets.sh` (ignored by git) as `export TOTALSEG_LICENSE=...`.

```bash
bash create_totalseg_env.local.sh     # environment in ~/envs/totalseg
export RSUPER_DATA=/path/to/data
bash run_all_totalseg.sh              # RSNA scans, then CHUM scans
bash run_totalseg_local.sh <folder>   # or a single folder of <ID>.nii.gz
```

Scans that already have their 12 structures are skipped.

## Output

```
$RSUPER_DATA/organ_masks/segmentations/segmented_organs_<ID>.nii.gz/<structure>.nii.gz
```

`segmented_organs_<ID>.nii.gz` is a folder. The dataset scripts rely on this name.
