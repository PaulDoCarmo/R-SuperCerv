# report_extraction: from French reports to training labels

A local LLM reads each radiology report and lists its lesions (type, size, structure, side). The sizes are then converted to volumes. Everything runs offline on one GPU, so the reports never leave the machine.

```
reports (.txt or .json)
  -> reports.csv                          csv_builders/
  -> raw LLM answers                      LLM_inference/ (Qwen2.5-72B-Instruct-AWQ, vLLM)
  -> cleaned table, normalized anatomy    postprocess.py, format_metrics.py
  -> volume and structure per lesion      report_to_rsuper_metadata.py
  -> yes/no IVH flag per scan             build_ivh_flags.py
```

## Run

The 72B model needs about 44 GB of GPU memory.

```bash
bash create_report_env.local.sh          # environment in ~/envs/report
source ~/envs/report/bin/activate
export RSUPER_DATA=/path/to/data
RE=$RSUPER_DATA/report_extraction

huggingface-cli download Qwen/Qwen2.5-72B-Instruct-AWQ --local-dir $RE/HFModels/Qwen2.5-72B-Instruct-AWQ
python csv_builders/build_reports_csv_from_txt.py /path/to/reports $RE     # writes reports.csv

bash run_pipeline_prompt6.sh             # inference, cleaning, volumes -> metadata_prompt6/
python build_ivh_flags.py --input $RE/format/prompt6/<file>_formated.csv --output $RE/metadata_prompt6/ivh_flags.csv
```

`run_pipeline_prompt6_incremental.sh` adds a new batch without re-reading the old reports. `run_pipeline_prompt6_rsna.sh` processes the RSNA reports.

## Prompts

`LLM_inference/LLM_inference.py` keeps the six versions of the prompt. Prompt 6 is prompt 5 plus indirect descriptions of IVH, such as blood "reaching the third ventricle".

All reported results use prompt 6. The pipelines write its tables to `metadata_prompt6/`, which the IVH scripts read. The ICH scripts read `metadata/`, so copy the prompt 6 tables there before running them.

## Volume

Volume is ABC/2, computed from the reported diameters.

- **Two diameters:** the third axis is set to the longest one with `--third_axis equal_A`, because the true height is closer to A than to B. The pipelines pass this option. The default of `report_to_rsuper_metadata.py` is still `equal_B`, so add it when you call the script directly.
- **One diameter:** the lesion is treated as a sphere-like shape (A = B = C).
- **No size:** the volume is marked unknown.

## Output

| File | Content |
|---|---|
| `ich_per_tumor_metadata.csv` | one row per lesion: `BDMAP_ID`, `Standardized Location`, `lateralization`, `diameter_mm_1..3`, `volume_mm3` |
| `ich_per_CT_metadata.csv` | one row per scan |
| `ivh_flags.csv` | `BDMAP_ID`, `y_ivh` |

A lesion that spans two structures lists them as `frontal_lobe / parietal_lobe`. A structure with no matching mask is written `UNMAPPED`.

## Extraction quality

`raw_to_all_metrics.sh` compares the extraction with a manually annotated table, using the scripts in `compute_metrics/`.
