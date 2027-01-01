<h1 align="center">R-SuperCerv</h1>
<p align="center"><b>Can radiology reports replace voxel masks to segment brain hemorrhages on CT?</b></p>
<p align="center">Research internship at ILLS, Montréal · 2026 · Paul Do Carmo Silva</p>

Drawing 3D masks by hand is slow and expensive, but every hospital scan already comes with a written report. [R-Super](https://github.com/MrGiovanni/R-Super) (MICCAI 2025) uses those reports to train tumor segmentation models. This project adapts the idea to **intracranial hemorrhage** on non-contrast head CT (the internship report calls it R-SuperHem), and asks a simple question: **do reports still help once a model has seen a few masks?**

**Short answer: not at this scale, and the experiments show why.** With only 25 masks, the model already measures the lesion better than the report describes it.

<p align="center"><img src="assets/example.png" width="560" alt="Head CT with ICH, IVH and PHE masks"></p>
<p align="center"><i>The three lesion types to segment, on a scan from the RSNA cohort.</i></p>

## How it works

![Pipeline](assets/pipeline.png)

## Key results

### 1. A few masks are enough for ICH

![Dice vs number of masks](assets/generalization.png)

A model trained on 25 RSNA masks reaches a median Dice of 0.84 on RSNA and 0.86 on scans from another hospital (CHUM). Fresh blood is bright on CT and looks the same everywhere. Intraventricular hemorrhage (IVH) is harder and leaves real room for improvement. The gap on edema (PHE) mostly comes from different annotation styles.

### 2. Adding reports does not help

![Effect of report supervision](assets/results.png)

Models trained with reports are scored on the 54 RSNA test scans only, because most CHUM scans with a mask belong to the report training split.

- **Original R-Super losses (ICH, 25 masks):** Dice on RSNA drops from 0.84 to 0.72 with the reports of the initial scans, and to 0.42 with all reports.
- **ICH, size loss and anchor:** on RSNA, adding report volumes leaves the model unchanged at best, and lowers Dice by up to 0.10.
- **IVH:** the same loss works with the *true* volume (0.568 to 0.625, against 0.489 for the same fine-tuning without the loss), but the reports do not give that volume. Bounds derived from the text make the model worse.

### 3. Why

![Why reports fail](assets/why_reports_fail.png)

- **Wrong place.** The brain structure named in the report contains only 9% of the lesion (median): blood deforms the anatomy, so the automatic structure masks fail exactly where they are needed.
- **Noisy volume.** Volume estimated from the reported diameters has three times the error of the 25-mask model.
- **Wrong target.** Even the exact volume changes Dice by less than 0.01. The remaining errors come from where the voxels are, not from how many there are.

> **Takeaway:** a weak label only helps when it knows something the model does not.

## Methods

| Component | Idea | Code |
|---|---|---|
| Report extraction | A local LLM (Qwen2.5-72B, served with vLLM) turns French reports into type, size, structure and side | [`report_extraction/`](report_extraction/) |
| Volume from diameters | ABC/2 formula, with the missing third axis set to the longest one | [`report_to_rsuper_metadata.py`](report_extraction/report_to_rsuper_metadata.py) |
| Intensity pseudo-mask | Keep the bright component, on the reported side, closest to the reported volume | [`make_ich_pseudomasks.py`](rsuper_train/dataset_conversion/make_ich_pseudomasks.py) |
| Size loss + anchor | Penalize volumes outside a band around the reported one, and supervise only the voxels that are certain | [`size_loss.py`](rsuper_train/training/size_loss.py) |
| Presence loss (IVH) | Pool the prediction around the ventricles into one score, trained with the yes/no flag of the report | [`ivh_presence_loss.py`](rsuper_train/training/ivh_presence_loss.py) |

![Size loss and anchor](assets/losses.png)

The segmentation network is a 3D MedFormer with 15 output classes: 12 brain structures from TotalSegmentator, plus ICH, IVH and PHE.

## Data

| Cohort | Content | Use |
|---|---|---|
| RSNA | 359 CT scans with ICH, IVH and PHE masks | 305 train, 54 test |
| CHUM (private) | 201 CT scans with French reports (65 initial, 136 follow-up), later extended to 275 for the IVH volume experiments | report supervision; 65 masks to evaluate the models trained on RSNA masks only |

The 65 CHUM masks evaluate the models trained on RSNA masks only. CHUM masks are never used as voxel labels, but they give the target volume in the "true volume" experiments and were used to set a few loss constants (volume tolerance, presence thresholds, IVH volume bounds). No data or model weights are included in this repository.

## Repository structure

```
report_extraction/   reports -> structured variables -> volumes
organ_masks/         brain structures with TotalSegmentator
rsuper_train/
  dataset_conversion/  resampling, .npz files, splits, pseudo-masks
  training/            losses, datasets, validation
  model/               3D MedFormer
  run_*.sh             one script per experiment
  eval_*.py            evaluation
nnunet/              nnU-Net baseline
scripts/slurm/       the same jobs for a SLURM cluster
assets/              figures of this page
```

## Reproduce

```bash
python3.10 -m venv ~/envs/rsuper && source ~/envs/rsuper/bin/activate   # the scripts load this path
pip install -r rsuper_train/requirements-rsuper.txt   # install the torch build that matches your CUDA version
export RSUPER_DATA=/path/to/data
```

| Experiment | Script |
|---|---|
| Mask sweep, 5 to 305 masks | `rsuper_train/run_sweep15.sh` |
| Original R-Super losses | `rsuper_train/run_sweep.sh` |
| ICH size loss with anchor | `rsuper_train/run_reports_experiments.sh` |
| ICH, true volume vs report volume | `rsuper_train/run_ich_oracle_report.sh` |
| IVH presence loss | `rsuper_train/run_ivh_presence.sh` |
| IVH size loss, true volume | `rsuper_train/run_ivh_size.sh` |
| IVH size loss, report bounds | `rsuper_train/run_ivh_reportonly_night.sh` |

The data are not public, so these scripts document the experiments rather than run out of the box. Each folder has its own README with inputs, outputs and commands.

## Limitations

- 201 to 275 report scans, while R-Super was designed for thousands. A small gain at larger scale cannot be ruled out.
- The LLM extraction was scored on only 12 annotated reports.

## Credits

Built on [R-Super](https://github.com/MrGiovanni/R-Super) (Bassi et al., MICCAI 2025, CC BY-NC-ND 4.0): the network, augmentation, metrics and training loop come from their code. Report extraction, pseudo-masks, size and presence losses, data preparation and evaluation were written for this project. Also uses MedFormer, TotalSegmentator, nnU-Net and the size constraint of Kervadec et al. (2019).
