# Unified MRI Feature Extraction Pipeline (`fs_pipeline`)

Publication-quality, modular extraction of subcortical/cortical ROI features from
FreeSurfer subject outputs for Alzheimer's Disease research. One command produces **one
unified feature dataset** that combines three feature families for the same 23 ROIs:

| Family | Provenance | What it is |
|---|---|---|
| `freesurfer_morphometry` | FreeSurfer | `.stats` measurements: volumes, voxel counts, surface area, grey-matter volume, cortical thickness, curvature, norm intensity stats |
| `freesurfer_voxel` | FreeSurfer | voxel-level intensity statistics and shape descriptors computed from the FreeSurfer volumes (nibabel) |
| `pyradiomics` | PyRadiomics | first order, shape, GLCM, GLRLM, GLSZM, GLDM and NGTDM features (`--enable-pyradiomics`) |

## 0. Unified pipeline architecture

```text
                    MRI scan (FreeSurfer recon-all output folder)
                                      |
                 identity: ParticipantID / ScanID / Visit / AcquisitionDate
                                      |
                        23 ROI segmentations (aseg.mgz, aparc+aseg.mgz)
                                      |
              +-----------------------+------------------------+
              |                                                |
   FreeSurfer extraction                            PyRadiomics extraction
   .stats tables + voxel family                     image = norm.mgz, mask = ROI label
   (extraction.py, voxel_features.py)               geometry verified first
              |                                     (radiomics_features.py)
              +-----------------------+------------------------+
                                      |
       harmonisation (unified.py): one long record per scan x ROI x feature,
       FeatureFamily + Provenance + ExtractionStatus, duplicate checks
                                      |
       per-family pivot on (ParticipantID, ScanID, Visit) -> outer one-to-one merge
                                      |
           master_features_wide.csv / master_features_long.csv + QC files
```

The two extraction modules stay independent inside each worker: a failure in one never
removes the other's values. Joining is always by keys, never by row order.

## 1. Project Overview

Given a directory of FreeSurfer `recon-all` outputs organized by diagnostic group, the
pipeline:

1. Auto-discovers every group folder and every subject (no hard-coded names).
2. Parses `aseg.stats`, `lh.aparc.stats`, `rh.aparc.stats` for a fixed set of 23 ROIs,
   supporting both the modern `# ColHeaders` format and the legacy `# TableCol`
   per-column format used by pre-5.x FreeSurfer.
3. Computes a second, independent feature family directly from the segmentation
   volumes (`mri/aseg.mgz`, `mri/aparc+aseg.mgz`) via `nibabel` — intensity
   distribution (mean/std/median/percentiles/skewness/kurtosis) and shape descriptors
   (recomputed volume, centroid, bounding box).
4. Validates that every expected ROI was actually found, logging and recording
   anything missing instead of silently producing `NaN`.
5. Exports every ROI as an individual binary `.nii.gz` mask, ready for PyRadiomics /
   MONAI / SimpleITK pipelines.
6. Writes a wide (one row per subject) table, a long/tidy table, a QC report, a
   missing-values report, and a segmentation summary.

## 2. Folder Structure

```
mri_feature_extraction/          # this repository
├── fs_pipeline/                 # the package
│   ├── __init__.py
│   ├── config.py                 # ROI lists, aliases, feature names, PipelineConfig
│   ├── models.py                 # Subject, MissingRecord, SegmentationRecord, SubjectResult
│   ├── parsing.py                # .stats parsing (ColHeaders + legacy TableCol)
│   ├── validation.py             # ROI coverage validation
│   ├── voxel_features.py         # nibabel-based voxel-level features
│   ├── extraction.py             # per-subject orchestration
│   ├── segmentation.py           # NIfTI ROI mask export
│   ├── dataset.py                # subject discovery + wide/long assembly
│   ├── qc.py                     # QC / missing-value / segmentation reports
│   ├── pipeline.py               # CLI entry point, multiprocessing
│   ├── identity.py               # ParticipantID / ScanID / Visit / AcquisitionDate
│   ├── radiomics_features.py     # PyRadiomics + image/mask geometry verification
│   ├── unified.py                # harmonisation, key-based merge, metadata, failures
│   ├── configs/radiomics_default.yaml  # documented PyRadiomics + alignment settings
│   └── __main__.py               # enables `python3 -m fs_pipeline ...`
├── tests/                        # pytest suite (runs on small synthetic FreeSurfer subjects)
├── index.html                    # static results dashboard (see section 11)
├── run_pipeline.py               # `python3 run_pipeline.py ...`
├── requirements.txt
├── requirements-radiomics.txt    # adds SimpleITK + PyRadiomics (for --enable-pyradiomics)
├── requirements-dev.txt          # adds pytest, scipy
├── .gitignore                    # keeps imaging data and outputs out of git
└── README.md
```

Your FreeSurfer subject data (`SMCI/ EMCI/ MCI/ LMCI/ AD_Preprocessed/ ...`) lives wherever you
like and is passed with `--data-root`; it is never part of this repository.

Input layout expected under `--data-root` (any group names, auto-discovered):

```
<data_root>/<Group>/<Subject>/mri/, stats/, surf/, label/
```

## 3. Installation

```bash
git clone https://github.com/Sai010607/mri_feature_extraction.git
cd mri_feature_extraction
python3 -m venv .venv && source .venv/bin/activate        # optional but recommended
pip install -r requirements.txt               # FreeSurfer-only pipeline
pip install -r requirements-radiomics.txt     # + PyRadiomics (needs git)
```

**PyRadiomics dependency.** `--enable-pyradiomics` needs `SimpleITK` and the official
`pyradiomics` package. The PyPI source release (3.1.0) no longer builds on Python 3.12+, so
`requirements-radiomics.txt` installs it from the official AIM-Harvard GitHub repository at a
pinned commit (`8ed5793`, version `3.1.1.dev111`). If you are on Python 3.8-3.11 and prefer PyPI,
`pip install pyradiomics==3.1.0` also works; record which one you used (the run writes the
installed version into `extraction_config.yaml`).

Core dependencies (`pandas`, `numpy`) are required always. `nibabel` is required for
voxel-level features and segmentation export (both on by default; disable with
`--no-voxel-features` / `--no-segmentations` if you only want the stats-table numbers —
if `nibabel` is missing and neither is disabled, the run stops immediately with a clear
message instead of producing a table full of error rows). `tqdm` is optional — progress
bars are skipped gracefully if it isn't installed.

## 4. Requirements

* Python 3.9+
* pandas, numpy, PyYAML
* SimpleITK, pyradiomics (only with `--enable-pyradiomics`)
* nibabel (only needed for voxel features / segmentation export)
* tqdm (optional, progress bars only)
* pytest (only to run the test suite, see `requirements-dev.txt`)

All of the above except pytest are listed in `requirements.txt`.

## 5. Usage

```bash
python3 run_pipeline.py \
    --data-root /home/sai/freesurfer_subjects \
    --groups SMCI EMCI MCI LMCI AD_Preprocessed \
    --output-dir output \
    --workers 4
```

Unified FreeSurfer + PyRadiomics run (one command, one master dataset):

```bash
python3 run_pipeline.py \
    --data-root /mnt/d/AD \
    --groups preprocessed \
    --output-dir output \
    --workers 4 \
    --enable-pyradiomics
```

Without `--enable-pyradiomics` the pipeline behaves exactly as before (FreeSurfer-only,
same `master_features_wide.csv` / `master_features_long.csv` layout).

`python3 -m fs_pipeline ...` is equivalent. `--data-root` is required (there is no built-in
default path).

Common flags:

| Flag | Meaning |
|---|---|
| `--data-root PATH` | **Required.** Root folder containing one subfolder per diagnostic group. |
| `--groups A B C` | Restrict to specific group folders (default: every subfolder). |
| `--output-dir PATH` | Where all outputs are written (default `fs_pipeline_output/`). |
| `--workers N` | Parallel subject processing via `ProcessPoolExecutor` (output files are identical for any `N`). |
| `--no-voxel-features` | Skip the nibabel-based voxel feature family. |
| `--no-segmentations` | Skip NIfTI mask export. |
| `--enable-pyradiomics` | Add the PyRadiomics family and write the unified master tables. |
| `--radiomics-config PATH` | YAML with PyRadiomics + alignment settings (default: `fs_pipeline/configs/radiomics_default.yaml`). |
| `--scan-manifest PATH` | CSV `ScanID` (= subject folder name) + any of `ParticipantID, Visit, AcquisitionDate`; overrides values parsed from folder names. |
| `--metadata-csv PATH` | Optional CSV (`SubjectID` + any of `Age, Sex, MMSE, Diagnosis, Scanner, AcquisitionDate`) left-joined onto the wide table. |
| `--log-level` | `DEBUG` / `INFO` / `WARNING` / `ERROR`. |

Excluding non-diagnostic folders (e.g. a `dump/` staging folder, or `fsaverage`) is
done the same way — either don't include them in `--groups`, or make sure they don't
contain a `stats/` subdirectory (subjects are only picked up if `stats/` exists).

## 6. Expected Outputs

Written to `--output-dir` (default `fs_pipeline_output/`):

| File | Contents |
|---|---|
| `master_features_wide.csv` | One row per subject. Columns: `SubjectID, Group`, metadata placeholders, then `<Region>_<Feature>` (stats-table) and `<Region>_vox_<Feature>` (voxel-level) for every ROI. |
| `master_features_long.csv` | Tidy format: `SubjectID, Group, Hemisphere, Region, Feature, Value` — one row per value. |
| `qc_report.txt` | Groups/subjects counts, success/failure counts, every ROI/feature that was missing for at least one subject, total and average processing time, and a per-subject failure list. |
| `missing_values.csv` | `SubjectID, Group, ROI, Feature, Reason` — every individual missing value, with `Feature="ALL"` (or `"vox_ALL"`) meaning the whole ROI was absent rather than a single column. |
| `segmentation_summary.csv` | `SubjectID, Group, Region, ROI_Label, Voxel_Count, Volume_mm3, Mask_File, Status` for every exported mask. |
| `processing.log` | Full log of the run (mirrors console output). |
| `segmented_regions/<Group>/<SubjectID>/<Region>.nii.gz` | One binary mask per ROI per subject. |

**Voxel-level feature definitions** (`<Region>_vox_<Feature>`): `NVoxels`, `Volume_mm3`
(voxel count × voxel volume), intensity `Mean / Std / Min / Max / Median / P5 / P95`
(`Std` is the population standard deviation, ddof=0), `Skewness`, `Kurtosis` (excess/Fisher,
so a normal distribution is 0), `CentroidX/Y/Z` (scanner-RAS millimetres) and
`BBoxDX/DY/DZ_mm` (bounding-box extent along each voxel axis, in mm). Intensities are read
from the first existing volume among `norm.mgz`, `brain.mgz`, `T1.mgz`; with `norm.mgz`,
`vox_Mean` reproduces the `normMean` column of `aseg.stats`, which is a handy sanity check.
Skewness/Kurtosis are recorded in `missing_values.csv` (not silently `NaN`) for the rare ROI
whose intensities are all identical.

**Column naming note:** stats-table columns keep FreeSurfer's own names exactly
(`Volume_mm3`, `normMean`, ...) for traceability back to the source `.stats` files,
rather than being renamed to generic labels like `"Volume"`.

### 6a. Unified output schema (`--enable-pyradiomics`)

| File | Contents |
|---|---|
| `master_features_wide.csv` | **One row per scan.** Identifier columns `SubjectID, Group, ParticipantID, ScanID, Visit, Age, Sex, MMSE, Diagnosis, Scanner, AcquisitionDate, IdentitySource, PipelineVersion, QC_Status, QC_FreeSurfer_ROIs_OK, QC_Voxel_ROIs_OK, QC_PyRadiomics_ROIs_OK`, then every feature. |
| `master_features_long.csv` | **One row per scan x ROI x feature**: `ParticipantID, ScanID, Visit, AcquisitionDate, Group, ROI, Hemisphere, FeatureFamily, Provenance, Feature, FeatureName, Value, ExtractionStatus`. |
| `feature_metadata.csv` | One row per feature column: `FeatureName, ROI, Feature, FeatureFamily, Provenance, FeatureClass, ImageType, ExtractionMethod, SourceFile, Description, Configuration`. |
| `extraction_failures.csv` | `ParticipantID, ScanID, Visit, Group, ROI, FeatureFamily, FailureType, Severity, Reason`. |
| `missing_values.csv` | as before; PyRadiomics adds `radiomics_ALL` (ROI not extracted) and per-feature non-finite rows. |
| `segmentation_summary.csv`, `qc_report.txt` | as before; the QC report gains a "Unified feature dataset" section. |
| `extraction_config.yaml` | pipeline version, library versions, CLI options, ROI labels, identity rules and the full PyRadiomics configuration used. |

`feature_metadata.csv`, `extraction_failures.csv` and `extraction_config.yaml` are also written
in FreeSurfer-only mode.

**Feature names** (wide columns, identical to `FeatureName` in the long table):

```text
Left_Hippocampus_Volume_mm3                  FreeSurfer .stats     (freesurfer_morphometry)
lh_Entorhinal_ThickAvg                       FreeSurfer .stats     (freesurfer_morphometry)
Left_Hippocampus_vox_Mean                    FreeSurfer voxel      (freesurfer_voxel)
Left_Hippocampus_original_firstorder_Mean    PyRadiomics           (pyradiomics)
Left_Hippocampus_original_glcm_Contrast      PyRadiomics           (pyradiomics)
Left_Hippocampus_original_glrlm_RunEntropy   PyRadiomics           (pyradiomics)
```

Existing FreeSurfer column names were kept unchanged so existing analysis code and the
dashboard keep working. The three families can never collide: stats columns use FreeSurfer's
own names, voxel columns contain `_vox_`, PyRadiomics columns contain the image type
(`_original_`, `_wavelet-…`, `_log-sigma-…`). The pipeline checks this before extraction starts
and refuses to run if any name would be duplicated. Provenance for every column is in
`feature_metadata.csv` and in the `FeatureFamily`/`Provenance` columns of the long table.

**Expected dimensions** with the default configuration (Original image only):

| Family | Per ROI | Columns |
|---|---|---|
| FreeSurfer `.stats` | 7 (19 subcortical), 9 (4 cortical) | 169 |
| FreeSurfer voxel | 17 | 391 |
| PyRadiomics | 107 (firstorder 18, shape 14, GLCM 24, GLRLM 16, GLSZM 16, GLDM 14, NGTDM 5) | 2461 |
| **Total features** | | **3021** (+17 identifier/QC columns = 3038 wide columns) |

The long table has 3021 rows per scan. Enabling Wavelet/LoG multiplies the PyRadiomics count.

**`ExtractionStatus`** (long table): `OK`; `MISSING` (value absent, reason in
`missing_values.csv`); `FAILED` (that family failed for that ROI or scan, reason in
`extraction_failures.csv`); `NONFINITE` (the library returned NaN/Inf). Every non-`OK` value is
empty in the CSVs. **No missing value is ever replaced by zero.**

**Joining keys.** Each family is pivoted on `ParticipantID + ScanID + Visit` separately and the
families are joined with an outer `merge(..., validate="one_to_one")`; in the long table the key
is `ParticipantID + ScanID + Visit + ROI (+ FeatureName)`. A scan where one family failed keeps
the other family's values.

### 6b. Scan identity and longitudinal data

* `ScanID` = the FreeSurfer subject folder name. Repeated scans of one participant are separate
  folders, so they always keep distinct ScanIDs and rows.
* `ParticipantID` = `--scan-manifest` value, else the ADNI PTID pattern `NNN_S_NNNN` found in the
  folder name, else the folder name itself (`IdentitySource = folder_name_fallback`; the QC report
  warns, because longitudinal linking is then not established).
* `Visit` (`bl`, `sc`, `m06`, `m12`, `y2`, `v03`, …) and `AcquisitionDate` (`YYYY-MM-DD`,
  `YYYY_MM_DD`, `YYYYMMDD`) are taken from the manifest or parsed from the folder name.
* The same ScanID in two group folders is a data-integrity error: both copies are excluded from
  the master tables and reported as `DUPLICATE_SCAN_RECORD`. Two scans of one participant at the
  same visit are kept and flagged `DUPLICATE_VISIT` (WARNING).

### 6c. PyRadiomics extraction configuration

All settings live in `fs_pipeline/configs/radiomics_default.yaml` (each one commented with its
rationale); copy it and pass `--radiomics-config` to change them. The file actually used is
recorded in `extraction_config.yaml`.

| Setting | Default | Why |
|---|---|---|
| Intensity image | first of `norm.mgz, nu.mgz, T1.mgz, orig.mgz` | `norm.mgz` is bias-corrected, skull-stripped and WM-normalised (110); same image as `aseg.stats` intensity columns and the voxel family; same grid as the masks. Segmentation volumes are refused as images. |
| Image types | `Original` only | Wavelet/LoG are commented out in the YAML; enable deliberately (8x / per-sigma feature counts). |
| Feature classes | firstorder, shape, glcm, glrlm, glszm, gldm, ngtdm | the seven requested families. |
| `binWidth` | 2 | fixed bin *width* keeps grey levels comparable across scans; gives roughly 20-40 bins on typical grey-matter ROIs of norm.mgz (PyRadiomics suggests 30-130). The QC report prints the estimated bin count so you can check it on your data. |
| `normalize` | false | norm.mgz is already normalised by FreeSurfer; per-image z-scoring would rescale each scan differently. Nothing is fitted across scans, so there is no leakage. |
| Resampling | none | FreeSurfer conformed space is already 1 mm isotropic for every scan. `resampledPixelSpacing` can be enabled in the YAML for non-conformed images. |
| `interpolator` | `sitkBSpline` | only used if resampling is enabled. |
| Dimensionality | 3D (`force2D: false`) | volumetric ROIs. |
| `label` | 1 | each ROI is passed as its own binary 0/1 mask. |
| `geometryTolerance` | 1e-4 mm | PyRadiomics' own second check, after the pipeline's check. |
| `correctMask` | false | PyRadiomics must never silently resample a misaligned mask. |
| `min_roi_voxels` | 27 | smaller ROIs are reported `ROI_TOO_SMALL` instead of producing unstable texture values. |

### 6d. Image / mask alignment requirements

Before PyRadiomics runs, for every scan:

1. The intensity image is found (`MISSING_IMAGE` otherwise), readable (`UNREADABLE_IMAGE`),
   has finite voxels (`NONFINITE_IMAGE`) and is not a 0/1 mask (`IMAGE_APPEARS_BINARY`).
2. Image and each segmentation volume have a valid geometry: 3D, finite non-singular affine,
   positive spacing consistent with the affine (`INVALID_GEOMETRY`).
3. Image and segmentation are compared on **all** of: array dimensions, voxel spacing,
   orientation (axis codes) and the full vox->RAS affine. Equal array shapes alone are not
   accepted. Any difference gives `GEOMETRY_MISMATCH` and no features for those ROIs.
4. Only if you set `geometry.on_mismatch: resample_mask` is the label volume resampled onto the
   image grid, with nearest-neighbour interpolation (labels are never blended); every affected
   ROI is flagged `MASK_RESAMPLED` (WARNING). Use this only for volumes from the same session.
5. Per ROI: `EMPTY_MASK` (label absent), `ROI_TOO_SMALL`, `MISSING_MASK`/`UNREADABLE_MASK`,
   `PYRADIOMICS_ERROR` (exception text kept).

Volumes are passed to SimpleITK in memory with an exact RAS->LPS conversion (tested voxel by
voxel), so physical positions are preserved. Original MRI and FreeSurfer files are only read,
never modified.

### 6e. Interpreting QC

* `QC_Status` (wide table): `COMPLETE` = all 23 ROIs extracted by every enabled family;
  `INCOMPLETE` = at least one ROI missing in at least one family (an `INCOMPLETE_RECORD` row in
  `extraction_failures.csv` lists the counts); `FAILED` = nothing extracted.
* `qc_report.txt` → "ROI extractions per family" reports successful and failed ROI extractions
  separately for FreeSurfer stats, voxel and PyRadiomics; "Failures / flags by type" summarises
  `extraction_failures.csv`; "Participant ID source" warns about folder-name fallbacks.
* `Severity = ERROR` means no features for that ROI/family; `WARNING` means the features are kept
  but you should look (resampled mask, intensity unavailable for the voxel family, duplicate visit).
* Decide inclusion/exclusion rules (e.g. drop `INCOMPLETE` scans, or impute) inside your
  cross-validation, on training folds only.

### 6f. Scientific limitations

* PyRadiomics texture features depend on scanner, field strength, sequence and FreeSurfer
  version. ADNI is multi-site: consider harmonisation (e.g. ComBat) fitted **on training data
  only**, and report the scanner distribution per group.
* `norm.mgz` intensities are FreeSurfer-normalised and stored as integers 0-255; texture
  partly reflects that normalisation and quantisation. Results with another image
  (`--radiomics-config` with `nu.mgz` first) are not interchangeable.
* `binWidth` changes GLCM/GLRLM/GLSZM/GLDM/NGTDM values; keep it fixed within a study.
* Shape features are computed from FreeSurfer's segmentation, so they inherit its errors; small
  structures (corpus callosum segments, third ventricle) are least stable.
* Thousands of correlated features with a few hundred subjects is a high overfitting risk:
  feature selection, scaling and any thresholds must be fitted inside cross-validation folds.
  The pipeline itself never uses diagnosis, groups or other subjects when computing a scan's
  features.
* Cortical ROIs come from `aparc+aseg.mgz` (volumetric), not surface-based texture.
* The synthetic tests verify the plumbing, alignment checks and merging; they do not validate
  the biological meaning of any feature.

## 7. ROIs Extracted (23 total)

Subcortical (19, from `aseg.stats` / `aseg.mgz`): Left/Right Hippocampus, Left/Right
Amygdala, Left/Right Putamen, Left/Right Thalamus Proper, Brain Stem, Left/Right
Lateral Ventricle, Third Ventricle, CC_Posterior, CC_Mid_Posterior, CC_Central,
CC_Mid_Anterior, CC_Anterior, Left/Right Cerebellum Cortex.

Cortical (4, from `lh/rh.aparc.stats` / `aparc+aseg.mgz`): Left/Right Entorhinal,
Left/Right Insula.

## 8. Version Compatibility Notes

* **Stats parsing** auto-detects `# ColHeaders` (FreeSurfer 5.x+) vs. legacy
  `# TableCol N ColHeader X` directives (pre-5.x) — no version flag needed.
* **Region aliases**: `Brain-Stem`/`Brainstem`, `Left-Thalamus`/`Left-Thalamus-Proper`
  (and Right-), `3rd-Ventricle`/`Third-Ventricle`, and both `_`/`-` corpus callosum
  spellings all map to one canonical name. Extend `config.ASEG_ALIASES` if you
  encounter another variant.
* **Feature aliases**: if a stats file uses bare `Mean/StdDev/Min/Max/Range` instead
  of `normMean/normStdDev/normMin/normMax/normRange`, the bare names are used as a
  fallback automatically (`config.ASEG_FEATURE_ALIASES`).
* **Cortical masks** are read from `mri/aparc+aseg.mgz` (FreeSurfer's own volumetric
  parcellation, generated by `mri_aparc2aseg` from `lh/rh.aparc.annot` during
  `recon-all`) rather than re-deriving a surface-to-volume ribbon projection from the
  raw `.annot` files by hand — this is both the standard, reproducible source for
  cortical ROI masks and avoids reimplementing FreeSurfer's own (non-trivial)
  ribbon-mapping algorithm.

## 9. Metadata Merging

`master_features_wide.csv` always includes empty `Age, Sex, MMSE, Diagnosis, Scanner,
AcquisitionDate` columns. Pass `--metadata-csv clinical.csv` (with a `SubjectID`
column matching your FreeSurfer subject folder names) to populate them via a left
join — this is entirely optional and never blocks extraction.

## 10. Troubleshooting

* **"Voxel-level features requested but nibabel is not installed"** — run
  `pip install nibabel --break-system-packages`, or pass `--no-voxel-features`.
* **A subject shows up with all-`None` features** — check `missing_values.csv` for
  that `SubjectID`; usually means `recon-all` didn't finish (missing `stats/` or
  `mri/aseg.mgz`).
* **Unexpected extra "groups" in the output** (e.g. `fsaverage`, a scratch/staging
  folder) — pass `--groups` explicitly to whitelist only your real diagnostic
  cohorts, or ensure stray folders don't contain a `stats/` subdirectory.
* **Multiprocessing and logging** — with `--workers > 1` on Linux (fork start
  method), per-subject progress logging still comes from the main process and is
  reliable; on macOS/Windows (spawn start method) some worker-side warning/error
  logs may not reach `processing.log`. Re-run with `--workers 1` if you need to
  debug a specific subject's warnings.
* **Volume shape mismatch** — if the intensity volume's grid differs from the
  segmentation's, intensity features for the affected ROIs are skipped and recorded in
  `missing_values.csv` as `vox_intensity` (geometry features are still written). If
  `aparc+aseg.mgz` has a different grid from `aseg.mgz`, its masks are exported but flagged
  `DIM_MISMATCH` in `segmentation_summary.csv`. A corrupt or unreadable `.mgz` only affects
  the ROIs that depend on it. Nothing crashes the whole run.
* **`Status` column in `segmentation_summary.csv`** — `OK`, `EMPTY` (label not present in the
  volume), `DIM_MISMATCH`, or `ERROR: <reason>`.

## 11. Results Dashboard

`index.html` (repository root) is a single-file, static web dashboard for browsing the pipeline's
outputs. Open it directly in a browser (double-click it, or `open index.html`) —
no server, no build step, no install needed.

Load `master_features_wide.csv`, `missing_values.csv`, and `qc_report.txt` through the file
pickers at the top of the page. Everything runs client-side in your browser; nothing is
uploaded anywhere, and none of your data is stored in this repository (see `.gitignore`).

It shows: total subjects and groups, how many subjects have complete vs. missing data, a
subjects-per-group chart, a region+feature comparison chart across groups (e.g. average
hippocampus volume per diagnostic group), a searchable missing-values table, the raw QC
report text, and a per-subject table for whichever region you select.

It needs an internet connection the first time it loads, because it pulls PapaParse and
Chart.js from a CDN; your data still never leaves the browser.

To publish it as a public webpage via GitHub Pages: in the repo's Settings → Pages, set the
source to the `main` branch and `/ (root)` folder. Because the page only ever reads files the
visitor picks from their own computer, publishing it exposes no data.

## 12. Reproducibility Notes

* No subject or group name is ever hard-coded — everything is discovered from the
  filesystem at run time.
* Every ROI, alias, feature name, and output path lives in `fs_pipeline/config.py`;
  no parsing function contains inline constants.
* All segmentation ID assumptions (`config.ASEG_SEGIDS`, `config.APARC_SEGIDS`) use
  the standard FreeSurferColorLUT values, stable across FreeSurfer releases.
* Exported masks preserve the source volume's affine, voxel spacing, orientation, and
  dimensions exactly (copied from `mri/aseg.mgz` / `mri/aparc+aseg.mgz`'s header),
  so radiomics features computed later line up voxel-for-voxel with the original MRI.

## 13. Tests

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests -q
```

`tests/test_radiomics_unified.py` adds PyRadiomics/unified tests on synthetic 48³ volumes:
first-order values checked against NumPy inside each mask, all seven feature classes,
23-ROI extraction, empty/too-small masks, missing image/mask, binary image rejection, geometry
mismatches (shifted affine with equal shape, spacing, flipped orientation, dimensions), the
explicit resample policy, RAS->LPS conversion, identity parsing and manifest, repeated scans,
duplicate scans, key-based merge (shuffled input gives an identical wide table), no duplicate
columns, wide/long value equality, cross-family failure isolation, and an end-to-end CLI run
with `--workers 1` vs `--workers 2` producing identical CSVs.

The suite builds small synthetic FreeSurfer subjects on the fly (both `# ColHeaders` and
legacy `# TableCol` stats files, `.mgz` volumes with anisotropic voxels and a non-trivial
affine) and checks, among other things, that the stats-table and voxel-level feature families
agree, that exported masks keep the source geometry, that missing ROIs/files/volumes are
reported with a reason instead of crashing, and that `--workers 1` and `--workers 2` write
byte-identical CSVs. No real patient data is needed or included.
