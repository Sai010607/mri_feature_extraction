"""
qc.py
=====
Quality-control reporting: per-subject progress logging, aggregate run
statistics (qc_report.txt), missing-value export (missing_values.csv), and
segmentation summary export (segmentation_summary.csv).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import pandas as pd

from .models import SegmentationRecord, SubjectResult

logger = logging.getLogger("fs_pipeline.qc")


def log_subject_progress(res: SubjectResult, group_index: int, group_total: int) -> None:
    """Print the per-subject progress block used for interactive/log monitoring."""
    status = "OK" if res.error is None else f"FAILED: {res.error}"
    n_missing_rois = len({m.roi for m in res.missing if m.feature in ("ALL", "vox_ALL", "radiomics_ALL")})
    logger.info("-" * 50)
    logger.info("Processing Group : %s", res.subject.group)
    logger.info("Subject %d / %d : %s", group_index, group_total, res.subject.subject_id)
    logger.info("Extracted ROIs : %d / %d", res.n_rois_found, res.n_rois_expected)
    logger.info("Missing ROIs : %d", n_missing_rois)
    logger.info("Status : %s", status)
    logger.info("-" * 50)


def write_missing_values(results: List[SubjectResult], path: Path) -> pd.DataFrame:
    """Write missing_values.csv: SubjectID, Group, ROI, Feature, Reason."""
    rows = [
        {"SubjectID": m.subject_id, "Group": m.group, "ROI": m.roi, "Feature": m.feature, "Reason": m.reason}
        for res in results for m in res.missing
    ]
    df = pd.DataFrame(rows, columns=["SubjectID", "Group", "ROI", "Feature", "Reason"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def write_segmentation_summary(records: List[SegmentationRecord], path: Path) -> pd.DataFrame:
    """Write segmentation_summary.csv."""
    rows = [
        {
            "SubjectID": r.subject_id, "Group": r.group, "Region": r.region,
            "ROI_Label": r.roi_label, "Voxel_Count": r.voxel_count,
            "Volume_mm3": r.volume_mm3, "Mask_File": r.mask_file, "Status": r.status,
        }
        for r in records
    ]
    df = pd.DataFrame(rows, columns=[
        "SubjectID", "Group", "Region", "ROI_Label", "Voxel_Count", "Volume_mm3", "Mask_File", "Status",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def generate_qc_report(
    results: List[SubjectResult],
    missing_df: pd.DataFrame,
    total_elapsed_seconds: float,
    path: Path,
) -> None:
    """Write qc_report.txt summarizing the whole run."""
    n_subjects = len(results)
    n_success = sum(1 for r in results if r.error is None)
    n_failed = n_subjects - n_success
    groups = sorted({r.subject.group for r in results})

    if not missing_df.empty:
        roi_level_mask = missing_df["Feature"].isin(["ALL", "vox_ALL", "radiomics_ALL"])
        missing_rois = sorted(missing_df.loc[roi_level_mask, "ROI"].unique())
        missing_features = sorted(missing_df.loc[~roi_level_mask, "Feature"].unique())
    else:
        missing_rois, missing_features = [], []

    avg_time = (total_elapsed_seconds / n_subjects) if n_subjects else 0.0

    lines = [
        "FreeSurfer AD Morphometric Extraction -- QC Report",
        "=" * 55,
        f"Number of Groups            : {len(groups)} ({', '.join(groups)})",
        f"Number of Subjects           : {n_subjects}",
        f"Successful Subjects          : {n_success}",
        f"Failed Subjects              : {n_failed}",
        f"Missing ROIs (any subject)   : {len(missing_rois)}",
        f"  -> {', '.join(missing_rois) if missing_rois else 'none'}",
        f"Missing Features (any subj.) : {len(missing_features)}",
        f"  -> {', '.join(missing_features) if missing_features else 'none'}",
        f"Total Processing Time        : {total_elapsed_seconds:.2f} s",
        f"Average Time per Subject     : {avg_time:.2f} s",
        "",
        "Failed subjects detail:",
    ]
    for r in results:
        if r.error is not None:
            lines.append(f"  - {r.subject.group}/{r.subject.subject_id}: {r.error}")
    if n_failed == 0:
        lines.append("  (none)")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    logger.info("QC report written to %s", path)


def append_unified_report(path: Path, results, kept, failures_df: pd.DataFrame, long_df: pd.DataFrame, cfg) -> None:
    """
    Append the unified-dataset section to qc_report.txt: scan-level QC status,
    successful vs failed ROI extractions per feature family, failure types,
    identity sources, and (PyRadiomics) the estimated grey-level bin count.
    """
    from . import config as _cfg
    from .unified import scan_qc

    n_roi = len(_cfg.ALL_ROI_NAMES)
    lines = ["", "Unified feature dataset", "=" * 55,
             f"Mode                         : {'FreeSurfer + voxel + PyRadiomics (unified)' if cfg.enable_pyradiomics else 'FreeSurfer-only (legacy tables)'}",
             f"Scans in master tables       : {len(kept)} of {len(results)}"]
    status = pd.Series([scan_qc(r, cfg.compute_voxel_features)["QC_Status"] for r in kept], dtype=object)
    for s in ("COMPLETE", "INCOMPLETE", "FAILED"):
        lines.append(f"  Scans {s:<10}           : {int((status == s).sum())}")
    sources = pd.Series([r.identity.source for r in kept], dtype=object).value_counts()
    lines.append("Participant ID source        : " + (", ".join(f"{k}={v}" for k, v in sources.items()) or "n/a"))
    if "folder_name_fallback" in sources:
        lines.append("  WARNING: some ParticipantIDs fell back to the folder name -- longitudinal linking "
                     "is NOT established for those scans; supply --scan-manifest.")

    lines += ["", "ROI extractions per family (successful / failed of attempted):"]
    fams = [("FreeSurfer stats", lambda r: 0 if r.error else r.n_rois_found)]
    if cfg.compute_voxel_features:
        fams.append(("FreeSurfer voxel", lambda r: 0 if r.error else
                     n_roi - len({m.roi for m in r.missing if m.feature == "vox_ALL"})))
    if cfg.enable_pyradiomics:
        fams.append(("PyRadiomics", lambda r: len(r.radiomics)))
    total = n_roi * len(kept)
    for name, ok_fn in fams:
        ok = sum(ok_fn(r) for r in kept)
        lines.append(f"  {name:<18}: {ok} successful / {total - ok} failed of {total}")

    counts = long_df["ExtractionStatus"].value_counts()
    lines.append("Feature values by status     : " + ", ".join(f"{k}={v}" for k, v in counts.items()))

    lines += ["", "Failures / flags by type (extraction_failures.csv):"]
    if failures_df.empty:
        lines.append("  (none)")
    else:
        grp = failures_df.groupby(["FeatureFamily", "FailureType", "Severity"]).size()
        for (fam, ftype, sev), n in grp.items():
            lines.append(f"  {fam:<24} {ftype:<30} {sev:<8} {n}")

    if cfg.enable_pyradiomics:
        bins = [b for r in kept for b in (r.radiomics_info.get("n_bins") or {}).values()]
        images = pd.Series([r.radiomics_info.get("image", "") for r in kept], dtype=object).value_counts()
        lines += ["", "PyRadiomics", "-" * 55,
                  "Intensity image used         : " + (", ".join(f"{k or 'none'}={v}" for k, v in images.items()) or "n/a")]
        if bins:
            b = pd.Series(bins)
            lines.append(f"Estimated grey-level bins    : median {b.median():.0f}, range {b.min()}-{b.max()} "
                         "(PyRadiomics suggests ~30-130; adjust binWidth if far outside)")

    with path.open("a") as fh:
        fh.write("\n".join(lines) + "\n")
