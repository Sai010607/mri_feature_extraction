"""
unified.py
==========
Feature harmonisation and integration: turns every SubjectResult (FreeSurfer
stats-table family, voxel family and, when enabled, PyRadiomics family) into

* one tidy long table   -- one row per scan x ROI x feature, with
                           FeatureFamily, Provenance and ExtractionStatus;
* one wide master table -- one row per scan, built by pivoting each family
                           separately on the scan keys and joining the
                           families with an explicit key-based outer merge
                           (``validate="one_to_one"``), never by row order;
* feature_metadata, extraction_failures and per-scan QC status.

Missing values stay missing (NaN/empty) -- nothing is replaced by zero. A
family that failed for an ROI never removes the other family's values for
that ROI: its rows are kept with ExtractionStatus = FAILED.
"""

from __future__ import annotations

import logging
import math
from functools import reduce
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from . import __version__, config
from .dataset import _split_region_feature
from .identity import resolve_identity
from .models import FailureRecord, SubjectResult

logger = logging.getLogger("fs_pipeline.unified")

KEYS = list(config.SCAN_KEY_COLUMNS)  # ParticipantID, ScanID, Visit
LONG_COLUMNS = [
    "ParticipantID", "ScanID", "Visit", "AcquisitionDate", "Group", "ROI", "Hemisphere",
    "FeatureFamily", "Provenance", "Feature", "FeatureName", "Value", "ExtractionStatus",
]
FAILURE_COLUMNS = [
    "ParticipantID", "ScanID", "Visit", "Group", "ROI", "FeatureFamily", "FailureType", "Severity", "Reason",
]
METADATA_COLUMNS_OUT = [
    "FeatureName", "ROI", "Feature", "FeatureFamily", "Provenance", "FeatureClass", "ImageType",
    "ExtractionMethod", "SourceFile", "Description", "Configuration",
]
PROVENANCE = {
    config.FAMILY_FS_STATS: "FreeSurfer",
    config.FAMILY_FS_VOXEL: "FreeSurfer",
    config.FAMILY_RADIOMICS: "PyRadiomics",
}


class DuplicateFeatureError(ValueError):
    """Two feature families would write the same column name."""


# ------------------------------------------------------------------ expected columns
def expected_fs_columns(compute_voxel_features: bool) -> List[str]:
    cols = [f"{r}_{f}" for r in config.ASEG_REGIONS for f in config.ASEG_FEATURES]
    cols += [f"{h}_{b}_{f}" for h in ("lh", "rh") for b in config.APARC_REGION_BASENAMES for f in config.APARC_FEATURES]
    if compute_voxel_features:
        cols += [f"{r}_vox_{f}" for r in config.ALL_ROI_NAMES for f in config.VOX_FEATURES]
    return cols


def radiomics_columns(radiomics_keys: Sequence[str]) -> List[str]:
    return [f"{roi}_{key}" for roi in config.ALL_ROI_NAMES for key in radiomics_keys]


def validate_unique_feature_names(fs_columns: Iterable[str], radiomics_keys: Sequence[str]) -> None:
    """Fail before any extraction if two families (or one family twice) would share a column name."""
    from collections import Counter
    counts = Counter(list(fs_columns) + radiomics_columns(radiomics_keys))
    dupes = sorted(c for c, k in counts.items() if k > 1)
    if dupes:
        raise DuplicateFeatureError(f"duplicate feature column names: {dupes[:10]}")


def _hemisphere(roi: str) -> str:
    if roi.startswith(("Left", "lh_")):
        return "Left"
    if roi.startswith(("Right", "rh_")):
        return "Right"
    return ""


def _fs_family(feature: str) -> str:
    return config.FAMILY_FS_VOXEL if feature.startswith("vox_") else config.FAMILY_FS_STATS


# ------------------------------------------------------------------ identity + duplicates
def ensure_identity(res: SubjectResult) -> None:
    if res.identity is None:
        res.identity = resolve_identity(res.subject.subject_id)


def find_duplicate_scans(results: List[SubjectResult]) -> Tuple[List[SubjectResult], List[FailureRecord]]:
    """
    Scans whose ScanID appears more than once (e.g. the same folder copied
    into two diagnostic groups) cannot be keyed unambiguously and could leak
    one scan into two classes. They are excluded from the master tables and
    reported. Two different scans of one participant at the same visit are
    kept (distinct ScanIDs) but flagged as a WARNING.
    """
    by_scan: Dict[str, List[SubjectResult]] = {}
    for r in results:
        ensure_identity(r)
        by_scan.setdefault(r.identity.scan_id, []).append(r)
    kept, flags = [], []
    for scan_id, group in by_scan.items():
        if len(group) > 1:
            where = ", ".join(f"{r.subject.group}/{scan_id}" for r in group)
            for r in group:
                flags.append(FailureRecord(scan_id, r.subject.group, "ALL", "unified", "DUPLICATE_SCAN_RECORD",
                                           f"ScanID occurs {len(group)} times ({where}); excluded from master tables"))
        else:
            kept.append(group[0])

    by_visit: Dict[Tuple[str, str], List[SubjectResult]] = {}
    for r in kept:
        if r.identity.visit and r.identity.source != "folder_name_fallback":
            by_visit.setdefault((r.identity.participant_id, r.identity.visit), []).append(r)
    for (pid, visit), group in by_visit.items():
        if len(group) > 1:
            ids = ", ".join(r.identity.scan_id for r in group)
            for r in group:
                flags.append(FailureRecord(r.identity.scan_id, r.subject.group, "ALL", "unified", "DUPLICATE_VISIT",
                                           f"participant {pid} has {len(group)} scans at visit {visit} ({ids}); "
                                           "all kept with distinct ScanIDs", severity="WARNING"))
    return kept, flags


# ------------------------------------------------------------------ failures
def freesurfer_failures(res: SubjectResult) -> List[FailureRecord]:
    """FailureRecords derived from the FreeSurfer families' MissingRecords / subject error."""
    sid, grp = res.subject.subject_id, res.subject.group
    out = []
    if res.error is not None:
        for roi in config.ALL_ROI_NAMES:
            out.append(FailureRecord(sid, grp, roi, config.FAMILY_FS_STATS, "FREESURFER_EXTRACTION_FAILED", res.error))
        return out
    for m in res.missing:
        if m.feature == "ALL":
            out.append(FailureRecord(sid, grp, m.roi, config.FAMILY_FS_STATS, "FREESURFER_ROI_MISSING", m.reason))
        elif m.feature == "vox_ALL":
            out.append(FailureRecord(sid, grp, m.roi, config.FAMILY_FS_VOXEL, "VOXEL_ROI_MISSING", m.reason))
        elif m.feature == "vox_intensity":
            out.append(FailureRecord(sid, grp, m.roi, config.FAMILY_FS_VOXEL, "VOXEL_INTENSITY_UNAVAILABLE",
                                     m.reason, severity="WARNING"))
    return out


# ------------------------------------------------------------------ long table
def _status_value(value, base_missing: str) -> Tuple[Optional[float], str]:
    if value is None:
        return None, base_missing
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None, "NONFINITE"
    if not math.isfinite(v):
        return None, "NONFINITE"
    return v, "OK"


def build_long(
    results: List[SubjectResult],
    compute_voxel_features: bool,
    radiomics_keys: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Unified tidy table. ``radiomics_keys=None`` means the PyRadiomics family is disabled."""
    fs_cols = expected_fs_columns(compute_voxel_features)
    fs_split = [(c, *_split_region_feature(c)) for c in fs_cols]
    rows = []
    for res in results:
        ensure_identity(res)
        ident = res.identity
        base = (ident.participant_id, ident.scan_id, ident.visit, ident.acquisition_date, res.subject.group)

        fs_missing = "FAILED" if res.error is not None else "MISSING"
        for col, roi, feat in fs_split:
            fam = _fs_family(feat)
            value, status = _status_value(res.features.get(col), fs_missing)
            rows.append(base + (roi, _hemisphere(roi), fam, PROVENANCE[fam], feat, col, value, status))

        if radiomics_keys is not None:
            for roi in config.ALL_ROI_NAMES:
                roi_feats = res.radiomics.get(roi)
                for key in radiomics_keys:
                    if roi_feats is None:
                        value, status = None, "FAILED"
                    elif key not in roi_feats:
                        value, status = None, "MISSING"
                    else:
                        value, status = _status_value(roi_feats[key], "NONFINITE")
                    rows.append(base + (roi, _hemisphere(roi), config.FAMILY_RADIOMICS, "PyRadiomics",
                                        key, f"{roi}_{key}", value, status))

    df = pd.DataFrame.from_records(rows, columns=LONG_COLUMNS)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce").astype(float)
    dup = df.duplicated(subset=KEYS + ["FeatureName"])
    if dup.any():
        raise DuplicateFeatureError(
            "duplicate scan/feature records in long table: "
            f"{df.loc[dup, ['ScanID', 'FeatureName']].head(5).values.tolist()}"
        )
    return df


# ------------------------------------------------------------------ per-scan QC
def scan_qc(res: SubjectResult, compute_voxel_features: bool) -> Dict[str, object]:
    n = len(config.ALL_ROI_NAMES)
    fs_ok = 0 if res.error is not None else res.n_rois_found
    vox_missing = {m.roi for m in res.missing if m.feature == "vox_ALL"}
    vox_ok = (0 if res.error is not None else n - len(vox_missing)) if compute_voxel_features else None
    rad_ok = len(res.radiomics) if res.radiomics_enabled else None

    counts = [fs_ok] + [c for c in (vox_ok, rad_ok) if c is not None]
    if all(c == n for c in counts):
        status = "COMPLETE"
    elif all(c == 0 for c in counts):
        status = "FAILED"
    else:
        status = "INCOMPLETE"
    return {
        "QC_Status": status,
        "QC_FreeSurfer_ROIs_OK": fs_ok,
        "QC_Voxel_ROIs_OK": vox_ok,
        "QC_PyRadiomics_ROIs_OK": rad_ok,
    }


def incomplete_record_flags(results: List[SubjectResult], compute_voxel_features: bool) -> List[FailureRecord]:
    out = []
    for r in results:
        q = scan_qc(r, compute_voxel_features)
        if q["QC_Status"] != "COMPLETE":
            parts = [f"FreeSurfer {q['QC_FreeSurfer_ROIs_OK']}/23"]
            if q["QC_Voxel_ROIs_OK"] is not None:
                parts.append(f"voxel {q['QC_Voxel_ROIs_OK']}/23")
            if q["QC_PyRadiomics_ROIs_OK"] is not None:
                parts.append(f"PyRadiomics {q['QC_PyRadiomics_ROIs_OK']}/23")
            out.append(FailureRecord(r.subject.subject_id, r.subject.group, "ALL", "unified",
                                     "INCOMPLETE_RECORD", f"{q['QC_Status']}: ROIs extracted -- " + ", ".join(parts),
                                     severity="WARNING"))
    return out


# ------------------------------------------------------------------ wide table
def build_wide(long_df: pd.DataFrame, results: List[SubjectResult], compute_voxel_features: bool) -> pd.DataFrame:
    """
    One row per scan. Each provenance family is pivoted on the scan keys on its
    own, then the families are joined with an outer, one-to-one merge on
    ParticipantID + ScanID + Visit.
    """
    scan_rows = []
    for r in results:
        ensure_identity(r)
        row = {
            "SubjectID": r.identity.scan_id, "Group": r.subject.group,
            "ParticipantID": r.identity.participant_id, "ScanID": r.identity.scan_id, "Visit": r.identity.visit,
        }
        for col in config.METADATA_COLUMNS:
            row[col] = None
        row["AcquisitionDate"] = r.identity.acquisition_date or None
        row["IdentitySource"] = r.identity.source
        row["PipelineVersion"] = __version__
        row.update(scan_qc(r, compute_voxel_features))
        scan_rows.append(row)
    scans = pd.DataFrame.from_records(scan_rows)
    if scans.empty:
        return scans

    family_frames = []
    feature_order: List[str] = []
    for provenance in ("FreeSurfer", "PyRadiomics"):
        sub = long_df[long_df["Provenance"] == provenance]
        if sub.empty:
            continue
        if provenance == "FreeSurfer":
            order = sorted(sub["FeatureName"].unique())  # same column order as the legacy wide table
        else:
            # canonical, input-order independent: ROI order of config, then feature key
            roi_rank = {r: i for i, r in enumerate(config.ALL_ROI_NAMES)}
            pairs = sub[["ROI", "Feature", "FeatureName"]].drop_duplicates()
            order = [t.FeatureName for t in sorted(pairs.itertuples(index=False),
                                                   key=lambda t: (roi_rank.get(t.ROI, 1e9), t.Feature))]
        feature_order += order
        wide = sub.pivot(index=KEYS, columns="FeatureName", values="Value").reset_index()
        family_frames.append(wide[KEYS + order])

    features = reduce(lambda a, b: a.merge(b, on=KEYS, how="outer", validate="one_to_one"), family_frames)
    out = scans.merge(features, on=KEYS, how="left", validate="one_to_one")
    id_cols = list(scans.columns)
    out = out[id_cols + feature_order]
    return out.sort_values(["Group", "ScanID"]).reset_index(drop=True)


def order_wide_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Re-apply the identifier-first column order (merge_metadata moves columns)."""
    front = ["SubjectID", "Group", "ParticipantID", "ScanID", "Visit"] + config.METADATA_COLUMNS + [
        "IdentitySource", "PipelineVersion", "QC_Status", "QC_FreeSurfer_ROIs_OK", "QC_Voxel_ROIs_OK",
        "QC_PyRadiomics_ROIs_OK"]
    front = [c for c in front if c in df.columns]
    return df[front + [c for c in df.columns if c not in front]]


# ------------------------------------------------------------------ metadata + failures tables
def failures_dataframe(results: List[SubjectResult], extra: List[FailureRecord]) -> pd.DataFrame:
    ident = {}
    for r in results:
        ensure_identity(r)
        ident[(r.subject.group, r.subject.subject_id)] = r.identity
    rows = []
    for f in [f for r in results for f in r.failures] + extra:
        i = ident.get((f.group, f.subject_id))
        rows.append({
            "ParticipantID": i.participant_id if i else "", "ScanID": f.subject_id,
            "Visit": i.visit if i else "", "Group": f.group, "ROI": f.roi, "FeatureFamily": f.family,
            "FailureType": f.failure_type, "Severity": f.severity, "Reason": f.reason,
        })
    df = pd.DataFrame(rows, columns=FAILURE_COLUMNS)
    return df.drop_duplicates().sort_values(["Group", "ScanID", "FeatureFamily", "ROI", "FailureType"]).reset_index(drop=True)


def feature_metadata(long_df: pd.DataFrame, compute_voxel_features: bool, radiomics_cfg: Optional[dict]) -> pd.DataFrame:
    feats = long_df.drop_duplicates("FeatureName")[["FeatureName", "ROI", "Feature", "FeatureFamily", "Provenance"]]
    rows = []
    rad_desc: Dict[str, str] = {}
    rad_config = ""
    if radiomics_cfg is not None:
        from .radiomics_features import feature_description, library_versions
        s = radiomics_cfg["pyradiomics"].get("setting") or {}
        img = "/".join(radiomics_cfg["pipeline"]["image_candidates"])
        rad_config = (
            f"pyradiomics {library_versions().get('pyradiomics', '?')}; image=first of {img}; "
            f"binWidth={s.get('binWidth')}; normalize={s.get('normalize', False)}; "
            f"resampledPixelSpacing={s.get('resampledPixelSpacing')}; force2D={s.get('force2D', False)}; "
            f"label={s.get('label', 1)}; geometryTolerance={s.get('geometryTolerance')}; "
            f"geometry.on_mismatch={radiomics_cfg['pipeline']['geometry']['on_mismatch']}; "
            "full settings in extraction_config.yaml"
        )
    for t in feats.itertuples(index=False):
        roi_vol = config.ROI_SOURCE_VOLUME.get(t.ROI, "")
        if t.FeatureFamily == config.FAMILY_FS_STATS:
            src = "stats/aseg.stats" if t.ROI in config.ASEG_SEGIDS else f"stats/{t.ROI[:2]}.aparc.stats"
            rows.append([t.FeatureName, t.ROI, t.Feature, t.FeatureFamily, t.Provenance,
                         src.split("/")[-1], "", "FreeSurfer recon-all statistics table (parsed)", src,
                         config.FEATURE_DESCRIPTIONS.get(t.Feature, ""), "as computed by FreeSurfer"])
        elif t.FeatureFamily == config.FAMILY_FS_VOXEL:
            geometric = t.Feature in ("vox_NVoxels", "vox_Volume_mm3") or "Centroid" in t.Feature or "BBox" in t.Feature
            rows.append([t.FeatureName, t.ROI, t.Feature, t.FeatureFamily, t.Provenance,
                         "shape" if geometric else "intensity", "", "voxel statistics (nibabel) on FreeSurfer volumes",
                         f"mri/{roi_vol} label {config.ALL_SEGIDS.get(t.ROI, '')}"
                         + ("" if geometric else " + first of " + "/".join(config.INTENSITY_VOLUME_CANDIDATES)),
                         config.FEATURE_DESCRIPTIONS.get(t.Feature, ""),
                         "Std ddof=0; Kurtosis = excess (Fisher); centroid in scanner RAS mm"])
        else:
            image_type, feature_class, _ = t.Feature.split("_", 2)
            if t.Feature not in rad_desc:
                rad_desc[t.Feature] = feature_description(t.Feature)
            rows.append([t.FeatureName, t.ROI, t.Feature, t.FeatureFamily, t.Provenance,
                         feature_class, image_type, "PyRadiomics RadiomicsFeatureExtractor",
                         f"mri/<intensity image> + binary mask from mri/{roi_vol} label {config.ALL_SEGIDS.get(t.ROI, '')}",
                         rad_desc[t.Feature], rad_config])
    df = pd.DataFrame(rows, columns=METADATA_COLUMNS_OUT)
    if df["FeatureName"].duplicated().any():
        raise DuplicateFeatureError("duplicate feature names in feature metadata")
    return df
