"""
pipeline.py
===========
CLI entry point and orchestration for the FreeSurfer AD morphometric
extraction pipeline. Wires together: subject discovery -> per-subject
extraction (stats-table + voxel-level) -> ROI validation -> segmentation
mask export -> [optional, --enable-pyradiomics: PyRadiomics extraction with
image/mask alignment checks] -> feature harmonisation and key-based merge
(unified.py) -> wide/long dataset assembly -> QC / missing-value /
failure / metadata reporting.

Default behaviour (no --enable-pyradiomics) writes the same
master_features_wide.csv / master_features_long.csv as before.
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import yaml

from . import __version__, config, qc, unified
from .dataset import build_long_dataframe, build_wide_dataframe, discover_subjects, merge_metadata
from .extraction import extract_subject
from .identity import load_scan_manifest, resolve_identity
from .models import FailureRecord, MissingRecord, Subject, SubjectResult
from . import radiomics_features as rf
from .segmentation import NIBABEL_AVAILABLE, export_subject_segmentations
from .voxel_features import NIBABEL_MISSING_MESSAGE

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when tqdm is absent
    TQDM_AVAILABLE = False

logger = logging.getLogger("fs_pipeline")


def _process_subject(subject: Subject, cfg: config.PipelineConfig) -> SubjectResult:
    """
    Extract features (and optionally export segmentations and PyRadiomics
    features) for one subject. The families are independent: a FreeSurfer
    failure does not stop PyRadiomics and vice versa.
    """
    identity = resolve_identity(subject.subject_id, cfg.scan_manifest_data)
    try:
        result = extract_subject(subject, compute_voxel_features=cfg.compute_voxel_features)
    except Exception as exc:  # noqa: BLE001 - one bad subject must not kill the run
        logger.error("[%s] Unhandled extraction failure: %s", subject.subject_id, exc)
        result = SubjectResult(
            subject=subject, features={}, error=str(exc), n_rois_expected=len(config.ALL_ROI_NAMES),
        )
    result.identity = identity

    if cfg.export_segmentations and result.error is None:
        try:
            result.segmentation = export_subject_segmentations(subject, cfg.output_dir)
        except Exception as exc:  # noqa: BLE001
            logger.error("[%s] Segmentation export failed: %s", subject.subject_id, exc)

    result.failures.extend(unified.freesurfer_failures(result))

    if cfg.enable_pyradiomics:
        result.radiomics_enabled = True
        t0 = time.time()
        try:
            feats, fails, miss, info = rf.extract_subject_radiomics(subject, cfg.radiomics_settings)
        except Exception as exc:  # noqa: BLE001
            logger.error("[%s] PyRadiomics extraction failed: %s", subject.subject_id, exc)
            feats, miss, info = {}, [], {}
            fails = [FailureRecord(subject.subject_id, subject.group, roi, config.FAMILY_RADIOMICS,
                                   "PYRADIOMICS_ERROR", str(exc)) for roi in config.ALL_ROI_NAMES]
        result.radiomics, result.radiomics_info = feats, info
        result.failures.extend(fails)
        result.missing.extend(miss)
        result.missing.extend(
            MissingRecord(f.subject_id, f.group, f.roi, "radiomics_ALL", f"{f.failure_type}: {f.reason}")
            for f in fails if f.severity == "ERROR"
        )
        result.elapsed_seconds += time.time() - t0

    return result


def _collect(future, subject: Subject) -> SubjectResult:
    """Get a worker's result; a crashed worker becomes a failed subject, not a dead run."""
    try:
        return future.result()
    except Exception as exc:  # noqa: BLE001 - e.g. BrokenProcessPool, unpicklable result
        logger.error("[%s] Worker crashed: %s", subject.subject_id, exc)
        return SubjectResult(
            subject=subject, features={}, error=f"worker crashed: {exc}",
            n_rois_expected=len(config.ALL_ROI_NAMES),
        )


def run_pipeline(cfg: config.PipelineConfig) -> None:
    """Run the full pipeline end-to-end and write every output file."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.enable_pyradiomics and cfg.radiomics_settings is None:
        cfg.radiomics_settings = rf.load_radiomics_config(cfg.radiomics_config)

    file_handler = logging.FileHandler(cfg.log_file)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)
    try:
        _run(cfg)
    finally:
        # Without this, calling run_pipeline twice in one process logs every line twice.
        root_logger.removeHandler(file_handler)
        file_handler.close()


def _run(cfg: config.PipelineConfig) -> None:
    subjects = discover_subjects(cfg.data_root, cfg.groups)
    groups_present = sorted({s.group for s in subjects})
    logger.info(
        "Discovered %d subject(s) across %d group(s): %s",
        len(subjects), len(groups_present), ", ".join(groups_present),
    )

    if not subjects:
        logger.error("No subjects found under %s -- nothing to do.", cfg.data_root)
        sys.exit(1)

    group_totals = {g: sum(1 for s in subjects if s.group == g) for g in groups_present}
    group_counters = {g: 0 for g in groups_present}
    results: List[SubjectResult] = []
    start = time.time()

    progress = tqdm(total=len(subjects), desc="Extracting subjects") if TQDM_AVAILABLE else None

    def record(result: SubjectResult) -> None:
        group = result.subject.group
        group_counters[group] += 1
        qc.log_subject_progress(result, group_counters[group], group_totals[group])
        results.append(result)
        if progress is not None:
            progress.update(1)

    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as executor:
            futures = {executor.submit(_process_subject, s, cfg): s for s in subjects}
            for future in as_completed(futures):
                record(_collect(future, futures[future]))
    else:
        for subject in subjects:
            record(_process_subject(subject, cfg))

    if progress is not None:
        progress.close()

    total_elapsed = time.time() - start

    # Parallel runs finish in arbitrary order; sort so every output file is
    # identical between runs (reproducibility) regardless of --workers.
    results.sort(key=lambda r: (r.subject.group, r.subject.subject_id))

    # --- Harmonisation (both modes: feeds metadata / failures / QC) ---
    kept, scan_flags = unified.find_duplicate_scans(results)
    radiomics_keys = None
    if cfg.enable_pyradiomics:
        observed = [k for r in kept for feats in r.radiomics.values() for k in feats]
        radiomics_keys = list(dict.fromkeys(rf.expected_feature_keys(cfg.radiomics_settings) + observed))
    unified_long = unified.build_long(kept, cfg.compute_voxel_features, radiomics_keys)
    scan_flags += unified.incomplete_record_flags(kept, cfg.compute_voxel_features)

    # --- Tabular outputs ---
    if cfg.enable_pyradiomics:
        # Unified master tables: FreeSurfer + voxel + PyRadiomics, merged on scan keys.
        wide_df = unified.build_wide(unified_long, kept, cfg.compute_voxel_features)
        wide_df = unified.order_wide_columns(merge_metadata(wide_df, cfg.metadata_csv))
        long_df = unified_long
    else:
        # Legacy FreeSurfer-only tables, unchanged.
        wide_df = merge_metadata(build_wide_dataframe(results), cfg.metadata_csv)
        long_df = build_long_dataframe(results)

    wide_df.to_csv(cfg.wide_csv, index=False)
    if wide_df.empty:
        logger.warning("Wide feature table is empty; nothing usable written to %s", cfg.wide_csv)
    else:
        logger.info("Wrote %s (%d scans x %d columns)", cfg.wide_csv, wide_df.shape[0], wide_df.shape[1])
    long_df.to_csv(cfg.long_csv, index=False)
    logger.info("Wrote %s (%d rows)", cfg.long_csv, len(long_df))

    meta_df = unified.feature_metadata(unified_long, cfg.compute_voxel_features, cfg.radiomics_settings
                                       if cfg.enable_pyradiomics else None)
    meta_df.to_csv(cfg.feature_metadata_csv, index=False)
    failures_df = unified.failures_dataframe(results, scan_flags)
    failures_df.to_csv(cfg.extraction_failures_csv, index=False)
    logger.info("Wrote %s (%d features) and %s (%d rows)", cfg.feature_metadata_csv, len(meta_df),
                cfg.extraction_failures_csv, len(failures_df))
    write_extraction_config(cfg, len(results), radiomics_keys)

    # --- QC / missing values ---
    missing_df = qc.write_missing_values(results, cfg.missing_values_csv)
    logger.info("Wrote %s (%d rows)", cfg.missing_values_csv, len(missing_df))

    # --- Segmentation summary ---
    if cfg.export_segmentations:
        all_seg_records = [rec for res in results for rec in res.segmentation]
        seg_df = qc.write_segmentation_summary(all_seg_records, cfg.segmentation_summary_csv)
        logger.info("Wrote %s (%d rows)", cfg.segmentation_summary_csv, len(seg_df))

    qc.generate_qc_report(results, missing_df, total_elapsed, cfg.qc_report)
    qc.append_unified_report(cfg.qc_report, results, kept, failures_df, unified_long, cfg)
    logger.info(
        "Pipeline complete in %.2f s (%.2f s/subject average).",
        total_elapsed, total_elapsed / len(subjects),
    )


def write_extraction_config(cfg: config.PipelineConfig, n_scans: int, radiomics_keys) -> None:
    """Record everything needed to reproduce this run in extraction_config.yaml."""
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import nibabel
        versions["nibabel"] = nibabel.__version__
    except ImportError:  # pragma: no cover
        pass
    versions.update(rf.library_versions())
    doc = {
        "pipeline_version": __version__,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "library_versions": versions,
        "run": {
            "data_root": str(cfg.data_root), "groups": cfg.groups, "output_dir": str(cfg.output_dir),
            "workers": cfg.workers, "n_scans": n_scans,
            "compute_voxel_features": cfg.compute_voxel_features,
            "export_segmentations": cfg.export_segmentations,
            "enable_pyradiomics": cfg.enable_pyradiomics,
            "metadata_csv": str(cfg.metadata_csv) if cfg.metadata_csv else None,
            "scan_manifest": str(cfg.scan_manifest) if cfg.scan_manifest else None,
        },
        "identity": {"participant_id_regex": config.PARTICIPANT_ID_REGEX, "visit_regex": config.VISIT_REGEX,
                     "date_regex": config.DATE_REGEX, "merge_keys": config.SCAN_KEY_COLUMNS + ["ROI"]},
        "rois": {roi: {"label": config.ALL_SEGIDS[roi], "volume": config.ROI_SOURCE_VOLUME[roi]}
                 for roi in config.ALL_ROI_NAMES},
        "freesurfer": {"aseg_features": config.ASEG_FEATURES, "aparc_features": config.APARC_FEATURES,
                       "voxel_features": config.VOX_FEATURES if cfg.compute_voxel_features else [],
                       "voxel_intensity_candidates": config.INTENSITY_VOLUME_CANDIDATES},
        "pyradiomics": None,
    }
    if cfg.enable_pyradiomics:
        rs = {k: v for k, v in cfg.radiomics_settings.items() if k != "source_file"}
        doc["pyradiomics"] = {"config_file": cfg.radiomics_settings.get("source_file"), **rs,
                              "n_features_per_roi": len(radiomics_keys or [])}
    cfg.extraction_config_yaml.write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publication-quality FreeSurfer ROI feature + segmentation extraction for AD classification.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-root", type=Path, required=True,
        help="Root directory containing one subfolder per diagnostic group.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("fs_pipeline_output"),
        help="Directory for all pipeline outputs (CSV/txt reports + segmented_regions/).",
    )
    parser.add_argument(
        "--groups", nargs="+", default=None,
        help="Specific group subfolder names to process (default: auto-discover all).",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument(
        "--no-voxel-features", action="store_true",
        help="Skip raw voxel-level features from mri/*.mgz (requires nibabel); use stats-table features only.",
    )
    parser.add_argument(
        "--no-segmentations", action="store_true",
        help="Skip exporting individual ROI NIfTI masks.",
    )
    parser.add_argument(
        "--metadata-csv", type=Path, default=None,
        help="Optional CSV with a SubjectID column plus any of: " + ", ".join(config.METADATA_COLUMNS),
    )
    parser.add_argument(
        "--enable-pyradiomics", action="store_true",
        help="Also extract PyRadiomics features (first order, shape, GLCM, GLRLM, GLSZM, GLDM, NGTDM) for every ROI "
             "and write ONE unified master table combining FreeSurfer, voxel and radiomics features.",
    )
    parser.add_argument(
        "--radiomics-config", type=Path, default=config.DEFAULT_RADIOMICS_CONFIG,
        help="YAML with the PyRadiomics parameters and image/mask alignment rules.",
    )
    parser.add_argument(
        "--scan-manifest", type=Path, default=None,
        help="Optional CSV: ScanID (= subject folder name) plus any of ParticipantID, Visit, AcquisitionDate. "
             "Overrides identifiers parsed from folder names.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s [%(levelname)s] %(message)s")

    if not args.data_root.is_dir():
        logger.error("Data root does not exist or is not a directory: %s", args.data_root)
        sys.exit(1)
    if args.workers < 1:
        logger.error("--workers must be >= 1 (got %d)", args.workers)
        sys.exit(1)
    if not NIBABEL_AVAILABLE and not (args.no_voxel_features and args.no_segmentations):
        # Fail now instead of silently producing a run full of ERROR rows.
        if not args.no_voxel_features:
            logger.error(NIBABEL_MISSING_MESSAGE)
            sys.exit(1)
        logger.error(
            "Segmentation export requires nibabel, which is not installed. "
            "Run `pip install nibabel`, or pass --no-segmentations."
        )
        sys.exit(1)

    radiomics_settings = None
    if args.enable_pyradiomics:
        if not rf.RADIOMICS_AVAILABLE:
            logger.error(rf.RADIOMICS_MISSING_MESSAGE.format(rf.RADIOMICS_IMPORT_ERROR))
            sys.exit(1)
        if not NIBABEL_AVAILABLE:
            logger.error("--enable-pyradiomics requires nibabel. Run `pip install nibabel`.")
            sys.exit(1)
        try:
            radiomics_settings = rf.load_radiomics_config(args.radiomics_config)
            keys = rf.expected_feature_keys(radiomics_settings)
            unified.validate_unique_feature_names(
                unified.expected_fs_columns(not args.no_voxel_features), keys)
        except Exception as exc:  # noqa: BLE001 - bad config: stop before hours of extraction
            logger.error("Invalid radiomics configuration %s: %s", args.radiomics_config, exc)
            sys.exit(1)
        logger.info("PyRadiomics enabled: %d features per ROI x %d ROIs (config %s)",
                    len(keys), len(config.ALL_ROI_NAMES), args.radiomics_config)
    try:
        manifest = load_scan_manifest(args.scan_manifest)
    except Exception as exc:  # noqa: BLE001
        logger.error("Invalid scan manifest: %s", exc)
        sys.exit(1)

    cfg = config.PipelineConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        groups=args.groups,
        workers=args.workers,
        export_segmentations=not args.no_segmentations,
        compute_voxel_features=not args.no_voxel_features,
        metadata_csv=args.metadata_csv,
        log_level=args.log_level,
        enable_pyradiomics=args.enable_pyradiomics,
        radiomics_config=args.radiomics_config,
        scan_manifest=args.scan_manifest,
        radiomics_settings=radiomics_settings,
        scan_manifest_data=manifest,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
