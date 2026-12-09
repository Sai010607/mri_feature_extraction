"""
models.py
=========
Lightweight dataclasses shared across the pipeline modules. Keeping these
separate from config.py (pure constants) and the processing modules avoids
circular imports and gives every module a single, typed vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Subject:
    """One FreeSurfer subject directory discovered under a diagnostic group."""

    subject_id: str
    group: str
    path: Path

    @property
    def mri_dir(self) -> Path:
        return self.path / "mri"

    @property
    def stats_dir(self) -> Path:
        return self.path / "stats"

    @property
    def label_dir(self) -> Path:
        return self.path / "label"


@dataclass
class MissingRecord:
    """One missing ROI or feature value, for missing_values.csv."""

    subject_id: str
    group: str
    roi: str
    feature: str
    reason: str


@dataclass
class SegmentationRecord:
    """One exported ROI mask, for segmentation_summary.csv."""

    subject_id: str
    group: str
    region: str
    roi_label: int
    voxel_count: int
    volume_mm3: float
    mask_file: str
    status: str


@dataclass(frozen=True)
class ScanIdentity:
    """Longitudinal identifiers for one scan (one FreeSurfer subject directory)."""

    participant_id: str
    scan_id: str
    visit: str = ""
    acquisition_date: str = ""
    #: How participant_id was obtained: manifest | regex | folder_name_fallback.
    source: str = "folder_name_fallback"


@dataclass
class FailureRecord:
    """One failed (or flagged) extraction, for extraction_failures.csv."""

    subject_id: str
    group: str
    roi: str
    family: str
    failure_type: str
    reason: str
    severity: str = "ERROR"  # ERROR (no features) | WARNING (features kept, but note it)


@dataclass
class SubjectResult:
    """Everything produced by processing one subject."""

    subject: Subject
    features: Dict[str, Optional[float]]
    missing: List[MissingRecord] = field(default_factory=list)
    segmentation: List[SegmentationRecord] = field(default_factory=list)
    n_rois_expected: int = 0
    n_rois_found: int = 0
    error: Optional[str] = None
    elapsed_seconds: float = 0.0
    identity: Optional[ScanIdentity] = None
    #: PyRadiomics family: {roi: {pyradiomics_feature_key: value}} (only when enabled).
    radiomics: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    radiomics_enabled: bool = False
    #: {'image': intensity volume used, 'n_bins': {roi: estimated grey-level bins}}
    radiomics_info: Dict[str, object] = field(default_factory=dict)
    failures: List[FailureRecord] = field(default_factory=list)
