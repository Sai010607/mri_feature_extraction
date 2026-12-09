"""
radiomics_features.py
=====================
PyRadiomics feature family (first order, shape, GLCM, GLRLM, GLSZM, GLDM,
NGTDM) for the 23 FreeSurfer ROIs, computed from an MRI *intensity* image
(norm.mgz by default) inside binary masks built from aseg.mgz /
aparc+aseg.mgz.

Before any feature is computed, the intensity image and each segmentation
volume are checked to describe the same voxels in physical space (shape,
spacing, orientation and full vox->RAS affine -- equal array shapes alone are
not accepted). Every problem becomes a FailureRecord instead of a feature
value; nothing is ever filled with zero.

Volumes are converted from nibabel (RAS, i/j/k array order) to SimpleITK
(LPS, k/j/i array order) in memory by ``nib_to_sitk``, which preserves the
physical position of every voxel (see tests).
"""

from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config
from .models import FailureRecord, MissingRecord, Subject

try:
    import nibabel as nib
except ImportError:  # pragma: no cover
    nib = None

try:
    import SimpleITK as sitk
    import radiomics
    from radiomics import featureextractor
    RADIOMICS_AVAILABLE = True
    RADIOMICS_IMPORT_ERROR = ""
except Exception as _exc:  # pragma: no cover - exercised only when absent
    sitk = None
    radiomics = None
    featureextractor = None
    RADIOMICS_AVAILABLE = False
    RADIOMICS_IMPORT_ERROR = str(_exc)

import yaml

logger = logging.getLogger("fs_pipeline.radiomics")

RADIOMICS_MISSING_MESSAGE = (
    "--enable-pyradiomics requires pyradiomics and SimpleITK, which could not be imported ({}). "
    "See README section 'Installation' for the install command."
)

#: The seven feature classes the unified pipeline promises to support.
REQUIRED_FEATURE_CLASSES = ["firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]

#: Label volumes can never be used as the intensity image.
LABEL_VOLUME_NAMES = set(config.ROI_SOURCE_VOLUME.values()) | {"aseg.mgz", "aparc+aseg.mgz", "wmparc.mgz"}

#: Voxels of padding kept around each ROI when cropping before extraction.
#: PyRadiomics crops to the mask bounding box itself; pre-cropping only avoids
#: converting the whole 256^3 volume for every ROI. Physical space is preserved.
_CROP_PAD = 3

Geometry = Tuple[Tuple[int, ...], Tuple[float, float, float], np.ndarray]


# --------------------------------------------------------------------------- config
def load_radiomics_config(path: Path) -> dict:
    """
    Load and validate the radiomics YAML. Returns the dict with both
    'pipeline' and 'pyradiomics' sections. The pyradiomics section is checked
    by constructing a real RadiomicsFeatureExtractor, which validates it
    against PyRadiomics' own parameter schema.
    """
    path = Path(path)
    with path.open() as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict) or "pyradiomics" not in cfg:
        raise ValueError(f"{path}: expected a 'pyradiomics:' section")
    pipe = cfg.setdefault("pipeline", {}) or {}
    cfg["pipeline"] = pipe
    pipe.setdefault("image_candidates", ["norm.mgz", "nu.mgz", "T1.mgz", "orig.mgz"])
    geom = pipe.setdefault("geometry", {}) or {}
    pipe["geometry"] = geom
    geom.setdefault("spacing_tolerance_mm", 1e-4)
    geom.setdefault("affine_tolerance_mm", 1e-3)
    geom.setdefault("on_mismatch", "fail")
    pipe.setdefault("min_roi_voxels", 27)
    pipe.setdefault("reject_binary_image", True)

    if geom["on_mismatch"] not in ("fail", "resample_mask"):
        raise ValueError(f"{path}: pipeline.geometry.on_mismatch must be 'fail' or 'resample_mask'")
    bad = [c for c in pipe["image_candidates"] if c in LABEL_VOLUME_NAMES]
    if bad:
        raise ValueError(f"{path}: segmentation volumes cannot be used as the intensity image: {bad}")

    settings = (cfg["pyradiomics"].get("setting") or {})
    if settings.get("label", 1) != 1:
        raise ValueError(f"{path}: setting.label must be 1 (masks are written as binary 0/1)")
    if RADIOMICS_AVAILABLE:
        make_extractor(cfg)  # raises on any schema violation
    cfg["source_file"] = str(path.resolve())
    return cfg


def make_extractor(cfg: dict):
    """A RadiomicsFeatureExtractor configured exactly by cfg['pyradiomics']."""
    params = copy.deepcopy(cfg["pyradiomics"])
    params.setdefault("featureClass", {c: [] for c in REQUIRED_FEATURE_CLASSES})
    params["featureClass"] = {k: (v or []) for k, v in params["featureClass"].items()}
    params["imageType"] = {k: (v or {}) for k, v in (params.get("imageType") or {"Original": {}}).items()}
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    return featureextractor.RadiomicsFeatureExtractor(params)


def enabled_feature_classes(cfg: dict) -> List[str]:
    return list((cfg["pyradiomics"].get("featureClass") or {}).keys())


def bin_width(cfg: dict) -> float:
    return float((cfg["pyradiomics"].get("setting") or {}).get("binWidth", 25.0))


# --------------------------------------------------------------------------- geometry
def nib_to_sitk(data: np.ndarray, affine: np.ndarray):
    """
    Convert a 3D nibabel-ordered array + vox->RAS affine into a SimpleITK
    image with the same physical voxel positions (SimpleITK uses LPS and
    k/j/i array order). Spacing is taken from the affine column norms.
    """
    affine = np.asarray(affine, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    ras_to_lps = np.diag([-1.0, -1.0, 1.0])
    direction = ras_to_lps @ (affine[:3, :3] / spacing)
    origin = ras_to_lps @ affine[:3, 3]
    img = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(data, (2, 1, 0))))
    img.SetSpacing([float(s) for s in spacing])
    img.SetOrigin([float(o) for o in origin])
    img.SetDirection([float(d) for d in direction.flatten()])
    return img


def sitk_to_nib_array(img) -> np.ndarray:
    return np.transpose(sitk.GetArrayFromImage(img), (2, 1, 0))


def validate_geometry(geom: Geometry, tol_mm: float) -> List[str]:
    """Problems that make a single volume's geometry unusable."""
    shape, zooms, affine = geom
    problems = []
    if len(shape) != 3:
        problems.append(f"not a 3D volume (shape {shape})")
    if not np.all(np.isfinite(affine)):
        problems.append("affine contains non-finite values")
        return problems
    if abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        problems.append("affine is singular (no valid orientation)")
        return problems
    z = np.asarray(zooms, dtype=float)
    if not np.all(np.isfinite(z)) or np.any(z <= 0):
        problems.append(f"invalid voxel spacing {tuple(zooms)}")
    col_norms = np.linalg.norm(affine[:3, :3], axis=0)
    if np.all(np.isfinite(z)) and not np.allclose(col_norms, z, atol=max(tol_mm, 1e-6)):
        problems.append(f"header spacing {tuple(np.round(z, 6))} disagrees with affine {tuple(np.round(col_norms, 6))}")
    return problems


def compare_geometry(image: Geometry, mask: Geometry, spacing_tol: float, affine_tol: float) -> List[str]:
    """Every way in which the mask volume does not lie on the image's voxel grid."""
    ishape, izooms, iaff = image
    mshape, mzooms, maff = mask
    problems = []
    if tuple(ishape) != tuple(mshape):
        problems.append(f"dimensions differ: image {tuple(ishape)} vs mask {tuple(mshape)}")
    if not np.allclose(izooms, mzooms, atol=spacing_tol, rtol=0):
        problems.append(f"voxel spacing differs: image {tuple(izooms)} vs mask {tuple(mzooms)}")
    icodes, mcodes = nib.aff2axcodes(iaff), nib.aff2axcodes(maff)
    if icodes != mcodes:
        problems.append(f"orientation differs: image {''.join(icodes)} vs mask {''.join(mcodes)}")
    if not np.allclose(iaff, maff, atol=affine_tol, rtol=0):
        diff = float(np.max(np.abs(np.asarray(iaff) - np.asarray(maff))))
        problems.append(f"vox->RAS affines differ (max |diff| = {diff:.4g} mm): volumes are not in the same physical space")
    return problems


def _resample_labels_to(label: np.ndarray, label_aff: np.ndarray, ref_shape, ref_aff) -> np.ndarray:
    """Nearest-neighbour resampling of a label volume onto another grid (labels never interpolated)."""
    moving = nib_to_sitk(label.astype(np.int32), label_aff)
    reference = nib_to_sitk(np.zeros(ref_shape, dtype=np.uint8), ref_aff)
    out = sitk.Resample(moving, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkInt32)
    return sitk_to_nib_array(out)


# --------------------------------------------------------------------------- feature names
_EXPECTED_CACHE: Dict[str, List[str]] = {}


def expected_feature_keys(cfg: dict) -> List[str]:
    """
    PyRadiomics feature keys (e.g. 'original_glcm_Contrast') this config
    produces, obtained by running the extractor once on a small synthetic
    phantom. Gives every scan the same wide-table columns even when its
    extraction fails.
    """
    cache_key = yaml.safe_dump(cfg["pyradiomics"], sort_keys=True)
    if cache_key in _EXPECTED_CACHE:
        return list(_EXPECTED_CACHE[cache_key])
    rng = np.random.default_rng(0)
    img = rng.normal(100.0, 15.0, size=(40, 40, 40)).astype(np.float32)
    mask = np.zeros(img.shape, dtype=np.uint8)
    mask[12:28, 12:28, 12:28] = 1
    out = make_extractor(cfg).execute(nib_to_sitk(img, np.eye(4)), nib_to_sitk(mask, np.eye(4)), label=1)
    keys = [k for k in out if not k.startswith("diagnostics_")]
    _EXPECTED_CACHE[cache_key] = keys
    return list(keys)


def split_feature_key(key: str) -> Tuple[str, str, str]:
    """'original_glcm_Contrast' -> ('original', 'glcm', 'Contrast'); handles 'log-sigma-1-0-mm-3D_...'."""
    image_type, feature_class, name = key.split("_", 2)
    return image_type, feature_class, name


def feature_description(key: str) -> str:
    """First prose sentence of the PyRadiomics docstring for a feature (empty if unavailable)."""
    import re
    try:
        _, feature_class, name = split_feature_key(key)
        cls = radiomics.getFeatureClasses()[feature_class]
        doc = getattr(cls, f"get{name}FeatureValue").__doc__ or ""
    except Exception:  # noqa: BLE001
        return ""
    for para in re.split(r"\n\s*\n", doc):
        text = " ".join(line.strip() for line in para.strip().splitlines())
        if not text or text.startswith(("**", "..", ":math:", "Calculate and return")) or text.startswith("\\"):
            continue
        text = re.sub(r":math:`([^`]*)`", r"\1", text)
        sentence = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
        return sentence[:300]
    return ""


def _to_real(value) -> float:
    """
    PyRadiomics returns 0-d numpy values. Some shape features (e.g. Elongation,
    Flatness) are square roots of eigenvalue ratios and come back complex when
    an eigenvalue is a tiny negative rounding error. A negligible imaginary part
    is dropped; anything else is treated as non-finite (never silently truncated).
    """
    arr = np.asarray(value)
    if arr.size != 1:
        return float("nan")
    v = arr.reshape(()).item()
    if isinstance(v, complex):
        if abs(v.imag) <= 1e-9 * max(1.0, abs(v.real)):
            return float(v.real)
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------- extraction
def _find_image(subject: Subject, candidates: Sequence[str]) -> Optional[Path]:
    for name in candidates:
        p = subject.mri_dir / name
        if p.is_file():
            return p
    return None


def _load(path: Path):
    """(data, Geometry) for a 3D volume."""
    from .voxel_features import load_volume_3d
    data, zooms, affine = load_volume_3d(path)
    return data, (tuple(data.shape), tuple(zooms), np.asarray(affine, dtype=np.float64))


def extract_subject_radiomics(subject: Subject, cfg: dict):
    """
    Run PyRadiomics on every configured ROI of one scan.

    Returns
    -------
    features : {roi: {feature_key: value or None}} for ROIs that were extracted
    failures : FailureRecord list (ERROR = ROI not extracted, WARNING = noted)
    missing  : MissingRecord list for individual non-finite feature values
    info     : {'image': name, 'n_bins': {roi: estimated grey-level bins}}
    """
    pipe = cfg["pipeline"]
    geom_cfg = pipe["geometry"]
    fam = config.FAMILY_RADIOMICS
    features: Dict[str, Dict[str, Optional[float]]] = {}
    failures: List[FailureRecord] = []
    missing: List[MissingRecord] = []
    info: Dict[str, object] = {"image": "", "n_bins": {}}

    def fail(rois, ftype, reason, severity="ERROR"):
        for roi in rois:
            failures.append(FailureRecord(subject.subject_id, subject.group, roi, fam, ftype, reason, severity))

    all_rois = list(config.ALL_ROI_NAMES)

    # ---- intensity image ----
    image_path = _find_image(subject, pipe["image_candidates"])
    if image_path is None:
        fail(all_rois, "MISSING_IMAGE", "no intensity image (%s) in mri/" % "/".join(pipe["image_candidates"]))
        return features, failures, missing, info
    info["image"] = image_path.name
    try:
        image, image_geom = _load(image_path)
    except Exception as exc:  # noqa: BLE001
        fail(all_rois, "UNREADABLE_IMAGE", f"cannot read {image_path.name}: {exc}")
        return features, failures, missing, info

    problems = validate_geometry(image_geom, geom_cfg["spacing_tolerance_mm"])
    if problems:
        fail(all_rois, "INVALID_GEOMETRY", f"{image_path.name}: " + "; ".join(problems))
        return features, failures, missing, info
    if not np.all(np.isfinite(image)):
        fail(all_rois, "NONFINITE_IMAGE", f"{image_path.name} contains NaN/Inf voxels")
        return features, failures, missing, info
    if pipe["reject_binary_image"] and np.all((image == 0) | (image == 1)):
        fail(all_rois, "IMAGE_APPEARS_BINARY",
             f"{image_path.name} only contains 0/1 values: it is a mask, not an MRI intensity image")
        return features, failures, missing, info
    image = image.astype(np.float32, copy=False)

    extractor = make_extractor(cfg)
    bw = bin_width(cfg)

    # ---- one label volume at a time ----
    by_volume: Dict[str, List[str]] = {}
    for roi in all_rois:
        by_volume.setdefault(config.ROI_SOURCE_VOLUME[roi], []).append(roi)

    for seg_name, rois in by_volume.items():
        seg_path = subject.mri_dir / seg_name
        if not seg_path.is_file():
            fail(rois, "MISSING_MASK", f"missing mri/{seg_name}")
            continue
        try:
            labels, seg_geom = _load(seg_path)
        except Exception as exc:  # noqa: BLE001
            fail(rois, "UNREADABLE_MASK", f"cannot read mri/{seg_name}: {exc}")
            continue
        if not np.issubdtype(labels.dtype, np.integer):
            labels = np.rint(labels).astype(np.int32)

        problems = validate_geometry(seg_geom, geom_cfg["spacing_tolerance_mm"])
        if problems:
            fail(rois, "INVALID_GEOMETRY", f"{seg_name}: " + "; ".join(problems))
            continue
        problems = compare_geometry(image_geom, seg_geom,
                                    geom_cfg["spacing_tolerance_mm"], geom_cfg["affine_tolerance_mm"])
        if problems:
            reason = f"{image_path.name} vs {seg_name}: " + "; ".join(problems)
            if geom_cfg["on_mismatch"] != "resample_mask":
                fail(rois, "GEOMETRY_MISMATCH", reason)
                continue
            labels = _resample_labels_to(labels, seg_geom[2], image_geom[0], image_geom[2])
            fail(rois, "MASK_RESAMPLED", reason + " -> mask resampled (nearest neighbour) onto image grid",
                 severity="WARNING")

        affine = image_geom[2]
        for roi in rois:
            seg_id = config.ALL_SEGIDS[roi]
            mask = labels == seg_id
            n = int(mask.sum())
            if n == 0:
                fail([roi], "EMPTY_MASK", f"label {seg_id} not present in {seg_name}")
                continue
            if n < pipe["min_roi_voxels"]:
                fail([roi], "ROI_TOO_SMALL", f"{n} voxels < min_roi_voxels={pipe['min_roi_voxels']}")
                continue

            idx = np.nonzero(mask)
            lo = [max(int(a.min()) - _CROP_PAD, 0) for a in idx]
            hi = [min(int(a.max()) + _CROP_PAD + 1, s) for a, s in zip(idx, mask.shape)]
            crop = tuple(slice(a, b) for a, b in zip(lo, hi))
            shift = np.eye(4)
            shift[:3, 3] = lo
            sub_affine = affine @ shift  # crop keeps every voxel at the same physical position
            try:
                out = extractor.execute(
                    nib_to_sitk(image[crop], sub_affine),
                    nib_to_sitk(mask[crop].astype(np.uint8), sub_affine),
                    label=1,
                )
            except Exception as exc:  # noqa: BLE001
                fail([roi], "PYRADIOMICS_ERROR", f"{type(exc).__name__}: {exc}")
                continue

            roi_feats: Dict[str, Optional[float]] = {}
            for key, value in out.items():
                if key.startswith("diagnostics_"):
                    continue
                v = _to_real(value)
                if math.isfinite(v):
                    roi_feats[key] = v
                else:
                    roi_feats[key] = None
                    missing.append(MissingRecord(subject.subject_id, subject.group, roi, key,
                                                 f"non-finite PyRadiomics value ({v})"))
            features[roi] = roi_feats

            rng = roi_feats.get("original_firstorder_Range")
            if rng is not None and bw > 0:
                info["n_bins"][roi] = int(math.floor(rng / bw)) + 1

    return features, failures, missing, info


def library_versions() -> Dict[str, str]:
    out = {}
    if RADIOMICS_AVAILABLE:
        out["pyradiomics"] = radiomics.__version__
        out["SimpleITK"] = sitk.Version().VersionString()
    return out
