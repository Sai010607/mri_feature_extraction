"""
Tests for the PyRadiomics family and the unified (FreeSurfer + voxel +
PyRadiomics) dataset. Everything runs on synthetic volumes; no ADNI data.
"""

import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("radiomics")
import SimpleITK as sitk  # noqa: E402

from fs_pipeline import config, unified  # noqa: E402
from fs_pipeline import radiomics_features as rf  # noqa: E402
from fs_pipeline.extraction import extract_subject  # noqa: E402
from fs_pipeline.identity import load_scan_manifest, resolve_identity  # noqa: E402
from fs_pipeline.models import Subject  # noqa: E402
from fs_pipeline.pipeline import _process_subject, main  # noqa: E402

from .synthetic import AFFINE, ZOOMS, make_subject  # noqa: E402

N_ROI = len(config.ALL_ROI_NAMES)


@pytest.fixture(scope="module")
def rcfg():
    return rf.load_radiomics_config(config.DEFAULT_RADIOMICS_CONFIG)


def _subject(root: Path, group="AD", sid="002_S_0295_bl", seed=0, **kw) -> Subject:
    path = make_subject(root, group, sid, seed=seed, scale=2, **kw)
    return Subject(sid, group, path)


def _cfg(tmp_path, rcfg, **kw):
    return config.PipelineConfig(data_root=tmp_path, output_dir=tmp_path / "out", enable_pyradiomics=True,
                                 radiomics_settings=rcfg, export_segmentations=False, **kw)


def _types(failures):
    return {(f.roi, f.failure_type) for f in failures}


def _save(path, arr, affine=AFFINE, zooms=ZOOMS):
    img = nib.MGHImage(arr, affine)
    img.header.set_zooms(zooms)
    nib.save(img, str(path))


# ----------------------------------------------------------------- config
def test_default_config_is_valid_and_enables_seven_classes(rcfg):
    assert rf.enabled_feature_classes(rcfg) == rf.REQUIRED_FEATURE_CLASSES
    assert list(rcfg["pyradiomics"]["imageType"]) == ["Original"]
    s = rcfg["pyradiomics"]["setting"]
    assert s["label"] == 1 and s["normalize"] is False and s["correctMask"] is False


def test_config_rejects_label_volume_as_image_and_bad_policy(tmp_path):
    base = yaml.safe_load(config.DEFAULT_RADIOMICS_CONFIG.read_text())
    bad = dict(base, pipeline=dict(base["pipeline"], image_candidates=["aseg.mgz"]))
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="segmentation volumes"):
        rf.load_radiomics_config(p)
    bad = dict(base, pipeline=dict(base["pipeline"], geometry={"on_mismatch": "guess"}))
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="on_mismatch"):
        rf.load_radiomics_config(p)
    bad = dict(base, pyradiomics=dict(base["pyradiomics"], setting={"binWidth": -1}))
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(Exception):  # PyRadiomics' own schema validation
        rf.load_radiomics_config(p)


# ----------------------------------------------------------------- 2/3/4: extraction
def test_all_seven_feature_families_are_extracted(rcfg):
    keys = rf.expected_feature_keys(rcfg)
    classes = {rf.split_feature_key(k)[1] for k in keys}
    assert classes == set(rf.REQUIRED_FEATURE_CLASSES)
    assert {rf.split_feature_key(k)[0] for k in keys} == {"original"}
    assert len(keys) == len(set(keys)) > 100


def test_radiomics_on_valid_image_matches_numpy_for_every_roi(tmp_path, rcfg):
    sub = _subject(tmp_path)
    feats, failures, missing, info = rf.extract_subject_radiomics(sub, rcfg)
    assert failures == [] and missing == [] and info["image"] == "norm.mgz"
    assert set(feats) == set(config.ALL_ROI_NAMES)  # multiple ROIs, all 23

    norm = np.asanyarray(nib.load(str(sub.mri_dir / "norm.mgz")).dataobj).astype(np.float64)
    aseg = np.asanyarray(nib.load(str(sub.mri_dir / "aseg.mgz")).dataobj)
    aparc = np.asanyarray(nib.load(str(sub.mri_dir / "aparc+aseg.mgz")).dataobj)
    voxel_volume = float(np.prod(ZOOMS))
    for roi in config.ALL_ROI_NAMES:
        labels = aseg if config.ROI_SOURCE_VOLUME[roi] == "aseg.mgz" else aparc
        m = labels == config.ALL_SEGIDS[roi]
        f = feats[roi]
        # intensities come from the MRI image inside the ROI, not from the mask
        assert f["original_firstorder_Mean"] == pytest.approx(norm[m].mean(), rel=1e-5)
        assert f["original_firstorder_Maximum"] == pytest.approx(norm[m].max(), rel=1e-5)
        # anisotropic 1x1x2 mm voxels must be honoured
        assert f["original_shape_VoxelVolume"] == pytest.approx(m.sum() * voxel_volume)
        assert len(f) == len(rf.expected_feature_keys(rcfg))
    means = {feats[r]["original_firstorder_Mean"] for r in config.ALL_ROI_NAMES}
    assert len(means) == N_ROI  # distinct ROIs give distinct values


def test_nib_to_sitk_preserves_physical_position_of_every_voxel():
    data = np.zeros((5, 6, 7), dtype=np.uint8)
    img = rf.nib_to_sitk(data, AFFINE)
    for ijk in [(0, 0, 0), (4, 5, 6), (2, 3, 1)]:
        ras = AFFINE @ np.array([*ijk, 1.0])
        lps = img.TransformIndexToPhysicalPoint([int(v) for v in ijk])
        assert np.allclose(lps, [-ras[0], -ras[1], ras[2]])
    assert img.GetSize() == (5, 6, 7) and np.allclose(img.GetSpacing(), ZOOMS)


def test_complex_and_nonfinite_values_are_never_silently_kept():
    assert rf._to_real(np.array(2.0 + 0j)) == 2.0
    assert np.isnan(rf._to_real(np.array(2.0 + 1j)))
    assert not np.isfinite(rf._to_real(np.array(np.inf)))  # caller records it as NONFINITE


# ----------------------------------------------------------------- 5/6: empty / missing
def test_empty_and_too_small_masks_are_reported(tmp_path, rcfg):
    sub = _subject(tmp_path)
    aseg = np.asanyarray(nib.load(str(sub.mri_dir / "aseg.mgz")).dataobj).copy()
    aseg[aseg == config.ASEG_SEGIDS["Left_Amygdala"]] = 0
    hippo = np.argwhere(aseg == config.ASEG_SEGIDS["Left_Hippocampus"])
    aseg[aseg == config.ASEG_SEGIDS["Left_Hippocampus"]] = 0
    for ijk in hippo[:5]:
        aseg[tuple(ijk)] = config.ASEG_SEGIDS["Left_Hippocampus"]
    _save(sub.mri_dir / "aseg.mgz", aseg)

    feats, failures, _, _ = rf.extract_subject_radiomics(sub, rcfg)
    assert _types(failures) == {("Left_Amygdala", "EMPTY_MASK"), ("Left_Hippocampus", "ROI_TOO_SMALL")}
    assert "Left_Amygdala" not in feats and "Left_Hippocampus" not in feats
    assert len(feats) == N_ROI - 2


def test_missing_image_and_missing_mask(tmp_path, rcfg):
    sub = _subject(tmp_path)
    (sub.mri_dir / "aparc+aseg.mgz").unlink()
    feats, failures, _, _ = rf.extract_subject_radiomics(sub, rcfg)
    assert _types(failures) == {(r, "MISSING_MASK") for r in config.APARC_SEGIDS}
    assert len(feats) == 19

    (sub.mri_dir / "norm.mgz").unlink()
    feats, failures, _, _ = rf.extract_subject_radiomics(sub, rcfg)
    assert feats == {} and _types(failures) == {(r, "MISSING_IMAGE") for r in config.ALL_ROI_NAMES}


def test_binary_mask_is_rejected_as_intensity_image(tmp_path, rcfg):
    sub = _subject(tmp_path)
    aseg = np.asanyarray(nib.load(str(sub.mri_dir / "aseg.mgz")).dataobj)
    _save(sub.mri_dir / "norm.mgz", (aseg > 0).astype(np.float32))
    feats, failures, _, _ = rf.extract_subject_radiomics(sub, rcfg)
    assert feats == {} and {f.failure_type for f in failures} == {"IMAGE_APPEARS_BINARY"}


# ----------------------------------------------------------------- 7: geometry
@pytest.mark.parametrize("change, expect", [
    ("shift", "affines differ"),
    ("spacing", "voxel spacing differs"),
    ("flip", "orientation differs"),
    ("shape", "dimensions differ"),
])
def test_geometry_mismatch_is_detected_even_with_equal_shapes(tmp_path, rcfg, change, expect):
    sub = _subject(tmp_path)
    norm = np.asanyarray(nib.load(str(sub.mri_dir / "norm.mgz")).dataobj)
    affine, zooms = AFFINE.copy(), ZOOMS
    if change == "shift":
        affine[:3, 3] += [3.0, 0.0, 0.0]          # same array shape, different place in space
    elif change == "spacing":
        affine[:3, 0] *= 1.5
        zooms = (1.5, ZOOMS[1], ZOOMS[2])
    elif change == "flip":
        affine[:3, 0] *= -1.0
    elif change == "shape":
        norm = norm[:-4]
    _save(sub.mri_dir / "norm.mgz", norm, affine, zooms)

    feats, failures, _, _ = rf.extract_subject_radiomics(sub, rcfg)
    assert feats == {}
    assert {f.failure_type for f in failures} == {"GEOMETRY_MISMATCH"}
    assert all(expect in f.reason for f in failures)


def test_resample_mask_policy_is_explicit_and_flagged(tmp_path, rcfg):
    sub = _subject(tmp_path)
    labels = np.asanyarray(nib.load(str(sub.mri_dir / "aseg.mgz")).dataobj)
    # same anatomy on a grid shifted by exactly one voxel: nearest-neighbour is exact
    affine = AFFINE.copy()
    affine[:3, 3] = AFFINE[:3, :3] @ np.array([-1.0, 0.0, 0.0]) + AFFINE[:3, 3]
    shifted = np.zeros_like(labels)
    shifted[1:] = labels[:-1]
    _save(sub.mri_dir / "aseg.mgz", shifted, affine)

    cfg = yaml.safe_load(yaml.safe_dump(rcfg))
    cfg["pipeline"]["geometry"]["on_mismatch"] = "resample_mask"
    feats, failures, _, _ = rf.extract_subject_radiomics(sub, cfg)
    assert {(f.failure_type, f.severity) for f in failures} == {("MASK_RESAMPLED", "WARNING")}
    assert len(feats) == N_ROI
    ref, _, _, _ = rf.extract_subject_radiomics(_subject(tmp_path / "ref"), rcfg)
    assert feats["Left_Hippocampus"]["original_firstorder_Mean"] == pytest.approx(
        ref["Left_Hippocampus"]["original_firstorder_Mean"])


# ----------------------------------------------------------------- identity / 12: repeated scans
def test_identity_parsing_and_manifest(tmp_path):
    i = resolve_identity("ADNI_002_S_0295_m12_2007-05-25")
    assert (i.participant_id, i.visit, i.acquisition_date, i.source) == ("002_S_0295", "m12", "2007-05-25", "regex")
    i = resolve_identity("sub-07")
    assert (i.participant_id, i.visit, i.source) == ("sub-07", "", "folder_name_fallback")
    man = tmp_path / "m.csv"
    man.write_text("ScanID,ParticipantID,Visit,AcquisitionDate\nsub-07,P7,v02,2010-01-02\n")
    i = resolve_identity("sub-07", load_scan_manifest(man))
    assert (i.participant_id, i.visit, i.acquisition_date, i.source) == ("P7", "v02", "2010-01-02", "manifest")
    man.write_text("ScanID,ParticipantID\nsub-07,P7\nsub-07,P8\n")
    with pytest.raises(ValueError, match="more than once"):
        load_scan_manifest(man)


def _results(tmp_path, rcfg, specs):
    cfg = _cfg(tmp_path, rcfg)
    out = []
    for i, (group, sid) in enumerate(specs):
        out.append(_process_subject(_subject(tmp_path / "data", group, sid, seed=i), cfg))
    return out


def test_repeated_scans_keep_distinct_scan_ids(tmp_path, rcfg):
    res = _results(tmp_path, rcfg, [("MCI", "002_S_0295_bl"), ("MCI", "002_S_0295_m12"), ("CN", "003_S_1000_bl")])
    kept, flags = unified.find_duplicate_scans(res)
    assert flags == [] and len(kept) == 3
    long = unified.build_long(kept, True, rf.expected_feature_keys(rcfg))
    wide = unified.build_wide(long, kept, True)
    rows = wide[wide.ParticipantID == "002_S_0295"]
    assert sorted(rows.ScanID) == ["002_S_0295_bl", "002_S_0295_m12"] and sorted(rows.Visit) == ["bl", "m12"]
    col = "Left_Hippocampus_original_firstorder_Mean"
    assert rows[col].nunique() == 2  # two scans are not collapsed


def test_duplicate_scan_records_are_excluded_and_reported(tmp_path, rcfg):
    res = _results(tmp_path, rcfg, [("MCI", "002_S_0295_bl"), ("AD", "002_S_0295_bl"), ("CN", "003_S_1000_bl")])
    kept, flags = unified.find_duplicate_scans(res)
    assert [r.subject.subject_id for r in kept] == ["003_S_1000_bl"]
    assert {(f.group, f.failure_type) for f in flags} == {("MCI", "DUPLICATE_SCAN_RECORD"), ("AD", "DUPLICATE_SCAN_RECORD")}


# ----------------------------------------------------------------- 8/9/10: merge
def test_merge_uses_keys_not_row_order_and_wide_long_agree(tmp_path, rcfg):
    res = _results(tmp_path, rcfg, [("AD", "002_S_0295_bl"), ("AD", "002_S_0295_m12"), ("CN", "003_S_1000_bl")])
    keys = rf.expected_feature_keys(rcfg)
    long = unified.build_long(res, True, keys)
    # shuffle the long table: the wide table must not change, because joins are by key
    wide = unified.build_wide(long, res, True)
    wide_shuffled = unified.build_wide(long.sample(frac=1.0, random_state=0), res[::-1], True)
    pd.testing.assert_frame_equal(wide, wide_shuffled)

    # every wide cell equals that scan's own extracted value, for both families
    for r in res:
        row = wide.set_index("ScanID").loc[r.identity.scan_id]
        assert row["Left_Hippocampus_Volume_mm3"] == r.features["Left_Hippocampus_Volume_mm3"]
        assert row["lh_Insula_vox_Mean"] == pytest.approx(r.features["lh_Insula_vox_Mean"])
        assert row["rh_Entorhinal_original_glcm_Contrast"] == pytest.approx(
            r.radiomics["rh_Entorhinal"]["original_glcm_Contrast"])

    # 9: no duplicate columns; families are disjoint
    assert wide.columns.is_unique
    fs_cols = set(unified.expected_fs_columns(True))
    rad_cols = set(unified.radiomics_columns(keys))
    assert not fs_cols & rad_cols and fs_cols | rad_cols <= set(wide.columns)

    # 10: wide and long hold exactly the same values
    melted = wide.melt(id_vars=["ScanID"], value_vars=sorted(fs_cols | rad_cols),
                       var_name="FeatureName", value_name="WideValue")
    both = long.merge(melted, on=["ScanID", "FeatureName"], how="outer", validate="one_to_one", indicator=True)
    assert (both["_merge"] == "both").all()
    assert np.allclose(both["Value"], both["WideValue"], equal_nan=True)
    assert len(long) == len(res) * (len(fs_cols) + len(rad_cols))


def test_duplicate_feature_names_are_rejected():
    with pytest.raises(unified.DuplicateFeatureError):
        unified.validate_unique_feature_names(["Left_Hippocampus_original_glcm_Contrast"], ["original_glcm_Contrast"])
    unified.validate_unique_feature_names(unified.expected_fs_columns(True), ["original_glcm_Contrast"])


# ----------------------------------------------------------------- 11: one failure keeps the other family
def test_radiomics_failure_keeps_freesurfer_features(tmp_path, rcfg):
    sub = _subject(tmp_path / "data")
    for name in ("norm.mgz",):
        (sub.mri_dir / name).unlink()                       # no intensity image -> radiomics fails
    res = _process_subject(sub, _cfg(tmp_path, rcfg))
    long = unified.build_long([res], True, rf.expected_feature_keys(rcfg))
    fs = long[long.Provenance == "FreeSurfer"]
    rad = long[long.Provenance == "PyRadiomics"]
    assert (fs[fs.FeatureFamily == "freesurfer_morphometry"].ExtractionStatus == "OK").all()
    assert (rad.ExtractionStatus == "FAILED").all() and rad.Value.isna().all()
    wide = unified.build_wide(long, [res], True)
    assert wide.loc[0, "QC_Status"] == "INCOMPLETE" and wide.loc[0, "QC_PyRadiomics_ROIs_OK"] == 0
    assert wide.loc[0, "Left_Hippocampus_Volume_mm3"] > 0


def test_freesurfer_failure_keeps_radiomics_features(tmp_path, rcfg, monkeypatch):
    sub = _subject(tmp_path / "data")

    def boom(*a, **k):
        raise RuntimeError("corrupt stats")
    monkeypatch.setattr("fs_pipeline.pipeline.extract_subject", boom)
    res = _process_subject(sub, _cfg(tmp_path, rcfg))
    assert res.error == "corrupt stats" and len(res.radiomics) == N_ROI
    long = unified.build_long([res], True, rf.expected_feature_keys(rcfg))
    assert (long[long.Provenance == "FreeSurfer"].ExtractionStatus == "FAILED").all()
    assert (long[long.Provenance == "PyRadiomics"].ExtractionStatus == "OK").all()
    fails = unified.failures_dataframe([res], [])
    assert set(fails.FailureType) == {"FREESURFER_EXTRACTION_FAILED"}


# ----------------------------------------------------------------- end-to-end CLI
def _run(data, out, *extra):
    main(["--data-root", str(data), "--output-dir", str(out), *extra])


EXPECTED_FILES = ["master_features_wide.csv", "master_features_long.csv", "feature_metadata.csv",
                  "extraction_failures.csv", "missing_values.csv", "segmentation_summary.csv",
                  "qc_report.txt", "extraction_config.yaml"]


def test_unified_cli_one_command_produces_one_master_dataset(tmp_path):
    data = tmp_path / "data"
    make_subject(data, "MCI", "002_S_0295_bl", seed=1, scale=2)
    make_subject(data, "MCI", "002_S_0295_m12", seed=2, scale=2)
    make_subject(data, "AD", "005_S_0001_bl", seed=3, scale=2)
    (data / "AD" / "005_S_0001_bl" / "mri" / "norm.mgz").unlink()   # radiomics + voxel intensity fail here
    (data / "AD" / "005_S_0001_bl" / "mri" / "T1.mgz").write_bytes(b"")  # unreadable fallback image

    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    _run(data, out1, "--enable-pyradiomics", "--workers", "1")
    _run(data, out2, "--enable-pyradiomics", "--workers", "2")
    for name in EXPECTED_FILES:
        assert (out1 / name).is_file(), name
    for name in EXPECTED_FILES[:5]:
        assert (out1 / name).read_text() == (out2 / name).read_text(), f"{name} differs with --workers 2"

    wide = pd.read_csv(out1 / "master_features_wide.csv", dtype={"Visit": str})
    long = pd.read_csv(out1 / "master_features_long.csv")
    meta = pd.read_csv(out1 / "feature_metadata.csv")
    fails = pd.read_csv(out1 / "extraction_failures.csv")
    assert list(wide.ScanID) == ["005_S_0001_bl", "002_S_0295_bl", "002_S_0295_m12"]  # Group, ScanID order
    feature_cols = [c for c in wide.columns if c in set(meta.FeatureName)]
    assert len(feature_cols) == len(meta) == long.groupby("ScanID").size().iloc[0]
    assert set(meta.Provenance) == {"FreeSurfer", "PyRadiomics"}
    assert set(meta.FeatureFamily) == {"freesurfer_morphometry", "freesurfer_voxel", "pyradiomics"}
    assert set(meta[meta.Provenance == "PyRadiomics"].FeatureClass) == set(rf.REQUIRED_FEATURE_CLASSES)
    assert list(long.columns[:3]) == ["ParticipantID", "ScanID", "Visit"]

    bad = wide.set_index("ScanID").loc["005_S_0001_bl"]
    assert bad.QC_Status == "INCOMPLETE" and bad.Left_Hippocampus_Volume_mm3 > 0
    assert pd.isna(bad.Left_Hippocampus_original_firstorder_Mean)          # missing, not zero
    assert set(fails[fails.ScanID == "005_S_0001_bl"].FailureType) >= {"UNREADABLE_IMAGE", "INCOMPLETE_RECORD"}
    qc = (out1 / "qc_report.txt").read_text()
    assert "PyRadiomics       : 46 successful / 23 failed of 69" in qc
    cfg = yaml.safe_load((out1 / "extraction_config.yaml").read_text())
    assert cfg["pyradiomics"]["pyradiomics"]["setting"]["binWidth"] == 2
    assert cfg["library_versions"]["pyradiomics"]


def test_default_mode_keeps_legacy_freesurfer_only_tables(tmp_path):
    data = tmp_path / "data"
    make_subject(data, "AD", "S1")
    _run(data, tmp_path / "o")
    wide = pd.read_csv(tmp_path / "o" / "master_features_wide.csv")
    long = pd.read_csv(tmp_path / "o" / "master_features_long.csv")
    assert list(wide.columns[:2 + len(config.METADATA_COLUMNS)]) == ["SubjectID", "Group"] + config.METADATA_COLUMNS
    assert list(long.columns) == ["SubjectID", "Group", "Hemisphere", "Region", "Feature", "Value"]
    assert not any("original_" in c for c in wide.columns)
    meta = pd.read_csv(tmp_path / "o" / "feature_metadata.csv")
    assert set(meta.Provenance) == {"FreeSurfer"} and len(meta) == len(wide.columns) - 2 - len(config.METADATA_COLUMNS)
    assert yaml.safe_load((tmp_path / "o" / "extraction_config.yaml").read_text())["pyradiomics"] is None


def test_invalid_radiomics_config_stops_before_extraction(tmp_path):
    data = tmp_path / "data"
    make_subject(data, "AD", "S1")
    bad = tmp_path / "bad.yaml"
    bad.write_text("pipeline: {}\n")
    with pytest.raises(SystemExit):
        _run(data, tmp_path / "o", "--enable-pyradiomics", "--radiomics-config", str(bad))
    assert not (tmp_path / "o").exists()
