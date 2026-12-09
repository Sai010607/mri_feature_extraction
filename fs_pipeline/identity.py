"""
identity.py
===========
Participant / scan / visit identifiers used as the merge keys of the unified
dataset.

* ScanID        -- the FreeSurfer subject folder name. Every scan (every
                   recon-all run) is its own folder, so repeated scans of one
                   participant always keep distinct ScanIDs.
* ParticipantID -- from --scan-manifest if given; else the ADNI PTID pattern
                   (config.PARTICIPANT_ID_REGEX) found in the folder name; else
                   the folder name itself (flagged as ``folder_name_fallback``
                   in QC, because longitudinal linking is then NOT established).
* Visit / AcquisitionDate -- from the manifest, else parsed from the folder
                   name (config.VISIT_REGEX / config.DATE_REGEX), else empty.

Nothing here looks at diagnosis, so identifiers cannot leak label information.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from . import config
from .models import ScanIdentity

logger = logging.getLogger("fs_pipeline.identity")

MANIFEST_COLUMNS = ["ScanID", "ParticipantID", "Visit", "AcquisitionDate"]


def load_scan_manifest(path: Optional[Path]) -> Dict[str, Dict[str, str]]:
    """
    Read an optional CSV with a ``ScanID`` column (= subject folder name) and
    any of ParticipantID, Visit, AcquisitionDate. Returns {ScanID: {col: value}}.
    Duplicate ScanIDs are an error: two different identities for one scan
    would make the merge ambiguous.
    """
    if path is None:
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "ScanID" not in df.columns:
        raise ValueError(f"Scan manifest {path} has no 'ScanID' column")
    df["ScanID"] = df["ScanID"].str.strip()
    dupes = df.loc[df["ScanID"].duplicated(), "ScanID"].unique().tolist()
    if dupes:
        raise ValueError(f"Scan manifest {path} lists these ScanIDs more than once: {dupes[:10]}")
    cols = [c for c in MANIFEST_COLUMNS[1:] if c in df.columns]
    return {row["ScanID"]: {c: str(row[c]).strip() for c in cols} for _, row in df.iterrows()}


def _parse_date(name: str) -> str:
    m = re.search(config.DATE_REGEX, name)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""


def resolve_identity(scan_id: str, manifest: Optional[Dict[str, Dict[str, str]]] = None) -> ScanIdentity:
    """Build the ScanIdentity for one subject folder name."""
    entry = (manifest or {}).get(scan_id, {})

    participant = entry.get("ParticipantID", "")
    source = "manifest" if participant else ""
    if not participant:
        m = re.search(config.PARTICIPANT_ID_REGEX, scan_id)
        if m:
            participant, source = m.group(1), "regex"
        else:
            participant, source = scan_id, "folder_name_fallback"

    visit = entry.get("Visit", "")
    if not visit:
        m = re.search(config.VISIT_REGEX, scan_id, flags=re.IGNORECASE)
        visit = m.group(1).lower() if m else ""

    date = entry.get("AcquisitionDate", "") or _parse_date(scan_id)
    return ScanIdentity(participant, scan_id, visit, date, source)
