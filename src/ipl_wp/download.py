"""Download and unpack the free Cricsheet IPL JSON archive."""

from __future__ import annotations

import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from ipl_wp.config import CRICSHEET_IPL_JSON_URL, RAW_DIR, RAW_JSON_DIR


def download_ipl_json(force: bool = False) -> Path:
    """Fetch ``ipl_json.zip`` and extract match files.

    Returns the directory that contains one JSON file per match.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / "ipl_json.zip"
    if force or not archive.exists():
        urlretrieve(CRICSHEET_IPL_JSON_URL, archive)

    RAW_JSON_DIR.mkdir(parents=True, exist_ok=True)
    marker = RAW_JSON_DIR / ".extracted"
    if force or not marker.exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(RAW_JSON_DIR)
        marker.write_text("ok\n", encoding="utf-8")
    return RAW_JSON_DIR
