"""Download the UCI "Default of Credit Card Clients" dataset (CC BY 4.0) into data/raw/.

Source: Yeh, I-Cheng (2009). UCI Machine Learning Repository, https://doi.org/10.24432/C55S3H
The raw file is not committed to git; this script fetches it and verifies its SHA-256 checksum.
"""
from __future__ import annotations

import hashlib
import io
import pathlib
import sys
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
XLS_NAME = "default of credit card clients.xls"
XLS_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
RAW_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / XLS_NAME
    if target.exists() and sha256(target) == XLS_SHA256:
        print(f"Already present and verified: {target}")
        return 0
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extract(XLS_NAME, RAW_DIR)
    digest = sha256(target)
    if digest != XLS_SHA256:
        print(f"Checksum mismatch: got {digest}, expected {XLS_SHA256}", file=sys.stderr)
        return 1
    print(f"Saved and verified {target} (sha256 {digest[:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
