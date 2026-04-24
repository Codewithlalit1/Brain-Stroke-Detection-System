#!/usr/bin/env python3
"""
Download a small, balanced subset of the PhysioNet CVES dataset.

Target: ~1-2 GB (30 patients, head-up-tilt recordings only).
The full dataset is 173 GB — this script is intentionally conservative.

PhysioNet requires a free account and DUA acceptance before downloading:
    https://physionet.org/content/cves/1.0.0/

Usage:
    python src/download_data.py                     # prompts for credentials
    python src/download_data.py -u USER -p PASS
    python src/download_data.py --no-auth           # if open-access

Requirements:
    pip install requests tqdm pandas openpyxl
"""

import argparse
import csv
import getpass
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# ===========================================================================
# CONFIG — edit these to scale the download without touching any other code
# ===========================================================================

NUM_STROKE_PATIENTS   = 15          # how many stroke patients to include
NUM_CONTROL_PATIENTS  = 15          # how many control patients to include
FOLDERS_TO_DOWNLOAD   = ["head-up-tilt"]          # primary protocol folder(s)
FALLBACK_FOLDERS      = ["sit-stand-balance"]      # used if patient missing from primary

MAX_RETRIES     = 3      # per-file retry attempts on network failure
RETRY_DELAY     = 2.0    # seconds before first retry; doubles each attempt
REQUEST_DELAY   = 0.25   # polite delay between requests (seconds)

# ---------------------------------------------------------------------------
# Paths and URLs (derived from CONFIG above — no need to edit)
# ---------------------------------------------------------------------------

BASE_URL = "https://physionet.org/files/cves/1.0.0/"
RAW_DIR  = Path(__file__).resolve().parents[1] / "data" / "raw"

METADATA_FILES = [
    "subjects.csv",
    "files-and-variables.xlsx",
    "RECORDS",
    "day1-day2-protocol.docx",
]

RECORD_EXTENSIONS = [".hea", ".dat", ".marker"]   # .marker is optional


# ===========================================================================
# Authentication
# ===========================================================================

def build_session(username: str | None, password: str | None,
                  no_auth: bool) -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = "stroke-classifier/1.0 (research)"
    if no_auth:
        return session
    if not username:
        username = (os.environ.get("PHYSIONET_USER")
                    or input("PhysioNet username: ").strip())
    if not password:
        password = (os.environ.get("PHYSIONET_PASS")
                    or getpass.getpass("PhysioNet password: "))
    session.auth = (username, password)
    return session


def check_access(session: requests.Session) -> None:
    """Fail fast with a clear error if credentials are wrong or DUA not signed."""
    try:
        r = session.head(BASE_URL, timeout=10, allow_redirects=True)
        r.raise_for_status()
    except requests.HTTPError as exc:
        code = exc.response.status_code
        if code == 401:
            sys.exit(
                "ERROR: Authentication failed.\n"
                "  • Check your PhysioNet username and password.\n"
                "  • You must accept the DUA at: "
                "https://physionet.org/content/cves/1.0.0/"
            )
        sys.exit(f"ERROR: Server returned {code} for {BASE_URL}")
    except requests.ConnectionError:
        sys.exit("ERROR: No network connection.")
    print("  Access OK.\n")


# ===========================================================================
# Download helpers
# ===========================================================================

def _remote_size(url: str, session: requests.Session) -> int:
    """Return Content-Length from a HEAD request, or -1 on failure."""
    try:
        r = session.head(url, timeout=10, allow_redirects=True)
        if r.ok:
            return int(r.headers.get("Content-Length", -1))
    except requests.RequestException:
        pass
    return -1


def download_file(url: str, dest: Path, session: requests.Session,
                  desc: str | None = None) -> int:
    """
    Download *url* to *dest* with a tqdm progress bar.

    Skips the file if it already exists with the correct byte count.
    Retries up to MAX_RETRIES times with exponential back-off.

    Returns:
        bytes written (0 if skipped or failed)
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    label = desc or dest.name

    # --- skip if complete ---
    if dest.exists():
        remote = _remote_size(url, session)
        if remote > 0 and dest.stat().st_size == remote:
            tqdm.write(f"  [skip]   {label}")
            return 0
        # partial file — re-download
        dest.unlink()

    for attempt in range(MAX_RETRIES):
        try:
            with session.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length", 0))
                with tqdm(
                    total=total or None,
                    unit="B", unit_scale=True, unit_divisor=1024,
                    desc=f"  {label}", leave=False,
                    bar_format="{desc}: {percentage:3.0f}% {bar} {n_fmt}/{total_fmt} [{rate_fmt}]",
                ) as pbar:
                    with open(dest, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 17):  # 128 KB
                            fh.write(chunk)
                            pbar.update(len(chunk))
            size = dest.stat().st_size
            tqdm.write(f"  [done]   {label}  ({size / 1e6:.1f} MB)")
            return size

        except (requests.RequestException, OSError) as exc:
            dest.unlink(missing_ok=True)
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_DELAY * (2 ** attempt)
                tqdm.write(
                    f"  [retry {attempt + 1}/{MAX_RETRIES}] {label}: "
                    f"{exc!s} — waiting {wait:.0f}s"
                )
                time.sleep(wait)
            else:
                tqdm.write(f"  [failed] {label}: {exc!s}")
                return 0

    return 0  # unreachable but keeps type checker happy


# ===========================================================================
# Metadata download
# ===========================================================================

def download_metadata(session: requests.Session, raw_dir: Path) -> None:
    print("─" * 55)
    print("Step 1 — Downloading metadata files")
    print("─" * 55)
    for name in METADATA_FILES:
        url  = BASE_URL + name
        dest = raw_dir / name
        download_file(url, dest, session, desc=name)
        time.sleep(REQUEST_DELAY)


# ===========================================================================
# subjects.csv parsing
# ===========================================================================

# Column names that PhysioNet CVES datasets commonly use — order = priority.
_ID_HINTS    = ["record", "subject", "patient", "id"]
_GROUP_HINTS = ["group", "label", "class", "condition", "diagnosis", "stroke"]

# Canonical group-value mapping (all comparisons are lower-cased).
_STROKE_TOKENS  = {"stroke", "s", "1", "yes", "case"}
_CONTROL_TOKENS = {"control", "ctrl", "c", "0", "no", "healthy"}


def _detect_column(df: pd.DataFrame, hints: list[str]) -> str:
    """Return the first column whose name matches any hint (case-insensitive)."""
    cols_lower = {c.lower(): c for c in df.columns}
    for h in hints:
        if h in cols_lower:
            return cols_lower[h]
    # Fall back to the first column for ID, second for group
    return df.columns[0] if hints is _ID_HINTS else df.columns[1]


def _normalise_group(val: str) -> str | None:
    v = str(val).strip().lower()
    if v in _STROKE_TOKENS:
        return "stroke"
    if v in _CONTROL_TOKENS:
        return "control"
    return None


def parse_subjects(csv_path: Path) -> pd.DataFrame:
    """
    Read subjects.csv and return a tidy DataFrame with columns:
        patient_id (str), group ('stroke' | 'control')

    Auto-detects column names so the script survives minor schema changes.
    """
    raw = pd.read_csv(csv_path, dtype=str)
    raw.columns = raw.columns.str.strip()

    id_col    = _detect_column(raw, _ID_HINTS)
    group_col = _detect_column(raw, _GROUP_HINTS)

    print(f"  subjects.csv  →  id='{id_col}', group='{group_col}'")
    print(f"  Unique group values: {raw[group_col].unique().tolist()}")

    df = pd.DataFrame({
        "patient_id": raw[id_col].str.strip(),
        "group":      raw[group_col].str.strip().map(_normalise_group),
    })

    unrecognised = df[df["group"].isna()]
    if not unrecognised.empty:
        print(
            f"  WARNING: {len(unrecognised)} rows with unrecognised group values "
            f"were dropped: {unrecognised['group'].unique().tolist()}"
        )
        df = df.dropna(subset=["group"])

    return df.reset_index(drop=True)


# ===========================================================================
# RECORDS parser — determines which patients actually have recordings
# ===========================================================================

def parse_records(records_path: Path) -> dict[str, set[str]]:
    """
    Parse the WFDB RECORDS file and return a mapping of folder → set of
    lowercase patient IDs that have data in that folder.

    RECORDS lines look like:
        data/head-up-tilt/s0064-head-up-tilt
        data/sit-stand-balance/s0064-sit-stand-balance

    The patient ID is extracted by stripping the trailing '-{folder}' suffix.
    """
    folder_patients: dict[str, set[str]] = {}
    with open(records_path) as fh:
        for line in fh:
            parts = line.strip().split("/")
            if len(parts) < 3:
                continue
            folder = parts[1]           # e.g. "head-up-tilt"
            stem   = parts[2]           # e.g. "s0064-head-up-tilt"
            pid    = stem.replace(f"-{folder}", "").lower()
            folder_patients.setdefault(folder, set()).add(pid)
    return folder_patients


# ===========================================================================
# Patient selection
# ===========================================================================

def select_patients(df: pd.DataFrame, valid_ids: set[str]) -> pd.DataFrame:
    """
    Return a balanced subset of NUM_STROKE_PATIENTS + NUM_CONTROL_PATIENTS rows,
    restricted to patients confirmed present in the RECORDS file.

    valid_ids: lowercase patient IDs that exist in the target folder(s).
    Selection is deterministic: sort by patient_id, take the first N of each class.
    """
    # Filter to only subjects who actually have recordings
    df = df.copy()
    df["_pid_lower"] = df["patient_id"].str.lower()
    df = df[df["_pid_lower"].isin(valid_ids)].drop(columns="_pid_lower")

    stroke  = (df[df["group"] == "stroke"]
               .sort_values("patient_id")
               .head(NUM_STROKE_PATIENTS))
    control = (df[df["group"] == "control"]
               .sort_values("patient_id")
               .head(NUM_CONTROL_PATIENTS))

    available_s = len(df[df["group"] == "stroke"])
    available_c = len(df[df["group"] == "control"])
    if len(stroke) < NUM_STROKE_PATIENTS:
        print(
            f"  WARNING: only {available_s} stroke patients with recordings "
            f"(wanted {NUM_STROKE_PATIENTS})"
        )
    if len(control) < NUM_CONTROL_PATIENTS:
        print(
            f"  WARNING: only {available_c} control patients with recordings "
            f"(wanted {NUM_CONTROL_PATIENTS})"
        )

    selected = pd.concat([stroke, control]).reset_index(drop=True)
    print(
        f"  Selected {len(stroke)} stroke + {len(control)} control "
        f"= {len(selected)} patients"
    )
    return selected


# ===========================================================================
# Per-patient file download
# ===========================================================================

def _try_download_patient(patient_id: str, folder: str,
                           session: requests.Session,
                           raw_dir: Path) -> tuple[bool, int]:
    """
    Try to download all RECORD_EXTENSIONS for *patient_id* from *folder*.

    The .hea file is mandatory — if it returns 404 the whole attempt fails.
    .dat is expected. .marker is optional (silently skipped on 404).

    Returns (success, bytes_downloaded).
    """
    dest_dir = raw_dir / "data" / folder
    total_bytes = 0
    got_hea = False

    # Actual filenames use lowercase ID + protocol suffix, e.g. s0064-head-up-tilt.hea
    record_stem = f"{patient_id.lower()}-{folder}"

    for ext in RECORD_EXTENSIONS:
        url  = f"{BASE_URL}data/{folder}/{record_stem}{ext}"
        dest = dest_dir / f"{record_stem}{ext}"

        is_optional = ext == ".marker"

        # Quick existence check before committing to a full download
        head_r = session.head(url, timeout=10, allow_redirects=True)
        time.sleep(REQUEST_DELAY)
        if not head_r.ok:
            if is_optional:
                continue          # .marker may simply not exist
            if head_r.status_code == 404:
                return False, 0   # patient not in this folder
            head_r.raise_for_status()

        n = download_file(url, dest, session,
                          desc=f"{record_stem}{ext} [{folder}]")
        total_bytes += n
        time.sleep(REQUEST_DELAY)

        if ext == ".hea":
            got_hea = True

    return got_hea, total_bytes


def download_patients(selected: pd.DataFrame,
                      session: requests.Session,
                      raw_dir: Path) -> dict:
    """
    Download recordings for every selected patient.
    Tries FOLDERS_TO_DOWNLOAD in order; falls back to FALLBACK_FOLDERS.

    Returns a result dict for use in the summary.
    """
    all_folders = FOLDERS_TO_DOWNLOAD + FALLBACK_FOLDERS
    results = {
        "downloaded": 0, "skipped": 0, "missing": 0,
        "by_folder": {f: 0 for f in all_folders},
        "total_bytes": 0,
    }

    print()
    with tqdm(total=len(selected), desc="Patients", unit="pt") as outer:
        for _, row in selected.iterrows():
            pid   = row["patient_id"]
            group = row["group"]
            outer.set_postfix(patient=pid, group=group[0].upper())

            found = False
            for folder in all_folders:
                try:
                    ok, nbytes = _try_download_patient(pid, folder,
                                                       session, raw_dir)
                except requests.HTTPError as exc:
                    tqdm.write(
                        f"  [warn] {pid} / {folder}: HTTP {exc.response.status_code}"
                    )
                    continue

                if ok:
                    results["total_bytes"] += nbytes
                    results["by_folder"][folder] += 1
                    if nbytes == 0:
                        results["skipped"] += 1
                    else:
                        results["downloaded"] += 1
                    found = True
                    break
                elif folder == all_folders[-1]:
                    tqdm.write(f"  [warn] {pid}: not found in any folder — skipping")

            if not found:
                results["missing"] += 1

            outer.update(1)

    return results


# ===========================================================================
# Summary
# ===========================================================================

def print_summary(selected: pd.DataFrame, results: dict, raw_dir: Path) -> None:
    n_stroke  = (selected["group"] == "stroke").sum()
    n_control = (selected["group"] == "control").sum()
    mb = results["total_bytes"] / 1e6

    print()
    print("=" * 55)
    print("  Download complete")
    print("=" * 55)
    print(f"  Patients selected : {len(selected)}"
          f"  ({n_stroke} stroke, {n_control} control)")
    print(f"  Files downloaded  : {results['downloaded']}")
    print(f"  Files skipped     : {results['skipped']}  (already existed)")
    print(f"  Patients missing  : {results['missing']}")
    for folder, count in results["by_folder"].items():
        if count:
            print(f"  From {folder:<22}: {count} patients")
    print(f"  New data written  : {mb:.1f} MB")
    print(f"  Saved to          : {raw_dir}")
    print("=" * 55)
    print()
    print(f"Next step:  python src/feature_extractor.py")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download a balanced ~1-2 GB subset of the CVES dataset.")
    p.add_argument("-u", "--username", default=None)
    p.add_argument("-p", "--password", default=None,
                   help="Avoid; prefer interactive prompt or PHYSIONET_PASS env var")
    p.add_argument("--no-auth", action="store_true",
                   help="Skip authentication (for open-access mirrors)")
    p.add_argument("--dest", default=str(RAW_DIR),
                   help=f"Download root (default: {RAW_DIR})")
    return p.parse_args()


def main() -> None:
    args     = parse_args()
    raw_dir  = Path(args.dest)
    raw_dir.mkdir(parents=True, exist_ok=True)
    session  = build_session(args.username, args.password, args.no_auth)

    print(f"\nCVES subset downloader")
    print(f"  Target : {NUM_STROKE_PATIENTS} stroke + {NUM_CONTROL_PATIENTS} control")
    print(f"  Folders: {FOLDERS_TO_DOWNLOAD}  (fallback: {FALLBACK_FOLDERS})")
    print(f"  Dest   : {raw_dir}\n")

    check_access(session)

    # ── Step 1: metadata ────────────────────────────────────────────────────
    download_metadata(session, raw_dir)

    # ── Step 2: parse subjects.csv ──────────────────────────────────────────
    subjects_csv = raw_dir / "subjects.csv"
    if not subjects_csv.exists():
        sys.exit("ERROR: subjects.csv not found — metadata download may have failed.")

    print("\n" + "─" * 55)
    print("Step 2 — Parsing subjects.csv")
    print("─" * 55)
    subjects = parse_subjects(subjects_csv)

    # ── Step 3: select balanced subset ──────────────────────────────────────
    # ── Step 2.5: parse RECORDS to find which patients have recordings ──────
    records_file = raw_dir / "RECORDS"
    folder_map   = parse_records(records_file)
    all_target_folders = FOLDERS_TO_DOWNLOAD + FALLBACK_FOLDERS
    valid_ids: set[str] = set()
    for folder in all_target_folders:
        ids = folder_map.get(folder, set())
        valid_ids |= ids
        print(f"  RECORDS: {len(ids):>3} patients in '{folder}'")
    print(f"  RECORDS: {len(valid_ids)} unique patients across target folders")

    print("\n" + "─" * 55)
    print("Step 3 — Selecting balanced patient subset")
    print("─" * 55)
    selected = select_patients(subjects, valid_ids)

    out_csv = raw_dir / "selected_patients.csv"
    selected.to_csv(out_csv, index=False)
    print(f"  Saved selection → {out_csv}")

    # ── Step 4: download recordings ─────────────────────────────────────────
    print("\n" + "─" * 55)
    print("Step 4 — Downloading patient recordings")
    print("─" * 55)
    results = download_patients(selected, session, raw_dir)

    # ── Summary ─────────────────────────────────────────────────────────────
    print_summary(selected, results, raw_dir)


if __name__ == "__main__":
    main()
