#!/usr/bin/env python3
"""
Data loader for the PhysioNet CVES dataset.

Provides utilities for loading subject metadata, listing available WFDB
records, and reading signal data from .hea / .dat file pairs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

_ROOT   = Path(__file__).resolve().parents[1]
RAW_DIR = _ROOT / "data" / "raw"


# ===========================================================================
# 1. Subject metadata
# ===========================================================================

def load_subjects(csv_path: Path | None = None) -> pd.DataFrame:
    """
    Read subjects.csv and return a tidy DataFrame.

    Columns
    -------
    patient_id : uppercase subject identifier, e.g. 'S0064'
    label      : 0 = control, 1 = stroke
    age        : age in years (float, NaN if missing)
    gender     : 'M' or 'F' (NaN if missing)

    Also prints class balance to stdout.
    """
    if csv_path is None:
        csv_path = RAW_DIR / "subjects.csv"

    raw = pd.read_csv(
        csv_path,
        usecols=["subject_number", "group", "age", "gender"],
        dtype=str,
        low_memory=False,
    )
    raw.columns = raw.columns.str.strip()

    df = pd.DataFrame({
        "patient_id": raw["subject_number"].str.strip().str.upper(),
        "label":      raw["group"].str.strip().str.upper().map(
                          {"CONTROL": 0, "STROKE": 1}
                      ),
        "age":        pd.to_numeric(raw["age"], errors="coerce"),
        "gender":     raw["gender"].str.strip().str.upper(),
    })

    n_unknown = df["label"].isna().sum()
    if n_unknown:
        print(f"  [warn] {n_unknown} rows with unrecognised group label dropped")
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    n_total   = len(df)
    n_control = (df["label"] == 0).sum()
    n_stroke  = (df["label"] == 1).sum()
    print(f"Subjects : {n_total} total  |  "
          f"Control {n_control} ({100*n_control/n_total:.1f}%)  |  "
          f"Stroke {n_stroke} ({100*n_stroke/n_total:.1f}%)")

    return df


# ===========================================================================
# 2. Record listing
# ===========================================================================

def list_records(
    folder_name: str,
    data_dir: Path | None = None,
) -> list[tuple[Path, str]]:
    """
    Scan data/raw/data/{folder_name}/ for WFDB records.

    Returns a list of (record_path, patient_id) tuples where:
      - record_path  is the stem path passed to wfdb (no extension)
      - patient_id   is the uppercase subject identifier, e.g. 'S0064'

    Only records whose patient_id exists in subjects.csv are returned.
    Unmatched files trigger a warning but do not raise an exception.
    """
    if data_dir is None:
        data_dir = RAW_DIR / "data" / folder_name

    if not data_dir.exists():
        print(f"  [warn] folder not found: {data_dir}")
        return []

    subjects_csv = RAW_DIR / "subjects.csv"
    known_ids: set[str] = set()
    if subjects_csv.exists():
        tmp = pd.read_csv(subjects_csv, usecols=["subject_number"], dtype=str)
        known_ids = set(tmp["subject_number"].str.strip().str.upper())

    records: list[tuple[Path, str]] = []
    for hea in sorted(data_dir.glob("*.hea")):
        stem = hea.stem  # e.g. "s0185-sit-stand-balance"

        # Strip the trailing "-{folder_name}" suffix to recover the patient ID.
        # Works for any protocol folder (head-up-tilt, sit-stand-balance, …).
        patient_id = stem.replace(f"-{folder_name}", "").upper()  # e.g. "S0185"

        if known_ids and patient_id not in known_ids:
            print(f"  [warn] {stem}: patient '{patient_id}' not in subjects.csv")
            continue

        records.append((data_dir / stem, patient_id))

    print(f"Records in '{folder_name}': {len(records)} found")
    return records


# ===========================================================================
# 3. WFDB signal loader
# ===========================================================================

def load_wfdb_record(
    record_path: Path | str,
    sampfrom: int = 0,
    sampto: int | None = None,
) -> tuple[dict[str, np.ndarray], float, list[str]]:
    """
    Load a WFDB record and return physical signal values.

    Parameters
    ----------
    record_path : path to the record WITHOUT file extension
    sampfrom    : first frame to read (default 0)
    sampto      : last frame to read, exclusive (default: end of record)

    Returns
    -------
    signals   : {channel_name: 1-D float32 numpy array}
    fs        : base sampling frequency in Hz
    sig_names : channel names in the same order as the .hea file

    Multi-rate handling
    -------------------
    CVES records have all channels at 500 Hz (samps_per_frame = 1 each),
    so smooth_frames=True is a no-op but kept for datasets where channels
    differ.  It averages sub-samples per frame, bringing every channel to
    the base sampling rate.
    """
    rec = wfdb.rdrecord(
        str(record_path),
        sampfrom=sampfrom,
        sampto=sampto,
        smooth_frames=True,
    )

    fs        = float(rec.fs)
    sig_names = list(rec.sig_name)

    # p_signal: (n_samples, n_channels) float64; NaN marks invalid samples
    signals = {
        name: rec.p_signal[:, i].astype(np.float32)
        for i, name in enumerate(sig_names)
    }

    return signals, fs, sig_names


# ===========================================================================
# 4. Record inspector
# ===========================================================================

def inspect_record(record_path: Path | str) -> None:
    """
    Print a human-readable summary of a WFDB record.

    Reads only the header (no signal data), so it is fast even for large
    files.  Useful for debugging and sanity-checking new downloads.
    """
    rec = wfdb.rdheader(str(record_path))

    fs         = rec.fs
    sig_names  = rec.sig_name
    units      = rec.units
    n_samples  = rec.sig_len
    duration_s = n_samples / fs
    spf        = rec.samps_per_frame  # samples per frame per channel

    print(f"\n{'-'*54}")
    print(f"  Record   : {Path(record_path).name}")
    print(f"  Channels : {rec.n_sig}")
    print(f"  Base fs  : {fs} Hz")
    print(f"  Length   : {n_samples:,} samples  "
          f"({duration_s:.1f} s  /  {duration_s/60:.1f} min)")
    print(f"{'-'*54}")
    print(f"  {'Channel':<14} {'Unit':<12} {'Effective fs':>14}")
    print(f"  {'-'*42}")
    for name, unit, s in zip(sig_names, units, spf):
        print(f"  {name:<14} {unit:<12} {fs * s:>12.0f} Hz")
    print(f"{'-'*54}\n")


# ===========================================================================
# Self-test
# ===========================================================================

if __name__ == "__main__":
    import sys

    SEP = "-" * 54

    print(SEP)
    print("  CVES Data Loader — self-test")
    print(SEP)

    # ── 1. Subjects ──────────────────────────────────────────────────────────
    print("\n[1] Loading subjects.csv")
    subjects = load_subjects()
    print()
    print(subjects[["patient_id", "label", "age", "gender"]]
          .head(6).to_string(index=False))

    # ── 2. List records — try head-up-tilt, fall back to sit-stand-balance ──
    for folder in ("head-up-tilt", "sit-stand-balance"):
        print(f"\n[2] Listing records in '{folder}'")
        records = list_records(folder)
        if records:
            break
    else:
        print("\nNo records found in any folder.")
        print("Download .hea/.dat files to data/raw/data/<folder>/ first.")
        sys.exit(0)

    label_map = dict(zip(subjects["patient_id"], subjects["label"]))
    print()
    for rpath, pid in records:
        tag = {1: "STROKE", 0: "CONTROL"}.get(label_map.get(pid), "UNKNOWN")
        print(f"  {pid:<8}  [{tag:<7}]  {rpath.name}")

    # ── 3. Inspect first record ───────────────────────────────────────────────
    first_path, first_pid = records[0]
    print(f"\n[3] Inspecting record: {first_pid}")
    inspect_record(first_path)

    # ── 4. Load signals and show shape / range ────────────────────────────────
    print(f"[4] Loading signals from {first_pid}")
    signals, fs, sig_names = load_wfdb_record(first_path)

    print(f"  {len(signals)} channels at {fs:.0f} Hz\n")
    print(f"  {'Channel':<14} {'Samples':>10} {'Min':>12} {'Max':>12} {'NaN%':>8}")
    print(f"  {'-'*60}")
    for name in sig_names:
        arr     = signals[name]
        nan_pct = 100 * np.isnan(arr).mean()
        valid   = arr[~np.isnan(arr)]
        lo      = float(valid.min()) if len(valid) else float("nan")
        hi      = float(valid.max()) if len(valid) else float("nan")
        print(f"  {name:<14} {len(arr):>10,} {lo:>12.3f} {hi:>12.3f} {nan_pct:>7.2f}%")

    print("\n  Done.")