"""
attendance_module.py ─ CSV attendance management.

Functions
---------
mark_attendance()        : Append a row; skip duplicates for today.
load_attendance()        : Return full CSV as a DataFrame.
generate_session_summary(): Compute today's statistics.
reset_session()          : Clear in-memory dedup set (call between sessions).
"""

import os
import csv
from datetime import datetime, date

import pandas as pd

from core.config import ATTENDANCE_CSV

# Column schema — order matters for CSV header
_COLUMNS = ["Name", "Date", "Time", "Behaviour"]

# In-memory set of names already marked in the CURRENT session.
# Prevents marking the same student multiple times even if they are
# recognised in rapid succession across frames.
_marked_this_session: set = set()


# ── Internal helpers ──────────────────────────────────────────────────────────

def _ensure_csv() -> None:
    """Create the CSV file with headers if it doesn't already exist."""
    if not os.path.exists(ATTENDANCE_CSV):
        with open(ATTENDANCE_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_COLUMNS)
            writer.writeheader()


def _load_todays_names() -> set:
    """
    Read the CSV and return the set of names already marked today.
    Called once on the first mark_attendance() call so restarts don't
    produce duplicates.
    """
    _ensure_csv()
    today_str = date.today().isoformat()
    marked: set = set()

    try:
        df = pd.read_csv(ATTENDANCE_CSV, dtype=str)
        if "Date" in df.columns and "Name" in df.columns:
            today_rows = df[df["Date"] == today_str]
            marked = set(today_rows["Name"].dropna().tolist())
    except Exception:
        pass  # Empty or malformed CSV — start fresh

    return marked


# ── Public API ────────────────────────────────────────────────────────────────

def mark_attendance(name: str, behaviour: str) -> bool:
    """
    Write one attendance row to the CSV.

    Rules
    -----
    - "Unknown" faces are never recorded.
    - Each student is marked at most once per session (dedup via
      _marked_this_session + pre-loaded today's names from CSV).

    Returns
    -------
    True  — row was written (new record)
    False — skipped (duplicate or Unknown)
    """
    global _marked_this_session

    if name == "Unknown":
        return False

    # Lazy initialisation: on the very first call, load today's names from CSV
    if not _marked_this_session:
        _marked_this_session = _load_todays_names()

    if name in _marked_this_session:
        return False  # Already marked today

    _ensure_csv()
    now = datetime.now()

    with open(ATTENDANCE_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS)
        writer.writerow(
            {
                "Name": name,
                "Date": now.strftime("%Y-%m-%d"),
                "Time": now.strftime("%H:%M:%S"),
                "Behaviour": behaviour,
            }
        )

    _marked_this_session.add(name)
    print(f"[ATTENDANCE] ✅ Marked: {name} | {behaviour} | {now.strftime('%H:%M:%S')}")
    return True


def load_attendance() -> pd.DataFrame:
    """
    Return the full attendance CSV as a pandas DataFrame.
    Returns an empty DataFrame (with correct columns) if the file is missing.
    """
    _ensure_csv()
    try:
        df = pd.read_csv(ATTENDANCE_CSV, dtype=str)
        # Ensure all expected columns are present
        for col in _COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[_COLUMNS]
    except Exception:
        return pd.DataFrame(columns=_COLUMNS)


def generate_session_summary() -> dict:
    """
    Compute today's attendance statistics.

    Returns
    -------
    dict with keys:
        total_students   : int
        attentive        : int
        distracted       : int
        using_phone      : int
        attentiveness_pct: float (0–100)
    """
    df = load_attendance()
    today_str = date.today().isoformat()

    if df.empty or "Date" not in df.columns:
        return _empty_summary()

    today_df = df[df["Date"] == today_str]
    total = len(today_df)

    if total == 0:
        return _empty_summary()

    attentive   = int((today_df["Behaviour"] == "Attentive").sum())
    distracted  = int((today_df["Behaviour"] == "Distracted").sum())
    using_phone = int((today_df["Behaviour"] == "Using Phone").sum())
    pct = round((attentive / total) * 100.0, 1)

    return {
        "total_students":    total,
        "attentive":         attentive,
        "distracted":        distracted,
        "using_phone":       using_phone,
        "attentiveness_pct": pct,
    }


def reset_session() -> None:
    """Clear the in-memory dedup set. Call this to start a fresh session."""
    global _marked_this_session
    _marked_this_session.clear()
    print("[ATTENDANCE] Session reset. Dedup cache cleared.")


# ── Private ───────────────────────────────────────────────────────────────────

def _empty_summary() -> dict:
    return {
        "total_students":    0,
        "attentive":         0,
        "distracted":        0,
        "using_phone":       0,
        "attentiveness_pct": 0.0,
    }
