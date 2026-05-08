"""
database.py
===========
Handles all SQLite interactions for the Sequence Alignment App.
Creates the database/table on first run and exposes simple save/fetch helpers.
"""

import sqlite3
import pandas as pd
from datetime import datetime

DB_PATH = "alignment_history.db"


# ─────────────────────────────────────────────
# Initialisation
# ─────────────────────────────────────────────

def init_db() -> None:
    """
    Create the SQLite database and the `alignment_history` table if they do not
    already exist.  Safe to call on every app startup.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alignment_history (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            sequence1       TEXT    NOT NULL,
            sequence2       TEXT    NOT NULL,
            alignment_type  TEXT    NOT NULL,
            match_score     INTEGER NOT NULL,
            mismatch_score  INTEGER NOT NULL,
            gap_penalty     INTEGER NOT NULL,
            final_score     INTEGER NOT NULL,
            aligned_seq1    TEXT    NOT NULL,
            aligned_seq2    TEXT    NOT NULL,
            timestamp       TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────
# Save a result
# ─────────────────────────────────────────────

def save_alignment(
    sequence1: str,
    sequence2: str,
    alignment_type: str,
    match_score: int,
    mismatch_score: int,
    gap_penalty: int,
    final_score: int,
    aligned_seq1: str,
    aligned_seq2: str,
) -> None:
    """
    Persist one alignment run to the database.

    Parameters
    ----------
    sequence1, sequence2 : str   Original (un-aligned) input sequences
    alignment_type       : str   'Global (Needleman–Wunsch)' or 'Local (Smith–Waterman)'
    match_score          : int   Match reward used
    mismatch_score       : int   Mismatch penalty used
    gap_penalty          : int   Gap penalty used
    final_score          : int   Score returned by the algorithm
    aligned_seq1/2       : str   Gapped aligned sequences
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO alignment_history
            (sequence1, sequence2, alignment_type,
             match_score, mismatch_score, gap_penalty,
             final_score, aligned_seq1, aligned_seq2, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        sequence1, sequence2, alignment_type,
        match_score, mismatch_score, gap_penalty,
        final_score, aligned_seq1, aligned_seq2, timestamp,
    ))
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────
# Fetch history
# ─────────────────────────────────────────────

def fetch_history() -> pd.DataFrame:
    """
    Return all past alignment runs as a pandas DataFrame, ordered most-recent first.
    Returns an empty DataFrame (with correct columns) if no records exist yet.
    """
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM alignment_history ORDER BY id DESC",
        conn,
    )
    conn.close()
    return df


def clear_history() -> None:
    """Delete all records from alignment_history (useful for the 'Clear History' button)."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM alignment_history")
    conn.commit()
    conn.close()
