"""
alignment.py
============
Implements Global Alignment (Needleman–Wunsch) and Local Alignment (Smith–Waterman)
from scratch using dynamic programming. No bioinformatics libraries required.
"""

import pandas as pd


# ─────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────

def _score(a: str, b: str, match: int, mismatch: int) -> int:
    """Return match score if characters are equal, else mismatch penalty."""
    return match if a == b else mismatch


# ─────────────────────────────────────────────
# Needleman–Wunsch  (Global Alignment)
# ─────────────────────────────────────────────

def needleman_wunsch(seq1: str, seq2: str, match: int, mismatch: int, gap: int):
    """
    Perform global sequence alignment using the Needleman–Wunsch algorithm.

    Parameters
    ----------
    seq1, seq2 : str   Input sequences (rows = seq1, cols = seq2)
    match      : int   Score awarded for a matched character pair
    mismatch   : int   Penalty for a mismatched character pair (usually negative)
    gap        : int   Penalty applied for each gap introduced (usually negative)

    Returns
    -------
    matrix      : list[list[int]]  Full DP scoring matrix  (rows = len(seq1)+1, cols = len(seq2)+1)
    aligned1    : str              Aligned version of seq1  (with '-' for gaps)
    aligned2    : str              Aligned version of seq2  (with '-' for gaps)
    score       : int              Final alignment score (top-right corner of matrix after traceback)
    df          : pd.DataFrame     Matrix formatted for display
    """
    m, n = len(seq1), len(seq2)

    # ── 1. Initialise ──────────────────────────────────────────────────────────
    # Create (m+1) x (n+1) matrix filled with zeros.
    # Extra row/column represent the gap-only prefix alignments.
    matrix = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        matrix[i][0] = i * gap          # aligning seq1[0..i] against empty string
    for j in range(n + 1):
        matrix[0][j] = j * gap          # aligning seq2[0..j] against empty string

    # ── 2. Fill ────────────────────────────────────────────────────────────────
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            diag  = matrix[i-1][j-1] + _score(seq1[i-1], seq2[j-1], match, mismatch)
            up    = matrix[i-1][j]   + gap    # gap in seq2 (delete from seq1)
            left  = matrix[i][j-1]   + gap    # gap in seq1 (insert into seq2)
            matrix[i][j] = max(diag, up, left)

    # ── 3. Traceback ───────────────────────────────────────────────────────────
    aligned1, aligned2 = [], []
    i, j = m, n

    while i > 0 or j > 0:
        current = matrix[i][j]

        if i > 0 and j > 0 and current == matrix[i-1][j-1] + _score(seq1[i-1], seq2[j-1], match, mismatch):
            # Diagonal move → character match/mismatch
            aligned1.append(seq1[i-1])
            aligned2.append(seq2[j-1])
            i -= 1; j -= 1
        elif i > 0 and current == matrix[i-1][j] + gap:
            # Up move → gap in seq2
            aligned1.append(seq1[i-1])
            aligned2.append('-')
            i -= 1
        else:
            # Left move → gap in seq1
            aligned1.append('-')
            aligned2.append(seq2[j-1])
            j -= 1

    aligned1 = ''.join(reversed(aligned1))
    aligned2 = ''.join(reversed(aligned2))
    final_score = matrix[m][n]

    # ── 4. Format matrix as DataFrame ─────────────────────────────────────────
    # Use numbered labels to avoid duplicate column/index errors when sequences
    # contain repeated characters (e.g. "ACGTACGT" has two A's, two C's, etc.)
    col_labels = [' '] + [f'{c}{j}' for j, c in enumerate(seq2)]
    row_labels = [' '] + [f'{c}{i}' for i, c in enumerate(seq1)]
    df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)

    return matrix, aligned1, aligned2, final_score, df


# ─────────────────────────────────────────────
# Smith–Waterman  (Local Alignment)
# ─────────────────────────────────────────────

def smith_waterman(seq1: str, seq2: str, match: int, mismatch: int, gap: int):
    """
    Perform local sequence alignment using the Smith–Waterman algorithm.

    The key difference from NW is:
      • Matrix cells are floored at 0  (no negative values allowed)
      • Traceback starts from the HIGHEST value cell (not the corner)
      • Traceback stops when a 0 is reached

    Parameters / Returns  — same structure as needleman_wunsch().
    """
    m, n = len(seq1), len(seq2)

    # ── 1. Initialise ──────────────────────────────────────────────────────────
    # All cells (including borders) start at 0 for Smith–Waterman.
    matrix = [[0] * (n + 1) for _ in range(m + 1)]

    # ── 2. Fill ────────────────────────────────────────────────────────────────
    best_score = 0
    best_pos   = (0, 0)           # position of the highest-scoring cell

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            diag  = matrix[i-1][j-1] + _score(seq1[i-1], seq2[j-1], match, mismatch)
            up    = matrix[i-1][j]   + gap
            left  = matrix[i][j-1]   + gap
            matrix[i][j] = max(0, diag, up, left)   # ← floor at 0

            if matrix[i][j] > best_score:
                best_score = matrix[i][j]
                best_pos   = (i, j)

    # ── 3. Traceback ───────────────────────────────────────────────────────────
    aligned1, aligned2 = [], []
    i, j = best_pos

    while i > 0 and j > 0 and matrix[i][j] > 0:
        current = matrix[i][j]

        if current == matrix[i-1][j-1] + _score(seq1[i-1], seq2[j-1], match, mismatch):
            aligned1.append(seq1[i-1])
            aligned2.append(seq2[j-1])
            i -= 1; j -= 1
        elif current == matrix[i-1][j] + gap:
            aligned1.append(seq1[i-1])
            aligned2.append('-')
            i -= 1
        else:
            aligned1.append('-')
            aligned2.append(seq2[j-1])
            j -= 1

    aligned1 = ''.join(reversed(aligned1))
    aligned2 = ''.join(reversed(aligned2))

    # ── 4. Format matrix as DataFrame ─────────────────────────────────────────
    col_labels = [' '] + [f'{c}{j}' for j, c in enumerate(seq2)]
    row_labels = [' '] + [f'{c}{i}' for i, c in enumerate(seq1)]
    df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)

    return matrix, aligned1, aligned2, best_score, df
