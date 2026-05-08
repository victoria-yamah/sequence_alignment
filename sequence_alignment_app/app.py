"""
app.py
======
Sequence Alignment Web App — Streamlit frontend + backend.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd

from alignment import needleman_wunsch, smith_waterman
from database import init_db, save_alignment, fetch_history, clear_history

# ─────────────────────────────────────────────
# Page configuration (must be FIRST Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sequence-Alignment Tool",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — clean, lab-report aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Global background ── */
.stApp {
    background: #0d1117;
    color: #e6edf3;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stRadio > label {
    color: #8b949e !important;
    font-size: 0.75rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}

/* ── Section headings ── */
h1 { font-family: 'Space Mono', monospace; color: #58a6ff; letter-spacing: -0.5px; }
h2, h3 { font-family: 'Space Mono', monospace; color: #e6edf3; }

/* ── Result card ── */
.result-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1rem;
}

/* ── Score badge ── */
.score-badge {
    display: inline-block;
    background: #1f6feb;
    color: #ffffff;
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    padding: 0.3rem 1.2rem;
    border-radius: 6px;
    margin-bottom: 0.5rem;
}

/* ── Aligned sequences display ── */
.seq-display {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 1rem 1.2rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.95rem;
    line-height: 1.9;
    overflow-x: auto;
    white-space: pre;
}
.seq-label { color: #8b949e; }
.seq-match { color: #3fb950; }
.seq-gap   { color: #f85149; }
.seq-mismatch { color: #d29922; }

/* ── Matrix table ── */
[data-testid="stDataFrame"] {
    font-family: 'Space Mono', monospace;
    font-size: 0.82rem;
}

/* ── Buttons ── */
.stButton > button {
    background: #1f6feb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    font-family: 'Space Mono', monospace;
    font-size: 0.9rem;
    padding: 0.5rem 1.4rem;
    transition: background 0.2s;
}
.stButton > button:hover { background: #388bfd; }

/* ── Success / Info ── */
.stSuccess { background: #0f2a1e; border-color: #3fb950; }
.stInfo    { background: #0c1e2e; border-color: #1f6feb; }

/* ── Divider ── */
hr { border-color: #30363d; }

/* ── Number inputs ── */
[data-testid="stNumberInput"] input {
    font-family: 'Space Mono', monospace;
    background: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Initialise database
# ─────────────────────────────────────────────
init_db()


# ─────────────────────────────────────────────
# Helper: render coloured alignment
# ─────────────────────────────────────────────
def render_alignment_html(seq1_aligned: str, seq2_aligned: str) -> str:
    """
    Build an HTML snippet that colours each column:
      • Green  → match
      • Yellow → mismatch
      • Red    → gap
    """
    line1_parts, match_parts, line2_parts = [], [], []

    for c1, c2 in zip(seq1_aligned, seq2_aligned):
        if c1 == '-' or c2 == '-':
            css = "seq-gap"
            mid = " "
        elif c1 == c2:
            css = "seq-match"
            mid = "|"
        else:
            css = "seq-mismatch"
            mid = "."

        line1_parts.append(f'<span class="{css}">{c1}</span>')
        match_parts.append(f'<span class="{css}">{mid}</span>')
        line2_parts.append(f'<span class="{css}">{c2}</span>')

    pad = '<span class="seq-label">Seq 1 : </span>'
    pad2 = '<span class="seq-label">Seq 2 : </span>'
    pad3 = '<span class="seq-label">       </span>'

    html = (
        f'<div class="seq-display">'
        f'{pad}{"".join(line1_parts)}\n'
        f'{pad3}{"".join(match_parts)}\n'
        f'{pad2}{"".join(line2_parts)}'
        f'</div>'
    )
    return html


# ─────────────────────────────────────────────
# Sidebar — inputs
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 Parameters")
    st.markdown("---")

    seq1_input = st.text_input(
        "Sequence 1",
        value="ACGTACGT",
        help="Enter the first nucleotide or amino-acid sequence.",
    ).upper().strip()

    seq2_input = st.text_input(
        "Sequence 2",
        value="AGTACGTA",
        help="Enter the second sequence to align against Sequence 1.",
    ).upper().strip()

    st.markdown("---")

    alignment_type = st.radio(
        "Alignment Type",
        options=["Global (Needleman–Wunsch)", "Local (Smith–Waterman)"],
        index=0,
        help=(
            "Global: aligns the full length of both sequences.\n"
            "Local:  finds the highest-scoring sub-sequence alignment."
        ),
    )

    st.markdown("---")
    st.markdown("**Scoring System**")

    match_score = st.number_input(
        "Match score", value=2, step=1,
        help="Reward given when two characters in the same column are identical.",
    )
    mismatch_penalty = st.number_input(
        "Mismatch penalty", value=-1, step=1,
        help="Penalty applied when two characters in the same column differ.",
    )
    gap_penalty = st.number_input(
        "Gap penalty", value=-2, step=1,
        help="Penalty applied for every gap character '-' introduced.",
    )

    st.markdown("---")
    run_btn = st.button("▶ Run Alignment", use_container_width=True)


# ─────────────────────────────────────────────
# Main area — header
# ─────────────────────────────────────────────
st.markdown("# 🧬 Sequence Alignment Tool")
st.markdown(
    "Educational implementation of **Needleman–Wunsch** (global) and "
    "**Smith–Waterman** (local) alignment algorithms — built from scratch in Python."
)
st.markdown("---")


# ─────────────────────────────────────────────
# Input validation helper
# ─────────────────────────────────────────────
VALID_CHARS = set("ACGTURYKMSWBDHVN-")   # IUPAC nucleotide + amino-acid common chars

def validate_inputs(s1, s2):
    errors = []
    if not s1:
        errors.append("⚠️ Sequence 1 is empty.")
    if not s2:
        errors.append("⚠️ Sequence 2 is empty.")
    if s1 and len(s1) > 200:
        errors.append("⚠️ Sequence 1 is too long (max 200 characters for display).")
    if s2 and len(s2) > 200:
        errors.append("⚠️ Sequence 2 is too long (max 200 characters for display).")
    # Allow any alphanumeric character — sequences can be DNA, RNA, or protein
    if s1 and not all(c.isalpha() or c == '-' for c in s1):
        errors.append("⚠️ Sequence 1 contains invalid characters (letters only).")
    if s2 and not all(c.isalpha() or c == '-' for c in s2):
        errors.append("⚠️ Sequence 2 contains invalid characters (letters only).")
    return errors


# ─────────────────────────────────────────────
# Run alignment on button click
# ─────────────────────────────────────────────
if run_btn:
    errors = validate_inputs(seq1_input, seq2_input)

    if errors:
        for e in errors:
            st.error(e)
    else:
        with st.spinner("Computing alignment…"):

            # ── Choose algorithm ────────────────────────────────────────────
            if "Global" in alignment_type:
                matrix, a1, a2, score, df = needleman_wunsch(
                    seq1_input, seq2_input,
                    int(match_score), int(mismatch_penalty), int(gap_penalty),
                )
            else:
                matrix, a1, a2, score, df = smith_waterman(
                    seq1_input, seq2_input,
                    int(match_score), int(mismatch_penalty), int(gap_penalty),
                )

            # ── Save to DB ──────────────────────────────────────────────────
            save_alignment(
                seq1_input, seq2_input, alignment_type,
                int(match_score), int(mismatch_penalty), int(gap_penalty),
                int(score), a1, a2,
            )

        # ── Display result ──────────────────────────────────────────────────
        st.success(f"Alignment complete — **{alignment_type}**")

        col_score, col_info = st.columns([1, 3])
        with col_score:
            st.markdown(
                f'<div class="result-card">'
                f'<div style="color:#8b949e;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.08em;">Final Score</div>'
                f'<div class="score-badge">{score}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with col_info:
            st.markdown(
                f'<div class="result-card">'
                f'<div style="color:#8b949e;font-size:0.78rem;text-transform:uppercase;letter-spacing:0.08em;">Scoring Parameters</div>'
                f'<div style="font-family:\'Space Mono\',monospace;margin-top:0.4rem;">'
                f'Match <b style="color:#3fb950">+{match_score}</b> &nbsp;|&nbsp; '
                f'Mismatch <b style="color:#d29922">{mismatch_penalty}</b> &nbsp;|&nbsp; '
                f'Gap <b style="color:#f85149">{gap_penalty}</b>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("### Aligned Sequences")
        st.markdown(render_alignment_html(a1, a2), unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.78rem;color:#8b949e;margin-top:0.4rem;">'
            '<span style="color:#3fb950">█</span> match &nbsp;'
            '<span style="color:#d29922">█</span> mismatch &nbsp;'
            '<span style="color:#f85149">█</span> gap'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("### Scoring Matrix")
        st.caption(
            "Each cell shows the optimal alignment score for the prefix ending at that position. "
            "Rows = Sequence 1, Columns = Sequence 2."
        )
        st.dataframe(df, use_container_width=True)

        # ── Quick stats ─────────────────────────────────────────────────────
        matches    = sum(1 for c1, c2 in zip(a1, a2) if c1 == c2 and c1 != '-')
        mismatches = sum(1 for c1, c2 in zip(a1, a2) if c1 != c2 and c1 != '-' and c2 != '-')
        gaps       = a1.count('-') + a2.count('-')
        length     = len(a1)
        identity   = (matches / length * 100) if length else 0

        st.markdown("---")
        st.markdown("### Alignment Statistics")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Length",     length)
        c2.metric("Matches",    matches)
        c3.metric("Mismatches", mismatches)
        c4.metric("Gaps",       gaps)
        c5.metric("Identity",   f"{identity:.1f}%")


# ─────────────────────────────────────────────
# Alignment History section
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📋 Alignment History")

history_df = fetch_history()

if history_df.empty:
    st.info("No alignments have been run yet. Use the sidebar to run your first alignment!")
else:
    # ── Summary table ────────────────────────────────────────────────────────
    display_cols = [
        "id", "timestamp", "alignment_type",
        "sequence1", "sequence2",
        "match_score", "mismatch_score", "gap_penalty", "final_score",
    ]
    st.dataframe(
        history_df[display_cols].rename(columns={
            "id":             "ID",
            "timestamp":      "Timestamp",
            "alignment_type": "Type",
            "sequence1":      "Seq 1",
            "sequence2":      "Seq 2",
            "match_score":    "Match",
            "mismatch_score": "Mismatch",
            "gap_penalty":    "Gap",
            "final_score":    "Score",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # ── Expandable detail rows ───────────────────────────────────────────────
    st.markdown("#### Expand a past result")
    row_id = st.selectbox(
        "Select alignment ID to inspect",
        options=history_df["id"].tolist(),
        format_func=lambda x: f"ID {x}  —  {history_df.loc[history_df['id']==x, 'timestamp'].values[0]}",
    )

    if row_id:
        row = history_df[history_df["id"] == row_id].iloc[0]
        with st.expander(f"Alignment #{row_id} details", expanded=True):
            st.markdown(f"**Type:** {row['alignment_type']}")
            st.markdown(f"**Score:** `{row['final_score']}`")
            st.markdown(f"**Parameters:** Match `{row['match_score']}` | Mismatch `{row['mismatch_score']}` | Gap `{row['gap_penalty']}`")
            st.markdown("**Aligned Sequences:**")
            st.markdown(render_alignment_html(row["aligned_seq1"], row["aligned_seq2"]), unsafe_allow_html=True)

    # ── Clear history ────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("🗑️ Clear History", type="secondary"):
        clear_history()
        st.warning("History cleared. Refresh the page to see changes.")


# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#8b949e;font-size:0.78rem;">'
    'Built with Python · Streamlit · SQLite &nbsp;|&nbsp; '
    'Needleman–Wunsch &amp; Smith–Waterman implemented from scratch'
    '</div>',
    unsafe_allow_html=True,
)
