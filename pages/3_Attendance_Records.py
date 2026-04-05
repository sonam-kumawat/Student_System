"""
3_Attendance_Records.py — Browse, filter, and export the attendance CSV.

Features
--------
• Full sortable table (Name, Date, Time, Behaviour)
• Date range filter
• Behaviour filter (multi-select)
• Colour-coded Behaviour column
• CSV download button
• Per-student summary table
"""

import sys
import os
from datetime import date, timedelta

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.attendance_module import load_attendance
from core.config import ATTENDANCE_CSV

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Attendance Records | AI Attendance",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #08081a; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f2e 0%, #1a1840 100%);
        border-right: 1px solid #2a2a5a;
    }
    [data-testid="stSidebar"] * { color: #c8c8ff !important; }
    h1,h2,h3 { color: #e8e8ff !important; }
    p, li, label { color: #a0a0c8; }

    .dataframe { background: #12123a !important; color: #e8e8ff !important; }
    thead th   { background: #1e1e50 !important; color: #a78bfa !important; }
    tbody tr:nth-child(even) { background: #0e0e2a !important; }

    [data-testid="metric-container"] {
        background: #12123a; border: 1px solid #2e2e7a;
        border-radius: 12px; padding: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style="font-size:2rem; font-weight:700;
               background:linear-gradient(90deg,#60a5fa,#34d399);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
        📋 Attendance Records
    </h1>
    <p style="color:#7878a8; margin-top:-0.5rem;">
        Filter, browse, and download the full attendance log
    </p>
    """,
    unsafe_allow_html=True,
)

# ─── Load data ───────────────────────────────────────────────────────────────
df = load_attendance()

if df.empty:
    st.info(
        "📭 No attendance records yet. "
        "Start a **Live Attendance** session to generate data."
    )
    st.stop()

# Ensure Date column is proper type for filtering
df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date

# ─── Sidebar filters ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 Filters")

    min_date = df["Date"].min() if not df.empty else date.today()
    max_date = df["Date"].max() if not df.empty else date.today()

    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="date_filter",
    )

    all_behaviours = sorted(df["Behaviour"].dropna().unique().tolist())
    selected_behs = st.multiselect(
        "Behaviour",
        options=all_behaviours,
        default=all_behaviours,
        key="beh_filter",
    )

    all_names = sorted(df["Name"].dropna().unique().tolist())
    selected_names = st.multiselect(
        "Students",
        options=all_names,
        default=all_names,
        key="name_filter",
    )

# ─── Apply filters ────────────────────────────────────────────────────────────
filtered = df.copy()

# Date range
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_d, end_d = date_range
    filtered = filtered[(filtered["Date"] >= start_d) & (filtered["Date"] <= end_d)]

# Behaviour
if selected_behs:
    filtered = filtered[filtered["Behaviour"].isin(selected_behs)]

# Students
if selected_names:
    filtered = filtered[filtered["Name"].isin(selected_names)]

# ─── Summary metrics ──────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("📝 Total Records",    len(filtered))
m2.metric("👥 Unique Students",  filtered["Name"].nunique())
att_pct = (
    round((filtered["Behaviour"] == "Attentive").sum() / len(filtered) * 100, 1)
    if len(filtered) > 0 else 0.0
)
m3.metric("✅ Attentiveness",    f"{att_pct}%")
m4.metric("🚫 Phone Violations",
          int((filtered["Behaviour"] == "Using Phone").sum()))

st.markdown("---")

# ─── Colour-coded table ───────────────────────────────────────────────────────
def colour_behaviour(val: str) -> str:
    colours = {
        "Attentive":   "background-color:#0a2e18; color:#4ade80;",
        "Distracted":  "background-color:#2e1e00; color:#fbbf24;",
        "Using Phone": "background-color:#2e0a0a; color:#f87171;",
    }
    return colours.get(val, "")


display_df = filtered.copy()
display_df["Date"] = display_df["Date"].astype(str)

styled = (
    display_df
    .sort_values("Time", ascending=False)
    .reset_index(drop=True)
    .style
    .applymap(colour_behaviour, subset=["Behaviour"])
    .set_properties(**{
        "background-color": "#12123a",
        "color":            "#e8e8ff",
        "border-color":     "#2e2e7a",
    })
)

st.dataframe(styled, use_container_width=True, height=420)

# ─── Download ─────────────────────────────────────────────────────────────────
csv_bytes = filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️  Download CSV",
    data=csv_bytes,
    file_name=f"attendance_{date.today().isoformat()}.csv",
    mime="text/csv",
)

# ─── Per-student summary table ────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 👥 Per-Student Summary")

pivot = (
    filtered.groupby("Name")["Behaviour"]
    .value_counts()
    .unstack(fill_value=0)
    .reset_index()
)

# Ensure all columns exist even if no row has that behaviour
for col in ["Attentive", "Distracted", "Using Phone"]:
    if col not in pivot.columns:
        pivot[col] = 0

pivot["Total"] = pivot[["Attentive", "Distracted", "Using Phone"]].sum(axis=1)
pivot["Attentiveness %"] = (
    (pivot["Attentive"] / pivot["Total"].replace(0, 1)) * 100
).round(1)

st.dataframe(
    pivot[["Name", "Attentive", "Distracted", "Using Phone", "Total", "Attentiveness %"]],
    use_container_width=True,
)
