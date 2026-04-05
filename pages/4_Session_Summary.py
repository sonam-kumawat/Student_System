"""
4_Session_Summary.py — Charts, statistics, and violation gallery.

Sections
--------
• Today's key metrics (cards)
• Behaviour distribution — pie chart
• Per-student behaviour breakdown — bar chart
• Violations gallery — thumbnails of phone-usage screenshots
"""

import sys
import os
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.attendance_module import generate_session_summary, load_attendance
from core.config import VIOLATIONS_DIR

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Session Summary | AI Attendance",
    page_icon="📊",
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
    p, li { color: #a0a0c8; }

    [data-testid="metric-container"] {
        background: #12123a; border: 1px solid #2e2e7a;
        border-radius: 12px; padding: 1rem;
    }

    .violation-card {
        background: #1a0a0a; border: 1px solid #4a1a1a;
        border-radius: 12px; padding: 0.7rem; text-align: center;
        font-size: 0.78rem; color: #f87171;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style="font-size:2rem; font-weight:700;
               background:linear-gradient(90deg,#34d399,#60a5fa);
               -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
        📊 Session Summary
    </h1>
    <p style="color:#7878a8; margin-top:-0.5rem;">
        Today's attendance statistics, behaviour charts, and violation log
    </p>
    """,
    unsafe_allow_html=True,
)

# ─── Date selector (sidebar) ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📅 Select Date")
    selected_date = st.date_input("Date", value=date.today(), key="summary_date")
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "This page summarises the attendance session for the selected date. "
        "Switch to **📋 Attendance Records** for full filtering."
    )

# ─── Load + filter data ──────────────────────────────────────────────────────
df_all = load_attendance()

if df_all.empty:
    st.info("📭 No attendance data yet. Run a Live Attendance session first.")
    st.stop()

df_all["Date"] = pd.to_datetime(df_all["Date"], errors="coerce").dt.date
df = df_all[df_all["Date"] == selected_date].copy()

date_label = selected_date.strftime("%A, %d %B %Y")
st.markdown(f"**Showing data for:** `{date_label}`")

if df.empty:
    st.warning(f"No attendance records found for {date_label}.")
    st.stop()

# ─── Key metrics ─────────────────────────────────────────────────────────────
total       = len(df)
attentive   = int((df["Behaviour"] == "Attentive").sum())
distracted  = int((df["Behaviour"] == "Distracted").sum())
using_phone = int((df["Behaviour"] == "Using Phone").sum())
att_pct     = round((attentive / total) * 100.0, 1) if total > 0 else 0.0

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("👥 Total Students",    total)
m2.metric("✅ Attentive",          attentive)
m3.metric("⚠️ Distracted",         distracted)
m4.metric("🚫 Using Phone",        using_phone)
m5.metric("📈 Attentiveness",      f"{att_pct}%",
          delta=f"{'↑' if att_pct >= 70 else '↓'} {'Good' if att_pct >= 70 else 'Needs attention'}")

st.markdown("---")

# ─── Charts ───────────────────────────────────────────────────────────────────
chart_col1, chart_col2 = st.columns([1, 2], gap="large")

# ── Pie chart: overall behaviour distribution ─────────────────────────────────
with chart_col1:
    st.markdown("#### 🥧 Behaviour Distribution")

    pie_data = df["Behaviour"].value_counts().reset_index()
    pie_data.columns = ["Behaviour", "Count"]

    colour_map = {
        "Attentive":   "#4ade80",
        "Distracted":  "#fbbf24",
        "Using Phone": "#f87171",
    }

    fig_pie = px.pie(
        pie_data,
        names="Behaviour",
        values="Count",
        color="Behaviour",
        color_discrete_map=colour_map,
        hole=0.45,
    )
    fig_pie.update_traces(
        textfont_size=13,
        marker=dict(line=dict(color="#08081a", width=2)),
    )
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font=dict(color="#c8c8ff"),
        legend=dict(font=dict(color="#a0a0c8")),
        margin=dict(l=0, r=0, t=20, b=0),
        height=320,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

# ── Bar chart: per-student behaviour ─────────────────────────────────────────
with chart_col2:
    st.markdown("#### 📊 Per-Student Breakdown")

    pivot = (
        df.groupby(["Name", "Behaviour"])
        .size()
        .reset_index(name="Count")
    )

    fig_bar = px.bar(
        pivot,
        x="Name",
        y="Count",
        color="Behaviour",
        barmode="group",
        color_discrete_map=colour_map,
        text_auto=True,
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font=dict(color="#c8c8ff"),
        xaxis=dict(tickfont=dict(color="#a0a0c8"), gridcolor="#1e1e50"),
        yaxis=dict(tickfont=dict(color="#a0a0c8"), gridcolor="#1e1e50"),
        legend=dict(font=dict(color="#a0a0c8")),
        margin=dict(l=0, r=0, t=20, b=0),
        height=320,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ─── Attentiveness trend (if multiple dates exist) ────────────────────────────
if df_all["Date"].nunique() > 1:
    st.markdown("---")
    st.markdown("#### 📈 Attentiveness Trend (All Days)")

    trend = (
        df_all.groupby("Date")["Behaviour"]
        .apply(lambda x: round((x == "Attentive").sum() / len(x) * 100, 1))
        .reset_index(name="Attentiveness %")
    )
    trend["Date"] = trend["Date"].astype(str)

    fig_line = px.line(
        trend, x="Date", y="Attentiveness %",
        markers=True,
        color_discrete_sequence=["#818cf8"],
    )
    fig_line.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font=dict(color="#c8c8ff"),
        xaxis=dict(tickfont=dict(color="#a0a0c8"), gridcolor="#1e1e50"),
        yaxis=dict(tickfont=dict(color="#a0a0c8"), gridcolor="#1e1e50", range=[0, 105]),
        margin=dict(l=0, r=0, t=20, b=0),
        height=260,
    )
    st.plotly_chart(fig_line, use_container_width=True)

# ─── Violations gallery ───────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 🚫 Phone Usage Violations Gallery")

os.makedirs(VIOLATIONS_DIR, exist_ok=True)
violation_files = sorted(
    [f for f in os.listdir(VIOLATIONS_DIR) if f.endswith(".jpg")],
    reverse=True,   # newest first
)

if not violation_files:
    st.info("✅ No violations recorded. Great class!")
else:
    st.caption(f"{len(violation_files)} violation screenshot(s) saved in `{VIOLATIONS_DIR}/`")

    # Show up to 12 screenshots in a grid
    display_files = violation_files[:12]
    cols = st.columns(4)

    for i, fname in enumerate(display_files):
        # Parse name + timestamp from filename: "Alice_20260405_112345.jpg"
        parts = fname.replace(".jpg", "").rsplit("_", 2)
        stud_name = parts[0] if len(parts) >= 3 else fname
        ts_str    = f"{parts[1]} {parts[2]}" if len(parts) == 3 else ""

        fpath = os.path.join(VIOLATIONS_DIR, fname)
        with cols[i % 4]:
            st.image(fpath, use_container_width=True)
            st.markdown(
                f"<div class='violation-card'>"
                f"🚫 <strong>{stud_name}</strong><br>"
                f"<span style='color:#a0a0c8; font-size:0.7rem;'>{ts_str}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    if len(violation_files) > 12:
        st.caption(f"…and {len(violation_files) - 12} more in `{VIOLATIONS_DIR}/`.")

# ─── Raw records for this day ─────────────────────────────────────────────────
with st.expander("📄 Raw records for this day"):
    st.dataframe(df.reset_index(drop=True), use_container_width=True)
