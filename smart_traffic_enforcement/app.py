# app.py
# ============================================================
#  Smart Traffic Enforcement System — Streamlit Dashboard
#  Run:  streamlit run app.py
# ============================================================
import sys
import time
import tempfile
from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
import streamlit as st
import pandas as pd
from PIL import Image
from fpdf import FPDF
from loguru import logger

# Make project root importable
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import (
    FRAME_DISPLAY_WIDTH, SPEED_LIMIT_KMH, FPS_ASSUMED,
    DB_PATH, REPORTS_DIR, NIGHT_MODE_AUTO,
)
from src.database_manager import DatabaseManager
from src.inference_engine import InferenceEngine

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title  = "Smart Traffic Enforcement",
    page_icon   = "🚦",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
    code, .mono { font-family: 'JetBrains Mono', monospace; }

    .main { background: #0a0e1a; color: #e2e8f0; }

    .metric-card {
        background: linear-gradient(135deg, #1a2035 0%, #111827 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 0.8rem;
    }
    .metric-value { font-size: 2rem; font-weight: 800; color: #f59e0b; }
    .metric-label { font-size: 0.75rem; color: #94a3b8; letter-spacing: 0.1em; text-transform: uppercase; }

    .violation-tag {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 99px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.05em;
    }
    .vio-speed  { background: #7f1d1d; color: #fca5a5; }
    .vio-sb     { background: #1e3a5f; color: #93c5fd; }
    .vio-both   { background: #4a1d96; color: #c4b5fd; }
    .vio-ok     { background: #14532d; color: #86efac; }

    div[data-testid="stMetricValue"] { color: #f59e0b !important; font-size: 1.8rem !important; }
    .stButton > button {
        background: linear-gradient(90deg, #f59e0b, #d97706);
        color: #0a0e1a;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.4rem;
    }
    .stButton > button:hover { opacity: 0.9; }

    .live-badge {
        display: inline-block;
        background: #dc2626;
        color: white;
        padding: 2px 10px;
        border-radius: 99px;
        font-size: 0.7rem;
        font-weight: 700;
        animation: pulse 1.4s infinite;
        margin-left: 8px;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.55; }
    }

    .stAlert > div { background-color: #1a2035; border: 1px solid #2d3748; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #1a2035;
        border: 1px solid #2d3748;
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: #0a0e1a !important;
        border-bottom: 2px solid #f59e0b !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────
def _init_state():
    defaults = {
        "engine"      : None,
        "db"          : None,
        "cap"         : None,
        "running"     : False,
        "violations"  : [],
        "frame_count" : 0,
        "source_type" : "webcam",
        "last_error"  : None,
        "fps_actual"  : 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Database (singleton) ──────────────────────────────────────
@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager(DB_PATH)

db = get_db()


# ── Helpers ───────────────────────────────────────────────────

def start_engine(source):
    # Stop existing engine if running
    if st.session_state.engine is not None:
        stop_engine()

    try:
        engine = InferenceEngine(db)
        engine.start()
        st.session_state.engine = engine

        cap_src = 0 if source == "webcam" else source
        cap = cv2.VideoCapture(cap_src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

        if not cap.isOpened():
            st.session_state.last_error = f"Failed to open video source: {cap_src}"
            logger.error(st.session_state.last_error)
            st.session_state.running = False
            return False

        st.session_state.cap     = cap
        st.session_state.running = True
        st.session_state.frame_count = 0
        st.session_state.last_error = None
        logger.info(f"Stream started: {cap_src}")
        return True
    except Exception as e:
        st.session_state.last_error = f"Engine start failed: {e}"
        logger.error(st.session_state.last_error)
        st.session_state.running = False
        return False


def stop_engine():
    if st.session_state.engine:
        st.session_state.engine.stop()
        st.session_state.engine = None
    if st.session_state.cap:
        st.session_state.cap.release()
        st.session_state.cap = None
    st.session_state.running = False


def generate_pdf_report(df: pd.DataFrame) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Smart Traffic Enforcement - Violation Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
    pdf.ln(4)

    cols = ["violation_id", "vehicle_type", "plate_text",
            "speed_kmh", "seatbelt_status", "timestamp"]
    col_w = [38, 24, 28, 20, 24, 38]

    pdf.set_fill_color(30, 30, 30)
    pdf.set_text_color(240, 160, 0)
    pdf.set_font("Helvetica", "B", 8)
    for col, w in zip(cols, col_w):
        pdf.cell(w, 7, col.replace("_", " ").upper(), border=1, fill=True)
    pdf.ln()

    pdf.set_text_color(20, 20, 20)
    pdf.set_font("Helvetica", "", 7.5)
    for _, row in df[cols].iterrows():
        pdf.set_fill_color(245, 245, 245)
        for col, w in zip(cols, col_w):
            pdf.cell(w, 6, str(row[col])[:24], border=1)
        pdf.ln()

    return pdf.output()   # returns bytes in fpdf2


def badge(speed, seatbelt):
    is_speed = speed > SPEED_LIMIT_KMH
    is_sb    = seatbelt == "Not Worn"
    if is_speed and is_sb:
        return '<span class="violation-tag vio-both">⚡ SPEED + SEATBELT</span>'
    elif is_speed:
        return '<span class="violation-tag vio-speed">⚡ OVERSPEED</span>'
    elif is_sb:
        return '<span class="violation-tag vio-sb">🔒 NO SEATBELT</span>'
    return '<span class="violation-tag vio-ok">✔ COMPLIANT</span>'


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚦 Traffic Control")
    st.divider()

    # Source selector
    src_option = st.radio(
        "Video Source",
        ["Webcam (0)", "RTSP / File Path"],
        index=0,
    )
    custom_src = ""
    if src_option == "RTSP / File Path":
        custom_src = st.text_input("Enter URL or path", placeholder="rtsp://... or /path/to/video.mp4")

    uploaded_file = st.file_uploader("— or upload a video file —", type=["mp4","avi","mov"])

    col1, col2 = st.columns(2)
    with col1:
        start_btn = st.button("▶ Start", use_container_width=True)
    with col2:
        stop_btn  = st.button("⏹ Stop",  use_container_width=True)

    st.divider()

    # Stats
    stats = db.get_stats()
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Violations</div>
        <div class="metric-value">{stats.get('total', 0)}</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Avg Speed (km/h)</div>
        <div class="metric-value">{stats.get('avg_speed', '—')}</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">No Seatbelt</div>
        <div class="metric-value">{stats.get('no_seatbelt', 0)}</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Overspeeding</div>
        <div class="metric-value">{stats.get('overspeeding', 0)}</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Export buttons
    df_all = db.fetch_all()
    if not df_all.empty:
        csv_bytes = df_all.to_csv(index=False).encode()
        st.download_button(
            "⬇ Download CSV",
            data=csv_bytes,
            file_name=f"violations_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        pdf_bytes = generate_pdf_report(df_all)
        st.download_button(
            "⬇ Download PDF Report",
            data=bytes(pdf_bytes),
            file_name=f"report_{time.strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.caption("No data to export yet.")

    st.divider()

    # Database health
    if st.button("🔍 Check DB Integrity", use_container_width=True):
        if db.check_integrity():
            st.success("Database integrity: OK")
        else:
            st.error("Database integrity check FAILED")


# ── Start / Stop logic ────────────────────────────────────────
if start_btn:
    if uploaded_file:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(uploaded_file.read())
        tmp.flush()
        start_engine(tmp.name)
    elif custom_src:
        start_engine(custom_src)
    else:
        start_engine("webcam")

if stop_btn:
    stop_engine()


# ── Main layout ───────────────────────────────────────────────
st.markdown(
    '<h1 style="color:#f59e0b;font-family:Syne,sans-serif;font-weight:800;">'
    '🚦 Smart Traffic Enforcement System'
    '</h1>',
    unsafe_allow_html=True
)

# Error display
if st.session_state.last_error:
    st.error(st.session_state.last_error)

tabs = st.tabs(["📹 Live Feed", "📋 Challan Log", "📊 Analytics"])

# ──────────────── TAB 1 — Live Feed ──────────────────────────
with tabs[0]:
    live_col, info_col = st.columns([3, 1])

    with live_col:
        live_label = st.empty()
        frame_placeholder = st.empty()

    with info_col:
        st.markdown("### Recent Events")
        event_box = st.empty()
        night_mode_indicator = st.empty()
        stats_box = st.empty()

    if st.session_state.running:
        live_label.markdown(
            '**LIVE** <span class="live-badge">●</span>', unsafe_allow_html=True
        )

        engine: InferenceEngine = st.session_state.engine
        cap: cv2.VideoCapture = st.session_state.cap
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS_ASSUMED

        # Stream loop (runs until stopped or end of video)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        recent_events = []
        last_frame_time = time.time()
        frame_times = []

        while st.session_state.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.warning("Stream ended or cannot read frame.")
                stop_engine()
                break

            engine.push_frame(frame, fps)

            result = engine.get_result(timeout=0.08)
            if result is not None:
                annotated, events = result
                st.session_state.frame_count += 1

                # Calculate actual FPS
                now = time.time()
                frame_times.append(now)
                frame_times = [t for t in frame_times if now - t < 1.0]  # Keep last second
                st.session_state.fps_actual = len(frame_times)

                # Display frame
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                w = FRAME_DISPLAY_WIDTH
                h = int(rgb.shape[0] * w / rgb.shape[1])
                rgb = cv2.resize(rgb, (w, h))
                frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

                # Update events
                for ev in events:
                    recent_events.insert(0, ev)
                recent_events = recent_events[:12]

                event_html = ""
                for ev in recent_events:
                    b = badge(ev["speed"], ev["seatbelt"])
                    event_html += (
                        f'<div style="border-bottom:1px solid #2d3748;padding:6px 0;">'
                        f'<div style="font-size:0.75rem;color:#94a3b8;">{ev["violation_id"]}</div>'
                        f'<div style="font-weight:700;font-size:0.9rem;">{ev["plate"]}</div>'
                        f'<div style="font-size:0.8rem;">{ev["speed"]:.0f} km/h | SB: {ev["seatbelt"]}</div>'
                        f'{b}'
                        f'</div>'
                    )
                event_box.markdown(event_html, unsafe_allow_html=True)

                # Night mode indicator
                stats = engine.get_stats()
                is_night = NIGHT_MODE_AUTO and stats.get("frames_processed", 0) > 0
                night_html = f'<span style="color:#f59e0b;">{"🌙 Night Mode" if is_night else "☀️ Day Mode"}</span>'
                night_mode_indicator.markdown(f"**Mode:** {night_html}", unsafe_allow_html=True)

                # Engine stats
                stats_html = f"""
                <div style="font-size:0.8rem;color:#94a3b8;">
                    Frames: {stats.get('frames_processed', 0)} |
                    FPS: {st.session_state.fps_actual:.1f} |
                    LPR: {stats.get('lpr_calls', 0)} |
                    SB: {stats.get('seatbelt_calls', 0)} |
                    Errors: {stats.get('errors', 0)}
                </div>
                """
                stats_box.markdown(stats_html, unsafe_allow_html=True)

    else:
        frame_placeholder.markdown(
            """
            <div style="background:#111827;border-radius:12px;padding:4rem;text-align:center;">
                <div style="font-size:4rem;">📷</div>
                <div style="color:#94a3b8;margin-top:1rem;">
                    Select a source and click <strong>▶ Start</strong> to begin
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ──────────────── TAB 2 — Challan Log ────────────────────────
with tabs[1]:
    st.markdown("### Challan Log")

    col_refresh, col_filter1, col_filter2, col_filter3 = st.columns([1, 2, 2, 2])
    with col_refresh:
        refresh = st.button("🔄 Refresh", use_container_width=True)
    with col_filter1:
        plate_filter = st.text_input("🔍 Filter by Plate", placeholder="e.g., ABC123")
    with col_filter2:
        type_filter = st.selectbox("🚗 Vehicle Type", ["All", "car", "motorcycle", "bus", "truck"])
    with col_filter3:
        violation_filter = st.selectbox("⚠️ Violation Type", ["All", "Speeding", "No Seatbelt", "Both"])

    df_log = db.fetch_all()

    # Apply filters
    if not df_log.empty:
        if plate_filter:
            df_log = df_log[df_log["plate_text"].str.contains(plate_filter, case=False, na=False)]
        if type_filter != "All":
            df_log = df_log[df_log["vehicle_type"] == type_filter]
        if violation_filter == "Speeding":
            df_log = df_log[df_log["speed_kmh"] > SPEED_LIMIT_KMH]
        elif violation_filter == "No Seatbelt":
            df_log = df_log[df_log["seatbelt_status"] == "Not Worn"]
        elif violation_filter == "Both":
            df_log = df_log[(df_log["speed_kmh"] > SPEED_LIMIT_KMH) & (df_log["seatbelt_status"] == "Not Worn")]
        df_log = df_log.head(100)

    if df_log.empty:
        st.info("No violations recorded yet.")
    else:
        # Colour-coded table
        def highlight_row(row):
            speed_vio = row.get("speed_kmh", 0) > SPEED_LIMIT_KMH
            sb_vio    = row.get("seatbelt_status") == "Not Worn"
            if speed_vio and sb_vio:
                return ["background-color: #3b0764"] * len(row)
            elif speed_vio:
                return ["background-color: #450a0a"] * len(row)
            elif sb_vio:
                return ["background-color: #0c1a3b"] * len(row)
            return [""] * len(row)

        styled = df_log.style.apply(highlight_row, axis=1)
        st.dataframe(styled, use_container_width=True, height=500)

        st.caption(f"Showing {len(df_log)} violations")

# ──────────────── TAB 3 — Analytics ──────────────────────────
with tabs[2]:
    st.markdown("### Analytics Dashboard")
    df_analytics = db.fetch_all()

    if df_analytics.empty:
        st.info("No data available yet.")
    else:
        col_a, col_b, col_c, col_d = st.columns(4)
        s = db.get_stats()
        col_a.metric("Total Violations",  s.get("total", 0))
        col_b.metric("Avg Speed (km/h)",  s.get("avg_speed", "—"))
        col_c.metric("Max Speed (km/h)",  s.get("max_speed", "—"))
        col_d.metric("No-Seatbelt Cases", s.get("no_seatbelt", 0))

        st.divider()

        col_e, col_f = st.columns(2)

        with col_e:
            st.markdown("**Violations Over Time**")
            df_analytics["date"] = pd.to_datetime(df_analytics["timestamp"]).dt.date
            timeline = df_analytics.groupby("date").size().reset_index(name="count")
            st.bar_chart(timeline.set_index("date"))

        with col_f:
            st.markdown("**Vehicle Type Breakdown**")
            vtype = df_analytics["vehicle_type"].value_counts()
            st.bar_chart(vtype)

        st.markdown("**Speed Distribution**")
        speed_data = df_analytics[["speed_kmh"]].rename(columns={"speed_kmh": "Speed (km/h)"})
        st.bar_chart(speed_data["Speed (km/h)"].value_counts().sort_index())

        st.divider()

        # Additional analytics
        col_g, col_h = st.columns(2)

        with col_g:
            st.markdown("**Violation Types**")
            speeding = len(df_analytics[df_analytics["speed_kmh"] > SPEED_LIMIT_KMH])
            no_sb = len(df_analytics[df_analytics["seatbelt_status"] == "Not Worn"])
            both = len(df_analytics[(df_analytics["speed_kmh"] > SPEED_LIMIT_KMH) &
                                     (df_analytics["seatbelt_status"] == "Not Worn")])
            compliant = len(df_analytics) - speeding - no_sb + both

            vio_types = pd.DataFrame({
                "Type": ["Speeding Only", "No Seatbelt Only", "Both", "Compliant"],
                "Count": [speeding - both, no_sb - both, both, compliant]
            }).set_index("Type")
            st.bar_chart(vio_types)

        with col_h:
            st.markdown("**Confidence Distribution**")
            conf_data = df_analytics[["confidence"]].rename(columns={"confidence": "Confidence"})
            st.bar_chart(conf_data["Confidence"].value_counts(bins=10).sort_index())

        st.markdown("**Top Violating Plates**")
        top_plates = df_analytics["plate_text"].value_counts().head(10)
        st.dataframe(top_plates.reset_index().rename(columns={"index": "Plate", "plate_text": "Violations"}))
