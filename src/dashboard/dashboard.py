from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = ROOT / "src"
for import_root in (str(SRC_ROOT), str(ROOT)):
    if import_root not in sys.path:
        sys.path.insert(0, import_root)

from dashboard.utils import data_access as db
from dashboard.utils.reliability import build_reliability

st.set_page_config(page_title="TransReliant | T410", page_icon="🚌", layout="wide", initial_sidebar_state="expanded")

# -----------------------------------------------------------------------------
# Theme and constants
# -----------------------------------------------------------------------------
NAVY = "#101D35"
BLUE = "#2563EB"
MUTED = "#64748B"
LIGHT = "#F4F7FB"
MODEL_VERSION = "T410_HGBR_DELAY_V1"
CALIBRATION_VERSION = "T410_RESIDUAL_V1"
RELIABILITY_VERSION = "T410_historical_reliability_v1"
TRANSFER_STOPS = {
    "12001826": {"name": "MRT Taman Connaught – Pintu A", "walk_min": 2.0},
    "12001852": {"name": "MRT Taman Connaught – Pintu B", "walk_min": 4.0},
}
REFERENCE_METRICS = {
    "one_step": {"mae": 0.8923, "rmse": 1.4846, "r2": 0.8396},
    "recursive": {"mae": 2.1609, "rmse": 3.1153, "bias": -0.4563, "r2": 0.2484,
                  "sequences": 537, "predicted_stops": 9046, "matched_predictions": 6201, "coverage": 68.55},
}

st.markdown(f"""
<style>
  :root {{ --tr-navy:{NAVY}; --tr-blue:{BLUE}; }}
  .stApp {{ background:#F5F7FB; color:#17243A; }}
  [data-testid="stSidebar"] {{ background:{NAVY}; }}
  [data-testid="stSidebar"] * {{ color:#E7EEF9 !important; }}
  [data-testid="stSidebar"] button {{ border-radius:10px !important; min-height:2.65rem; }}
  [data-testid="stSidebar"] button[kind="secondary"] {{ background:#FFFFFF !important; border:1px solid #D7DEE8 !important; color:#17243A !important; }}
  [data-testid="stSidebar"] button[kind="secondary"] p,
  [data-testid="stSidebar"] button[kind="secondary"] span {{ color:#17243A !important; }}
  [data-testid="stSidebar"] button[kind="primary"] {{ background:#315D9B !important; border-color:#315D9B !important; }}
  [data-testid="stSidebar"] button[kind="primary"] p,
  [data-testid="stSidebar"] button[kind="primary"] span {{ color:#FFFFFF !important; }}
  [data-testid="stSidebar"] [data-testid="stExpander"] {{ border:1px solid #344967; border-radius:10px; }}
  .tr-brand {{ font-size:1.12rem; font-weight:800; letter-spacing:.08em; color:{NAVY}; }}
  .tr-subtitle {{ color:#64748B; font-size:.88rem; }}
  .tr-kpi {{ background:#FFFFFF; border:1px solid #E3E9F2; border-radius:13px; padding:14px 16px; min-height:100px; box-shadow:0 1px 2px rgba(16,29,53,.035); }}
  .tr-kpi-label {{ color:#52627A; font-size:.86rem; font-weight:600; margin-bottom:7px; }}
  .tr-kpi-value {{ color:#14233B; font-size:1.72rem; font-weight:750; line-height:1.12; }}
  .tr-kpi-help {{ color:#64748B; font-size:.78rem; line-height:1.35; margin-top:7px; }}
  .tr-section {{ display:flex; align-items:center; gap:.6rem; font-weight:800; color:#14233B; font-size:1.22rem; margin:.45rem 0 .65rem 0; letter-spacing:-.015em; }}
  .tr-section-icon {{ display:inline-flex; align-items:center; justify-content:center; width:1.85rem; height:1.85rem; border-radius:8px; background:#E8F0FC; color:#24569A; font-size:1rem; }}
  .tr-note {{ border-left:3px solid #8EACD8; padding:.55rem .8rem; background:#EDF4FF; color:#34445E; border-radius:0 8px 8px 0; font-size:.88rem; line-height:1.45; }}
  .tr-risk {{ border:1px solid #E5EAF1; border-radius:12px; padding:14px; background:white; }}
  .tr-arrival {{ display:grid; grid-template-columns: 125px minmax(0,1fr) auto; align-items:center; gap:14px; padding:13px 16px; background:#FFFFFF; border:1px solid #E5EAF1; border-radius:11px; margin:7px 0; }}
  .tr-arrival-time {{ color:#14233B; font-size:1rem; font-weight:750; white-space:nowrap; }}
  .tr-arrival-stop {{ color:#26364D; font-size:.94rem; font-weight:700; line-height:1.3; }}
  .tr-arrival-meta {{ color:#64748B; font-size:.78rem; margin-top:4px; }}
  .tr-arrival-delay {{ color:#34445E; background:#F1F5F9; border-radius:7px; padding:6px 9px; font-size:.8rem; font-weight:700; white-space:nowrap; }}
  .tr-connection {{ background:linear-gradient(135deg,#FFFFFF 0%,#F3F7FD 100%); border:1px solid #DCE5F1; border-radius:13px; padding:18px; min-height:155px; }}
  .tr-connection-label {{ color:#64748B; text-transform:uppercase; letter-spacing:.07em; font-size:.7rem; font-weight:800; }}
  .tr-connection-prob {{ color:#14233B; font-size:1.85rem; font-weight:800; line-height:1.15; margin:.45rem 0 .3rem; }}
  .tr-connection-stop {{ color:#14233B; font-size:1rem; font-weight:750; line-height:1.3; }}
  .tr-connection-detail {{ color:#52627A; font-size:.83rem; line-height:1.4; margin-top:5px; }}
  .tr-timeline {{ position:relative; padding-left:18px; }}
  .tr-timeline:before {{ content:""; position:absolute; left:6px; top:12px; bottom:12px; width:2px; background:#D8E3F2; }}
  .tr-timeline-item {{ position:relative; }}
  .tr-timeline-item:before {{ content:""; position:absolute; left:-17px; top:22px; width:10px; height:10px; border-radius:50%; background:#3976C8; border:2px solid #FFFFFF; box-shadow:0 0 0 1px #3976C8; }}
  [data-testid="stVerticalBlockBorderWrapper"] > div {{ padding:16px 18px !important; }}
  [data-testid="stVerticalBlockBorderWrapper"] .stCaption {{ margin-top:2px; margin-bottom:5px; }}
  [data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:16px !important; border-color:#DCE5F1 !important; }}
  .tr-panel-heading {{ display:flex; align-items:center; gap:9px; color:#14233B; font-size:1rem; font-weight:800; margin:2px 0 10px; }}
  .tr-panel-icon {{ display:inline-flex; align-items:center; justify-content:center; width:27px; height:27px; border-radius:8px; background:#EDF3FC; font-size:.9rem; }}
  .tr-live-meta {{ font-size:.72rem !important; font-weight:750 !important; letter-spacing:.045em; color:#64748B !important; }}
  .tr-decision-card {{ box-sizing:border-box; background:#FFFFFF; border:1px solid #DCE5F1; border-radius:12px; padding:17px; min-height:196px; height:196px; box-shadow:0 2px 7px rgba(16,29,53,.035); }}
  .tr-card-primary {{ font-size:1.9rem; }}
  .tr-card-title {{ font-size:.98rem; }}
  .tr-card-sub {{ font-size:.82rem; }}
  .tr-mini-label {{ font-size:.75rem; }}
  .tr-mini-value {{ font-size:1.45rem; }}
  .tr-connection-detail-label {{ font-size:.7rem; }}
  .tr-connection-detail-value {{ font-size:.8rem; }}
    .tr-decision-card {{ box-sizing:border-box; background:#FFFFFF; border:1px solid #DCE5F1; border-radius:14px; padding:18px; min-height:210px; height:210px; box-shadow:0 2px 8px rgba(16,29,53,.045); }}
  .tr-card-kicker {{ color:#64748B; text-transform:uppercase; letter-spacing:.075em; font-size:.76rem; font-weight:800; margin-bottom:10px; }}
  .tr-card-primary {{ color:#14233B; font-size:2rem; font-weight:850; line-height:1.15; margin:.35rem 0; }}
  .tr-card-title {{ color:#14233B; font-size:1.12rem; font-weight:800; line-height:1.35; margin-top:7px; }}
  .tr-card-sub {{ color:#52627A; font-size:.9rem; line-height:1.45; margin-top:7px; }}
  .tr-metric-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:14px 0 10px; }}
  .tr-mini-metric {{ border:1px solid #E4EAF2; background:#F8FAFD; border-radius:10px; padding:11px 12px; }}
  .tr-mini-label {{ color:#64748B; font-size:.8rem; font-weight:700; }}
  .tr-mini-value {{ color:#14233B; font-size:1.65rem; font-weight:850; margin-top:5px; }}
  .tr-inline-meta {{ color:#64748B; font-size:.82rem; line-height:1.5; margin-top:9px; }}
  .tr-forecast-card {{
      min-height:248px !important;
      height:248px !important;
      display:flex;
      flex-direction:column;
      justify-content:center;
      padding:24px 26px !important;
  }}
  .tr-forecast-card .tr-card-kicker {{ font-size:.84rem !important; margin-bottom:14px; }}
  .tr-forecast-card .tr-card-primary {{ font-size:2.55rem !important; line-height:1.12; margin:0 0 8px; }}
  .tr-forecast-card .tr-card-title {{ font-size:1.3rem !important; line-height:1.35; margin-top:3px; }}
  .tr-forecast-card .tr-card-sub {{ font-size:1.02rem !important; margin-top:10px; }}
  .tr-forecast-card .tr-inline-meta {{ font-size:.9rem !important; margin-top:14px; }}
  .tr-forecast-card .tr-card-title,
  .tr-forecast-card .tr-card-sub,
  .tr-forecast-card .tr-inline-meta {{ overflow-wrap:anywhere; }}
  .tr-connection-summary {{ margin-bottom:4px; }}
  .tr-connection-summary {{ min-height:164px !important; height:auto !important; padding:14px !important; }}
  .tr-connection-summary-grid {{ display:grid; grid-template-columns:1fr 1fr 1.55fr; gap:10px; align-items:stretch; height:100%; }}
  .tr-connection-summary .tr-mini-metric {{ display:flex; flex-direction:column; justify-content:center; min-width:0; margin:0; }}
  .tr-connection-sideinfo {{ display:flex; flex-direction:column; justify-content:space-around; gap:7px; padding:2px 4px 2px 12px; border-left:1px solid #E3EAF3; min-width:0; }}
  .tr-connection-sideinfo > div {{ min-width:0; }}
  .tr-sideinfo-label {{ display:block; color:#64748B; font-size:.68rem; font-weight:750; text-transform:uppercase; letter-spacing:.035em; margin-bottom:3px; }}
  .tr-connection-sideinfo strong {{ display:block; color:#26364D; font-size:.78rem; font-weight:700; line-height:1.3; overflow-wrap:anywhere; }}
  @media (max-width: 850px) {{ .tr-connection-summary-grid {{ grid-template-columns:1fr 1fr; }} .tr-connection-sideinfo {{ grid-column:1 / -1; border-left:0; border-top:1px solid #E3EAF3; padding:9px 0 0; }} }}
  .tr-connection-details {{ display:grid; grid-template-columns:1fr 1fr 1.25fr; gap:8px; margin-top:12px; }}
  .tr-connection-detail-cell {{ min-width:0; border-top:1px solid #E5EAF1; padding-top:9px; }}
  .tr-connection-detail-label {{ color:#64748B; font-size:.68rem; font-weight:700; text-transform:uppercase; letter-spacing:.035em; }}
  .tr-connection-detail-value {{ color:#334155; font-size:.78rem; font-weight:650; line-height:1.35; margin-top:4px; overflow-wrap:anywhere; }}
  .tr-timeline {{ display:flex; flex-direction:column; gap:8px; }}
  .tr-timeline-item .tr-arrival {{ box-sizing:border-box; display:grid; grid-template-columns:72px minmax(0,1fr) auto; align-items:center; gap:12px; padding:13px 14px; margin:0; min-height:66px; }}
  .tr-timeline-item .tr-arrival-time {{ font-size:.9rem; white-space:nowrap; }}
  .tr-timeline-item .tr-arrival-stop {{ font-size:.91rem; line-height:1.35; overflow-wrap:anywhere; }}
  .tr-timeline-item .tr-arrival-meta {{ font-size:.76rem; }}
  .tr-timeline-item .tr-arrival-delay {{ font-size:.8rem; padding:6px 9px; }}
  .tr-map-caption {{ display:flex; justify-content:space-between; gap:10px; color:#64748B; font-size:.74rem; margin-top:6px; }}
  @media (max-width: 900px) {{ .tr-decision-card {{ min-height:0; }} .tr-timeline-item .tr-arrival {{ grid-template-columns:1fr auto; }} }}
  .tr-live-meta {{ color:#64748B; font-size:.8rem; }}
  .tr-live-control [data-testid="stSelectbox"] {{ max-width:420px; }}
  div[data-testid="stMetric"] {{ background:white; border:1px solid #E5EAF1; border-radius:12px; padding:11px 13px; }}
  div[data-testid="stMetric"] label {{ font-size:.86rem !important; }}
  div[data-testid="stMetricValue"] {{ font-size:1.55rem !important; }}
  [data-testid="stCaptionContainer"] {{ color:#64748B; font-size:.86rem; line-height:1.5; }}
  .block-container {{ max-width:1840px !important; width:100% !important; padding:3.5rem 2.25rem 2.5rem !important; }}
  [data-testid="stAppViewContainer"] > .main > .block-container {{ max-width:1840px !important; width:100% !important; padding-top:3.5rem !important; }}
  header[data-testid="stHeader"] {{ height:2.5rem; }}
  h1,h2,h3 {{ letter-spacing:-.025em; }}
  .tr-weather-card {{
      min-height:0 !important; height:auto !important; padding:14px 18px !important;
      margin-bottom:18px;
  }}
  .tr-weather-main {{
      display:grid; grid-template-columns:1.2fr 1fr 1fr 1fr;
      gap:18px; align-items:center;
  }}
  .tr-weather-value {{ color:#14233B; font-size:1.25rem; font-weight:800; }}
  .tr-weather-meta {{ color:#243B5A; font-size:.88rem; font-weight:650; }}
  .tr-weather-note {{ color:#64748B; font-size:.75rem; margin-top:8px; }}
  .tr-forecast-compact {{
      min-height:196px !important; height:196px !important; padding:18px !important;
      justify-content:center;
  }}
  .tr-forecast-compact .tr-card-kicker {{ font-size:.76rem !important; margin-bottom:8px; }}
  .tr-forecast-compact .tr-card-primary {{ font-size:2rem !important; margin-bottom:5px; }}
  .tr-forecast-compact .tr-card-title {{ font-size:1.05rem !important; }}
  .tr-forecast-compact .tr-card-sub {{ font-size:.88rem !important; margin-top:7px; }}
  .tr-forecast-compact .tr-inline-meta {{ font-size:.76rem !important; margin-top:9px; }}
  @media (max-width: 800px) {{
      .tr-weather-main {{ grid-template-columns:1fr 1fr; }}
  }}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Reusable display helpers
# -----------------------------------------------------------------------------
def fmt_time(value: object, *, assume_utc: bool = False) -> str:
    """Format timestamps in Malaysia time without shifting already-local values.

    Set assume_utc=True only for database fields explicitly stored as UTC.
    Naive values in local-time columns remain local.
    """
    if value is None or pd.isna(value):
        return "—"
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return "—"
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.tz_convert("Asia/Kuala_Lumpur")
    elif assume_utc:
        ts = ts.tz_localize("UTC").tz_convert("Asia/Kuala_Lumpur")
    return ts.strftime("%d %b %Y, %H:%M:%S")


def fmt_minutes(value: object, digits: int = 1) -> str:
    try:
        return f"{float(value):+.{digits}f} min" if pd.notna(value) else "—"
    except (TypeError, ValueError):
        return "—"


def fmt_percent(value: object, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%" if pd.notna(value) else "—"
    except (TypeError, ValueError):
        return "—"


def kpi(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        f'<div class="tr-kpi"><div class="tr-kpi-label">{label}</div>'
        f'<div class="tr-kpi-value">{value}</div><div class="tr-kpi-help">{help_text}</div></div>',
        unsafe_allow_html=True,
    )


SECTION_ICONS = {
    "Forecasting": "🚌", "T410 route map": "🗺️", "Upcoming bus arrivals": "🕒",
    "At-a-glance forecast": "📍", "MRT connection opportunities": "🚆",
    "Historical Reliability": "📊", "Trip reliability score distribution": "📈",
    "Reliability by weekday and operating period": "🗓️",
    "Stop-level reliability diagnostics": "📍", "Prediction Model Performance": "🎯",
    "One-step final test": "🧪", "Recursive fixed-origin evaluation": "🔁",
    "Actual vs predicted delay": "📉", "Residual distribution": "📐",
    "Error by forecast horizon": "📊", "Transfer-Risk Assessment": "⚠️",
    "Residual distribution by horizon": "📊", "Calibration sample support": "🧩",
    "Stored transfer-risk estimates": "🛡️", "Technical Documentation": "📚",
    "Service notices": "🔔",
}


def section(title: str, caption: str | None = None) -> None:
    icon = SECTION_ICONS.get(title, "•")
    st.markdown(
        f'<div class="tr-section"><span class="tr-section-icon">{icon}</span><span>{title}</span></div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.caption(caption)


def show_empty(message: str, detail: str | None = None) -> None:
    st.info(message)
    if detail:
        st.caption(detail)


def status_badge(state: str) -> str:
    color = {"Operational": "#15803D", "Degraded": "#B45309", "Unavailable": "#B91C1C"}.get(state, MUTED)
    return f'<span style="display:inline-flex;align-items:center;gap:6px;color:{color};font-weight:700;font-size:.82rem">● {state}</span>'


def safe_select_options(frame: pd.DataFrame, col: str) -> list[str]:
    if frame.empty or col not in frame:
        return []
    return sorted(frame[col].dropna().astype(str).unique().tolist())


# -----------------------------------------------------------------------------
# Cached database reads
# -----------------------------------------------------------------------------
# Static GTFS changes infrequently, while evaluation/calibration data is appended
# periodically by the background services. These caches avoid repeating large
# SQLite reads on every Streamlit rerun.
@st.cache_data(ttl=120, show_spinner=False)
def load_trip_history():
    return db.get_trip_history()


@st.cache_data(ttl=3600, show_spinner=False)
def load_static_route_data():
    return db.get_static_route_data()


@st.cache_data(ttl=300, show_spinner=False)
def load_forecast_evaluation():
    return db.get_forecast_evaluation()


@st.cache_data(ttl=300, show_spinner=False)
def load_full_calibration():
    return db.get_calibration()


@st.cache_data(ttl=300, show_spinner=False)
def load_calibration_profiles(profiles):
    return db.get_calibration_for_profiles(profiles)


@st.cache_data(ttl=30, show_spinner=False)
def load_collection_status():
    return db.latest_collection_status()


@st.cache_data(ttl=30, show_spinner=False)
def load_recent_events():
    return db.get_recent_events(100)


@st.cache_data(ttl=30, show_spinner=False)
def load_operational_alerts():
    return db.get_operational_alerts()


@st.cache_data(ttl=30, show_spinner=False)
def load_pipeline_timestamps():
    return db.get_pipeline_timestamps()


# -----------------------------------------------------------------------------
# Header, global view mode, notification centre, status and refresh
# -----------------------------------------------------------------------------
if "show_notifications" not in st.session_state:
    st.session_state.show_notifications = False

status = load_collection_status() if db.db_exists() else {"state": "Unavailable", "detail": "Database missing", "last_update": None}

with st.container():
    h1, h2, h3, h4 = st.columns([4.0, 1.2, 1.1, 1.0])
    with h1:
        st.markdown('<div class="tr-brand">TRANSRELIANT</div><div class="tr-subtitle">T410 feeder bus reliability & transfer-risk decision support</div>', unsafe_allow_html=True)
    with h2:
        st.markdown("<div style='padding-top:8px'>System status</div>" + status_badge(status.get("state", "Unavailable")), unsafe_allow_html=True)
    with h3:
        events_for_badge = load_recent_events() if db.db_exists() else pd.DataFrame()
        operational_alerts = load_operational_alerts() if db.db_exists() else pd.DataFrame()
        recent_alert_count = (int(events_for_badge.severity.isin(["WARNING", "ERROR", "CRITICAL"]).sum()) if not events_for_badge.empty else 0) + len(operational_alerts)
        if st.button(f"🔔 Notices · {recent_alert_count}", use_container_width=True):
            st.session_state.show_notifications = not st.session_state.show_notifications
    with h4:
        if st.button("↻ Refresh", help="Clear cached dashboard reads and reload the current page.", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

if st.session_state.show_notifications:
    with st.container(border=True):
        section("Service notices", "Important updates about data collection and forecast availability.")
        if events_for_badge.empty and operational_alerts.empty and status.get("state") == "Operational":
            show_empty("No recent system or methodology-triggered operational alerts.")
        if not events_for_badge.empty:
            for _, ev in events_for_badge.head(10).iterrows():
                sev = str(ev.severity).upper()
                icon = "🔴" if sev in {"ERROR", "CRITICAL"} else "🟠" if sev == "WARNING" else "🔵"
                st.markdown(f"**{icon} {sev} · {ev.component}** — {ev.message}")
                st.caption(fmt_time(ev.occurred_at_utc, assume_utc=True) + f" · {ev.event_type}")
        if not operational_alerts.empty:
            st.markdown("**Bus service observations**")
            for _, alert in operational_alerts.head(10).iterrows():
                st.warning(f"{alert.stop_name}: the latest forecast indicates the bus may be more than 5 minutes behind schedule.")
                st.caption(f"Forecast snapshot: {fmt_time(alert.created_at_utc, assume_utc=True)} · Horizon {alert.forecast_horizon}")
        if status.get("state") != "Operational":
            st.warning(f"Realtime feed status: {status.get('detail', 'Status unavailable')}")

# The Live Forecast page refreshes independently in a Streamlit fragment below.
# Other pages (especially Model Performance) are not forced to rerun every minute.
st.caption(
    f"Latest stored observation: {fmt_time(status.get('last_update'), assume_utc=True)} · "
    "Live Forecast refreshes every 60 seconds to retrieve the latest stored observations, "
    "forecasts and transfer-risk estimates. New predictions are generated separately "
    "by the background forecasting service when new data is processed."
)

# Pipeline timestamps are cached and read together through one SQLite connection.
try:
    pipeline_times = load_pipeline_timestamps()
    ps1, ps2, ps3 = st.columns(3)
    ps1.caption("**Latest GPS stop match**\n\n" + fmt_time(pipeline_times.get("matched")))
    ps2.caption("**Latest recursive forecast**\n\n" + fmt_time(pipeline_times.get("forecast"), assume_utc=True))
    ps3.caption("**Latest transfer-risk calculation**\n\n" + fmt_time(pipeline_times.get("risk"), assume_utc=True))
except Exception:
    st.caption("Pipeline timestamps are unavailable until the corresponding database tables are populated.")

if not db.db_exists():
    st.error(f"Transit database not found at `{db.DB_PATH}`. Set TRANSIT_DB_PATH or place the project database at `data/transit_reliant.db`.")
    st.stop()

# -----------------------------------------------------------------------------
# Navigation
# -----------------------------------------------------------------------------
NAV_ITEMS = {
    "Live Forecast": "Forecasting",
    "Historical Reliability": "Historical Assessment / Bus Service Reliability",
    "Model Performance": "Historical Assessment / Prediction Model Performance",
    "Transfer-Risk Analysis": "Historical Assessment / Transfer-Risk Assessment",
    "Technical Documentation": "Technical Documentation",
}
if "active_page" not in st.session_state:
    st.session_state.active_page = "Forecasting"
with st.sidebar:
    st.markdown("## TRANSRELIANT")
    st.caption("T410 · Adaptive Transit Connector")
    st.markdown("---")
    st.caption("MAIN")
    nav_icons = {"Live Forecast": "🚌", "Historical Reliability": "📊", "Model Performance": "🎯", "Transfer-Risk Analysis": "🚆", "Technical Documentation": "📚"}
    for label in ["Live Forecast", "Historical Reliability"]:
        if st.button(f"{nav_icons[label]}  {label}", key=f"nav_{label}", use_container_width=True,
                     type="primary" if st.session_state.active_page == NAV_ITEMS[label] else "secondary"):
            st.session_state.active_page = NAV_ITEMS[label]
            st.rerun()
    with st.expander("Research & diagnostics", expanded=st.session_state.active_page in [
        NAV_ITEMS["Model Performance"], NAV_ITEMS["Transfer-Risk Analysis"],
        NAV_ITEMS["Technical Documentation"]
    ]):
        for label in ["Model Performance", "Transfer-Risk Analysis", "Technical Documentation"]:
            if st.button(f"{nav_icons[label]}  {label}", key=f"nav_{label}", use_container_width=True,
                         type="primary" if st.session_state.active_page == NAV_ITEMS[label] else "secondary"):
                st.session_state.active_page = NAV_ITEMS[label]
                st.rerun()
    st.markdown("---")
    st.caption("Research scope: T410 only")
    st.caption("Data source: local SQLite deployment database")
page = st.session_state.active_page

# -----------------------------------------------------------------------------
# Forecasting helpers
# -----------------------------------------------------------------------------
def trip_label(row: pd.Series) -> str:
    seen = fmt_time(row.get("last_seen"), assume_utc=True)
    return f"{row.get('trip_id')} · {row.get('vehicle_id') or 'Vehicle unknown'} · last seen {seen}"



def make_route_map(
    trip_id: str,
    vehicle: pd.DataFrame,
    schedule: pd.DataFrame,
    shapes: pd.DataFrame,
    stops: pd.DataFrame,
    selected_shape: str | None = None,
    forecast_steps: pd.DataFrame | None = None
):
    fig = go.Figure()

    # ---------------------------------------------------------
    # 1. T410 route geometry
    # ---------------------------------------------------------
    if not shapes.empty:
        shape_subset = shapes

        if selected_shape and "shape_id" in shape_subset.columns:
            candidate = shape_subset[
                shape_subset.shape_id.astype(str) == str(selected_shape)
            ]

            if not candidate.empty:
                shape_subset = candidate

        for shape_id, group in shape_subset.groupby("shape_id"):
            fig.add_trace(go.Scattermapbox(
                lat=group.shape_pt_lat,
                lon=group.shape_pt_lon,
                mode="lines",
                line={
                    "width": 4,
                    "color": BLUE
                },
                name="T410 route",
                hoverinfo="skip"
            ))

    # ---------------------------------------------------------
    # 2. Classify bus stops
    # ---------------------------------------------------------
    if not stops.empty:

        upcoming_ids = set()
        upcoming_source = None

        # Prefer the actual future stop IDs from the saved recursive forecast.
        # This avoids relying solely on GTFS-Realtime current_stop_sequence,
        # which can be missing or refer to a different progress convention.
        if forecast_steps is not None and not forecast_steps.empty and "stop_id" in forecast_steps:
            upcoming_ids = set(
                forecast_steps["stop_id"].dropna().astype(str)
            )
            upcoming_source = "forecast"

        # Fallback: infer upcoming stops from the GTFS sequence only when
        # there are no future forecast-step stop IDs to plot.
        if not upcoming_ids and not schedule.empty and not vehicle.empty:
            current_seq = pd.to_numeric(
                pd.Series([vehicle.iloc[0].get("current_stop_sequence")]),
                errors="coerce"
            ).iloc[0]
            if pd.notna(current_seq):
                schedule_seq = pd.to_numeric(schedule["stop_sequence"], errors="coerce")
                upcoming_schedule = schedule[schedule_seq > float(current_seq)]
                upcoming_ids = set(upcoming_schedule["stop_id"].dropna().astype(str))
                upcoming_source = "vehicle_sequence"

        stop_ids = stops["stop_id"].astype(str)
        upcoming = stops[stop_ids.isin(upcoming_ids)]
        # Only label stops as passed if vehicle sequence is available.
        # Otherwise, keep non-forecast stops neutral instead of implying
        # that all of them have already been passed.
        if upcoming_source == "vehicle_sequence" and not schedule.empty and not vehicle.empty:
            current_seq = pd.to_numeric(
                pd.Series([vehicle.iloc[0].get("current_stop_sequence")]),
                errors="coerce"
            ).iloc[0]
            schedule_seq = pd.to_numeric(schedule["stop_sequence"], errors="coerce")
            passed_ids = set(
                schedule.loc[schedule_seq <= float(current_seq), "stop_id"]
                .dropna().astype(str)
            ) if pd.notna(current_seq) else set()
            passed = stops[stop_ids.isin(passed_ids) & ~stop_ids.isin(upcoming_ids)]
        else:
            passed = stops[~stop_ids.isin(upcoming_ids)]

        # -----------------------------------------------------
        # 2A. Passed stops (GREY)
        # -----------------------------------------------------
        if not passed.empty:

            fig.add_trace(go.Scattermapbox(
                lat=passed.latitude,
                lon=passed.longitude,
                mode="markers",
                marker={
                    "size": 8,
                    "color": "#64748B",
                    "opacity": 0.85
                },
                name="Passed stops",
                customdata=passed[["stop_id", "stop_name"]],
                hovertemplate=(
                    "<b>%{customdata[1]}</b>"
                    "<br>Stop ID: %{customdata[0]}"
                    "<br>Status: Passed"
                    "<extra></extra>"
                )
            ))

        # -----------------------------------------------------
        # 2B. Other route stops (NEUTRAL)
        # -----------------------------------------------------
        neutral_ids = set(stops.stop_id.astype(str)) - set(upcoming.stop_id.astype(str)) - set(passed.stop_id.astype(str))
        neutral = stops[stops.stop_id.astype(str).isin(neutral_ids)]
        if not neutral.empty:
            fig.add_trace(go.Scattermapbox(
                lat=neutral.latitude,
                lon=neutral.longitude,
                mode="markers",
                marker={"size": 7, "color": "#94A3B8", "opacity": 0.65},
                name="Other route stops",
                customdata=neutral[["stop_id", "stop_name"]],
                hovertemplate=(
                    "<b>%{customdata[1]}</b>"
                    "<br>Stop ID: %{customdata[0]}"
                    "<br>Status: Not classified as passed/upcoming"
                    "<extra></extra>"
                )
            ))

        # -----------------------------------------------------
        # 2C. Upcoming stops (ORANGE)
        # -----------------------------------------------------
        if not upcoming.empty:

            fig.add_trace(go.Scattermapbox(
                lat=upcoming.latitude,
                lon=upcoming.longitude,
                mode="markers",
                marker={
                    "size": 11,
                    "color": "#F59E0B",
                    "opacity": 1
                },
                name="Upcoming stops",
                customdata=upcoming[["stop_id", "stop_name"]],
                hovertemplate=(
                    "<b>%{customdata[1]}</b>"
                    "<br>Stop ID: %{customdata[0]}"
                    "<br>Status: Upcoming"
                    "<extra></extra>"
                )
            ))

    # ---------------------------------------------------------
    # 3. MRT transfer points (PURPLE)
    # ---------------------------------------------------------
    if not stops.empty:

        transfer = stops[
            stops.stop_id.astype(str).isin(
                [str(x) for x in TRANSFER_STOPS.keys()]
            )
        ]

        if not transfer.empty:

            fig.add_trace(go.Scattermapbox(
                lat=transfer.latitude,
                lon=transfer.longitude,
                mode="markers+text",
                marker={
                    "size": 14,
                    "color": "#7C3AED",
                    "symbol": "circle"
                },
                text=transfer.stop_name,
                textposition="bottom right",
                name="MRT transfer points",
                customdata=transfer[["stop_id", "stop_name"]],
                hovertemplate=(
                    "<b>%{customdata[1]}</b>"
                    "<br>Transfer point"
                    "<extra></extra>"
                )
            ))

    # ---------------------------------------------------------
    # 4. Latest vehicle observation (RED)
    # ---------------------------------------------------------
    if (
        not vehicle.empty
        and pd.notna(vehicle.iloc[0].get("latitude"))
        and pd.notna(vehicle.iloc[0].get("longitude"))
    ):

        v = vehicle.iloc[0]

        fig.add_trace(go.Scattermapbox(
            lat=[v.latitude],
            lon=[v.longitude],
            mode="markers",
            marker={
                "size": 17,
                "color": "#DC2626",
                "symbol": "circle"
            },
            name="Latest vehicle observation",
            text=[
                f"{v.get('vehicle_id') or 'Vehicle'} · "
                f"{fmt_time(v.get('collected_at_utc'), assume_utc=True)}"
            ],
            hovertemplate=(
                "<b>%{text}</b>"
                "<br>Latest vehicle position"
                "<extra></extra>"
            )
        ))

    # ---------------------------------------------------------
    # 5. Map centre
    # ---------------------------------------------------------
    center_lat = (
        float(stops.latitude.mean())
        if not stops.empty else 3.08
    )

    center_lon = (
        float(stops.longitude.mean())
        if not stops.empty else 101.74
    )

    # Follow the latest vehicle position.
    if (
        not vehicle.empty
        and pd.notna(vehicle.iloc[0].get("latitude"))
        and pd.notna(vehicle.iloc[0].get("longitude"))
    ):

        center_lat = float(vehicle.iloc[0].latitude)
        center_lon = float(vehicle.iloc[0].longitude)

    # ---------------------------------------------------------
    # 6. Map layout and zoom
    # ---------------------------------------------------------
    fig.update_layout(
        mapbox={
            "style": "open-street-map",
            "center": {
                "lat": center_lat,
                "lon": center_lon
            },
            "zoom": 14
        },

        # Preserve manual zoom and pan during refreshes
        uirevision=f"route-{trip_id}",

        margin={
            "l": 0,
            "r": 0,
            "t": 5,
            "b": 0
        },

        height=560,

        legend={
            "orientation": "h",
            "y": -0.04,
            "x": 0,
            "font": {
                "size": 10
            }
        },

        paper_bgcolor="white",
        plot_bgcolor="white"
    )

    return fig

@st.fragment(run_every="60s")
def render_forecasting():
    section("Live Forecast", "T410 vehicle position, predicted arrivals and MRT connection risk.")
    trip_options = db.get_trip_options()
    history = load_trip_history()
    now_utc = pd.Timestamp.now(tz="UTC")
    if not trip_options.empty:
        trip_options["last_seen_ts"] = pd.to_datetime(trip_options.last_seen, utc=True, errors="coerce")
        trip_options["age_min"] = (now_utc - trip_options.last_seen_ts).dt.total_seconds() / 60
        trip_options["is_recent"] = trip_options.age_min.le(db.ACTIVE_OBSERVATION_MINUTES)
    else:
        trip_options = pd.DataFrame()

    active = trip_options[trip_options.is_recent] if not trip_options.empty else pd.DataFrame()
    if active.empty:
        st.info("No recently observed active trip is available. You can inspect a completed trip below; historical records will remain read-only.")

    # Live page only displays currently active vehicles.
    if active.empty:
        show_empty("No T410 buses are currently reporting live observations.",
                   "When a vehicle becomes active, its current position, direction and upcoming stop forecasts will appear here. Historical journeys are available under Historical Reliability.")
        return

    shapes, stops, all_schedule = load_static_route_data()

    # The database query already restricts these observations to route T410.
    # Be tolerant of incomplete GTFS-RT fields: a missing current stop sequence
    # or a schedule lookup mismatch must not hide a recently observed bus.
    # Only suppress a vehicle when the feed explicitly reports it stopped at
    # the final scheduled stop.
    active_rows = []
    active_labels = []
    active_keys = []

    schedule_work = all_schedule.copy() if not all_schedule.empty else pd.DataFrame()
    if not schedule_work.empty:
        schedule_work["trip_id"] = schedule_work["trip_id"].astype(str)
        schedule_work["stop_sequence_num"] = pd.to_numeric(
            schedule_work["stop_sequence"], errors="coerce"
        )

    for _, row in active.iterrows():
        raw_trip_id = row.get("trip_id")
        if pd.isna(raw_trip_id) or not str(raw_trip_id).strip():
            continue

        tid = str(raw_trip_id).strip()
        raw_vehicle_id = row.get("vehicle_id")
        vid = str(raw_vehicle_id).strip() if pd.notna(raw_vehicle_id) and str(raw_vehicle_id).strip() else "Vehicle ID unavailable"

        sched = (
            schedule_work[schedule_work.trip_id == tid].dropna(
                subset=["stop_sequence_num"]
            ).sort_values("stop_sequence_num")
            if not schedule_work.empty else pd.DataFrame()
        )

        current_seq = pd.to_numeric(
            pd.Series([row.get("current_stop_sequence")]), errors="coerce"
        ).iloc[0]
        status_text = str(row.get("current_status", "")).strip().upper()

        if not sched.empty and pd.notna(current_seq):
            last_seq = float(sched["stop_sequence_num"].max())
            stopped_at_final = (
                current_seq >= last_seq
                and (status_text in {"1", "STOPPED_AT"} or "STOPPED_AT" in status_text)
            )
            if stopped_at_final:
                continue

        # Prefer the GTFS headsign when available, then the final scheduled
        # stop name. If neither is known, show the vehicle without inventing
        # a destination label.
        headsign = row.get("trip_headsign")
        destination = str(headsign).strip() if pd.notna(headsign) else ""
        if not destination or destination.lower() in {"unknown", "nan", "none"}:
            if not sched.empty and "stop_name" in sched:
                names = sched["stop_name"].dropna().astype(str)
                destination = names.iloc[-1].strip() if not names.empty else ""

        if destination and destination.lower() not in {"unknown", "nan", "none"}:
            label = f"{vid} · Towards {destination}"
        else:
            label = vid

        active_rows.append(row)
        active_labels.append(label)
        active_keys.append(f"{tid}|{vid}")

    if not active_rows:
        show_empty(
            "No recently observed T410 buses are available right now.",
            "The live selector requires a recent T410 vehicle observation with a trip ID. "
            "Destination and stop-sequence fields may be missing in the realtime feed; "
            "those missing fields alone do not exclude a bus."
        )
        return
    if st.session_state.get("active_bus_key") not in active_keys:
        st.session_state.active_bus_key = active_keys[0]
    with st.container(border=True):
        st.markdown(
            '<div class="tr-card-kicker">LIVE TRANSIT DECISION</div>',
            unsafe_allow_html=True,
        )
        control_col, status_col = st.columns([1.15, 1], gap="large")
        with control_col:
            st.markdown('<div class="tr-live-meta">SELECT ACTIVE VEHICLE</div>', unsafe_allow_html=True)
            selected_label = st.selectbox(
                "Active vehicle", active_labels,
                index=active_keys.index(st.session_state.active_bus_key),
                key="active_bus_dropdown",
                label_visibility="collapsed",
            )
            chosen_idx = active_labels.index(selected_label)
            st.session_state.active_bus_key = active_keys[chosen_idx]
        with status_col:
            st.markdown(
                f'<div class="tr-live-meta">LIVE · {active_rows[chosen_idx].age_min:.1f} min since last GPS update</div>',
                unsafe_allow_html=True,
            )

        chosen = active_rows[chosen_idx]
        trip_id, vehicle_id = str(chosen.trip_id), str(chosen.vehicle_id or "") or None
        chosen_recent = True
        vdf = db.get_selected_vehicle(trip_id, vehicle_id)
        vehicle_time = pd.to_datetime(vdf.iloc[0].collected_at_utc, utc=True, errors="coerce") if not vdf.empty else pd.NaT
        vehicle_age = (now_utc - vehicle_time).total_seconds() / 60 if pd.notna(vehicle_time) else None
        direction_label = active_labels[chosen_idx]
    
        trip_schedule = all_schedule[all_schedule.trip_id.astype(str) == trip_id].copy() if not all_schedule.empty else pd.DataFrame()
        selected_shape = str(trip_schedule.iloc[0].shape_id) if not trip_schedule.empty and "shape_id" in trip_schedule else None
    
        forecast_head, forecast_steps = db.get_forecast(trip_id, vehicle_id=vehicle_id)

        # Expire predictions against Malaysia local time before displaying them.
        # GTFS-derived local timestamps are normally timezone-naive; if a stored
        # timestamp is timezone-aware, convert it to Asia/Kuala_Lumpur first.
        now_local = pd.Timestamp.now(tz="Asia/Kuala_Lumpur")
        now_local_naive = now_local.tz_localize(None)

        def future_local_time_mask(values):
            parsed = pd.to_datetime(values, errors="coerce")
            if isinstance(parsed.dtype, pd.DatetimeTZDtype):
                parsed = parsed.dt.tz_convert("Asia/Kuala_Lumpur").dt.tz_localize(None)
            return parsed.notna() & (parsed > now_local_naive)

        if not forecast_steps.empty and "predicted_arrival_local" in forecast_steps.columns:
            forecast_steps = forecast_steps.copy()
            forecast_steps = forecast_steps.loc[
                future_local_time_mask(forecast_steps["predicted_arrival_local"])
            ].copy()
            if "forecast_horizon" in forecast_steps.columns:
                forecast_steps["forecast_horizon"] = pd.to_numeric(
                    forecast_steps["forecast_horizon"], errors="coerce"
                )
                forecast_steps = forecast_steps.sort_values(
                    "forecast_horizon", kind="stable", na_position="last"
                ).reset_index(drop=True)

        if not forecast_head.empty:
            forecast_date = str(forecast_head.iloc[0].collection_date)
            forecast_vehicle = str(forecast_head.iloc[0].vehicle_id or "")
            if vehicle_id and forecast_vehicle and forecast_vehicle != vehicle_id:
                # Keep the forecast tied to its own vehicle snapshot; it is not silently relabelled.
                pass
        else:
            forecast_date = None

        # Current weather is shown independently from the bus-arrival forecast.
        current_weather = load_current_weather()
        st.markdown(
            '<div class="tr-panel-heading"><span class="tr-panel-icon">🌦️</span>'
            '<span>Current weather · T410 area</span></div>',
            unsafe_allow_html=True,
        )
        if current_weather:
            weather_label = str(current_weather.get("weather_category") or "Unknown")
            rain_value = pd.to_numeric(
                pd.Series([current_weather.get("precipitation_mm")]), errors="coerce"
            ).iloc[0]
            rain_text = f"{rain_value:.1f} mm/h" if pd.notna(rain_value) else "Unavailable"
            weather_valid_time = fmt_time(current_weather.get("observed_at_local"))
            weather_updated = fmt_time(current_weather.get("fetched_at_utc"), assume_utc=True)
        else:
            weather_label = "Weather unavailable"
            rain_text = "Precipitation unavailable"
            weather_valid_time = "—"
            weather_updated = "No recent weather update"
        st.markdown(
            f'<div class="tr-decision-card tr-weather-card">'
            f'<div class="tr-weather-main"><div><div class="tr-card-kicker">Weather estimate</div>'
            f'<div class="tr-card-title">{weather_label}</div></div>'
            f'<div><div class="tr-card-kicker">Hourly precipitation</div>'
            f'<div class="tr-weather-value">{rain_text}</div></div>'
            f'<div><div class="tr-card-kicker">Valid time</div>'
            f'<div class="tr-weather-meta">{weather_valid_time}</div></div>'
            f'<div><div class="tr-card-kicker">Last fetched</div>'
            f'<div class="tr-weather-meta">{weather_updated}</div></div></div>'
            f'<div class="tr-weather-note">Open-Meteo forecast estimate for the T410 reference area; not a direct on-board or stop-level observation.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Keep the next-bus and MRT decision cards side by side below weather.
        forecast_col, connection_col = st.columns([1, 1], gap="large")
        with forecast_col:
            st.markdown(
            '<div class="tr-panel-heading"><span class="tr-panel-icon">📍</span>'
            '<span>Next bus arrival</span></div>',
            unsafe_allow_html=True,
        )
            if forecast_steps.empty:
                st.markdown(
                    '<div class="tr-decision-card"><div class="tr-card-kicker">Forecast status</div>'
                    '<div class="tr-card-title">Waiting for the next forecast</div>'
                    '<div class="tr-card-sub">A prediction appears after Live Services processes a matched GPS observation.</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                first = forecast_steps.iloc[0]
                st.markdown(
                    f'<div class="tr-decision-card tr-forecast-card tr-forecast-compact"><div class="tr-card-kicker">Next predicted arrival</div>'
                    f'<div class="tr-card-primary">{pd.to_datetime(first.get("predicted_arrival_local"), errors="coerce").strftime("%H:%M") if pd.notna(pd.to_datetime(first.get("predicted_arrival_local"), errors="coerce")) else "—"}</div>'
                    f'<div class="tr-card-title">{first.get("stop_name", "Unknown stop")}</div>'
                    f'<div class="tr-card-sub">Predicted delay · {fmt_minutes(first.get("predicted_delay_min"))}</div>'
                    f'<div class="tr-inline-meta">Forecast updated {fmt_time(forecast_head.iloc[0].created_at_utc, assume_utc=True)}</div></div>',
                    unsafe_allow_html=True,
                )

        with connection_col:
            risk_rows = db.get_transfer_risks(trip_id, forecast_date, vehicle_id=vehicle_id) if forecast_date else pd.DataFrame()
            st.markdown(
                '<div class="tr-panel-heading"><span class="tr-panel-icon">🚇</span>'
                '<span>MRT connection</span></div>',
                unsafe_allow_html=True,
            )
            scenario_specs = [
                ("12001826", 0, "Pintu A", "Kwasa Damansara → Kajang"),
                ("12001826", 1, "Pintu A", "Kajang → Kwasa Damansara"),
                ("12001852", 0, "Pintu B", "Kwasa Damansara → Kajang"),
                ("12001852", 1, "Pintu B", "Kajang → Kwasa Damansara"),
            ]
            calibration_profiles = []
            if not risk_rows.empty:
                for _, profile_row in risk_rows.iterrows():
                    profile_horizon = profile_row.get("forecast_horizon")
                    if pd.isna(profile_horizon):
                        profile_horizon = db.safe_json(profile_row.get("assumptions_json")).get("forecast_horizon")
                    if pd.notna(profile_horizon):
                        calibration_profiles.append((str(profile_row.get("transfer_stop_id")), int(profile_horizon)))
            calibration_rows = load_calibration_profiles(calibration_profiles)

            if not risk_rows.empty:
                risk_rows = risk_rows.copy()
                risk_rows["_metadata"] = risk_rows["assumptions_json"].map(db.safe_json)
                risk_rows["_direction_id"] = risk_rows["_metadata"].map(lambda x: x.get("direction_id") if isinstance(x, dict) else None)
                risk_rows["_forecast_horizon"] = risk_rows["_metadata"].map(lambda x: x.get("forecast_horizon") if isinstance(x, dict) else None)
                risk_rows["_departure_ts"] = pd.to_datetime(
                    risk_rows["nominal_train_departure_local"], errors="coerce"
                )
                risk_rows["_platform_ts"] = pd.to_datetime(
                    risk_rows["predicted_platform_arrival_local"], errors="coerce"
                )
                # A connection is still actionable only while both the bus
                # platform arrival and the corresponding train departure are ahead.
                risk_rows = risk_rows.loc[
                    future_local_time_mask(risk_rows["nominal_train_departure_local"]) &
                    future_local_time_mask(risk_rows["predicted_platform_arrival_local"])
                ].copy()

            def get_horizon_error_profile(stop_id, horizon, risk_row):
                if calibration_rows.empty or pd.isna(horizon):
                    return None
                subset = calibration_rows.copy()
                subset["forecast_horizon"] = pd.to_numeric(subset["forecast_horizon"], errors="coerce")
                subset["arrival_residual_min"] = pd.to_numeric(subset["arrival_residual_min"], errors="coerce")
                subset = subset[(subset["stop_id"].astype(str) == str(stop_id)) & (subset["forecast_horizon"] == int(horizon))]
                cal_version, model_version = risk_row.get("calibration_version"), risk_row.get("model_version")
                if cal_version and "calibration_version" in subset:
                    subset = subset[subset["calibration_version"].astype(str) == str(cal_version)]
                if model_version and "model_version" in subset:
                    subset = subset[subset["model_version"].astype(str) == str(model_version)]
                residuals = subset["arrival_residual_min"].dropna()
                if residuals.empty:
                    return None
                return {
                    "mae": float(residuals.abs().mean()),
                    "coverage_within_2min": float((residuals.abs() <= 2.0).mean() * 100.0),
                    "n": int(residuals.shape[0]),
                }

            scenario_cards = []
            for stop_id, direction_id, entrance, direction_label in scenario_specs:
                group = risk_rows[
                    (risk_rows["transfer_stop_id"].astype(str) == stop_id) &
                    (risk_rows["_direction_id"].astype(str) == str(direction_id))
                ].copy() if not risk_rows.empty else pd.DataFrame()
                selected_risk = None
                if not group.empty:
                    # Do not fall back to an expired train/arrival pair.
                    upcoming = group[
                        (group["_departure_ts"] > now_local_naive) &
                        (group["_platform_ts"] > now_local_naive) &
                        (group["_departure_ts"] >= group["_platform_ts"])
                    ]
                    if not upcoming.empty:
                        selected_risk = upcoming.sort_values("_departure_ts").iloc[0]
                scenario_cards.append((entrance, direction_label, stop_id, selected_risk))

            scenario_labels = [f"{entrance} · {direction_label}" for entrance, direction_label, _, _ in scenario_cards]
            scenario_index = st.selectbox(
                "View connection", range(len(scenario_labels)),
                format_func=lambda i: scenario_labels[i],
                key="connection_scenario_choice",
                label_visibility="collapsed",
            )
            entrance, direction_label, stop_id, rr = scenario_cards[scenario_index]
            if rr is None:
                st.markdown(
                    '<div class="tr-decision-card"><div class="tr-card-kicker">Connection estimate</div>'
                    '<div class="tr-card-title">No estimate available</div>'
                    '<div class="tr-card-sub">A saved forecast and sufficient horizon-specific calibration are required.</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                meta = rr.get("_metadata", {}) or {}
                if not isinstance(meta, dict):
                    meta = {}
                prob = pd.to_numeric(pd.Series([rr.get("estimated_miss_probability")]), errors="coerce").iloc[0]
                buffer_value = pd.to_numeric(pd.Series([rr.get("transfer_buffer_min")]), errors="coerce").iloc[0]
                horizon = meta.get("forecast_horizon", rr.get("_forecast_horizon"))
                profile = get_horizon_error_profile(stop_id, horizon, rr)
                profile_text = (
                    f'Forecast dependability {profile["coverage_within_2min"]:.1f}% within ±2 min · MAE {profile["mae"]:.1f} min'
                    if profile else "Historical forecast dependability unavailable"
                )
                st.markdown(
                    f'<div class="tr-decision-card tr-connection-summary">'
                    f'<div class="tr-connection-summary-grid">'
                    f'<div class="tr-mini-metric"><div class="tr-mini-label">Missed-train risk</div>'
                    f'<div class="tr-mini-value">{fmt_percent(prob) if pd.notna(prob) else "Not available"}</div></div>'
                    f'<div class="tr-mini-metric"><div class="tr-mini-label">Transfer buffer</div>'
                    f'<div class="tr-mini-value">{fmt_minutes(buffer_value)}</div></div>'
                    f'<div class="tr-connection-sideinfo">'
                    f'<div><span class="tr-sideinfo-label">Bus arrival</span>'
                    f'<strong>{fmt_time(rr.get("predicted_platform_arrival_local"))}</strong></div>'
                    f'<div><span class="tr-sideinfo-label">Next train</span>'
                    f'<strong>{fmt_time(rr.get("nominal_train_departure_local"))}</strong></div>'
                    f'<div><span class="tr-sideinfo-label">Forecast dependability</span>'
                    f'<strong>{profile_text.replace("Forecast dependability ", "")}</strong></div>'
                    f'</div></div></div>',
                    unsafe_allow_html=True,
                )
                with st.expander("ⓘ How to interpret this estimate", expanded=False):
                    st.write(
                        "The missed-train risk is a conditional empirical estimate based on recursive bus forecasts, "
                        "nominal frequency-derived MRT departures, configured walking time and historical forecast residuals. "
                        "It is not an independently verified passenger-level missed-train probability. "
                        "Forecast dependability reports how often historical predictions at this stop and forecast horizon "
                        "were within ±2 minutes of observed arrivals."
                    )

    # Put the route map and following-stop timeline side by side.
    map_col, stops_col = st.columns([1.25, 1], gap="large")
    with map_col:
        section("T410 route map", "Live vehicle position, route alignment and MRT transfer points.")
        if not shapes.empty or not stops.empty:
            map_event = st.plotly_chart(
                make_route_map(
                    trip_id, vdf, trip_schedule, shapes, stops, selected_shape,
                    forecast_steps=forecast_steps
                ),
                use_container_width=True, config={"displayModeBar": False},
                on_select="rerun", selection_mode="points", key="t410_route_map"
            )
            try:
                selected_points = map_event.selection.points
                if selected_points:
                    custom = selected_points[0].get("customdata")
                    if custom and len(custom) >= 2:
                        st.session_state["clicked_stop_id"] = str(custom[0])
            except Exception:
                pass
        else:
            show_empty("Static GTFS route geometry is not available.", "Import the T410 static feed to display the route and stop locations.")
        if not vdf.empty:
            v = vdf.iloc[0]
            speed_text = f"{(float(v.speed_mps) * 3.6):.1f} km/h" if pd.notna(v.speed_mps) else "—"
            st.markdown(
                f'<div class="tr-map-caption"><span>Last GPS {fmt_time(v.collected_at_utc, assume_utc=True)}</span>'
                f'<span>Speed {speed_text}</span></div>',
                unsafe_allow_html=True,
            )
            if vehicle_age is None or vehicle_age > db.STALE_OBSERVATION_MINUTES:
                st.warning("Vehicle position is stale. The marker represents the last stored observation.")

    with stops_col:
        section("Following stops", "Predicted arrivals for the remaining journey.")
        if forecast_steps.empty:
            st.caption("Following-stop predictions will appear when a saved forecast becomes available.")
        else:
            following_rows = forecast_steps.copy()
            following_rows["forecast_horizon"] = pd.to_numeric(following_rows["forecast_horizon"], errors="coerce")
            st.markdown('<div class="tr-timeline">', unsafe_allow_html=True)
            for _, row in following_rows.iloc[1:8].iterrows():
                horizon = int(row.forecast_horizon) if pd.notna(row.get("forecast_horizon")) else "—"
                st.markdown(
                    f'<div class="tr-timeline-item"><div class="tr-arrival">'
                    f'<div class="tr-arrival-time">{pd.to_datetime(row.get("predicted_arrival_local"), errors="coerce").strftime("%H:%M") if pd.notna(pd.to_datetime(row.get("predicted_arrival_local"), errors="coerce")) else "—"}</div>'
                    f'<div><div class="tr-arrival-stop">{row.get("stop_name", "Unknown stop")}</div>'
                    f'<div class="tr-arrival-meta">Stop {horizon} · Predicted arrival</div></div>'
                    f'<div class="tr-arrival-delay">{fmt_minutes(row.get("predicted_delay_min"))}</div></div></div>',
                    unsafe_allow_html=True,
                )
            st.markdown('</div>', unsafe_allow_html=True)
            if len(following_rows) > 8:
                st.caption(f"+ {len(following_rows) - 8} further predicted stops")

    # Stop detail: click a stop in map is not available in Plotly selection mode across all Streamlit versions.
    # This selector provides equivalent explicit stop inspection without fake map click behaviour.
    if not trip_schedule.empty:
        clicked_id = st.session_state.get("clicked_stop_id")
        if clicked_id and clicked_id in set(trip_schedule.stop_id.astype(str)):
            st.markdown("**Selected stop from map**")
            clicked_row = trip_schedule[trip_schedule.stop_id.astype(str) == clicked_id].iloc[0]
            clicked_forecast = forecast_steps[forecast_steps.stop_id.astype(str) == clicked_id] if not forecast_steps.empty else pd.DataFrame()
            with st.container(border=True):
                st.write(f"**{clicked_row.stop_name}** · Stop ID {clicked_id}")
                st.write(f"Scheduled arrival: {clicked_row.arrival_time}")
                if not clicked_forecast.empty:
                    cr = clicked_forecast.iloc[-1]
                    st.write(f"Predicted arrival: {cr.predicted_arrival_local} · Delay: {fmt_minutes(cr.predicted_delay_min)} · Horizon: {int(cr.forecast_horizon)}")
                else:
                    st.caption("No forecast row is stored for this stop.")
        with st.expander("Inspect a bus stop manually"):
            stop_labels = trip_schedule.apply(lambda r: f"{r.stop_sequence} · {r.stop_name} · {r.stop_id}", axis=1).tolist()
            chosen_stop_label = st.selectbox("Select stop", stop_labels, key="inspect_stop_select")
            stop_row = trip_schedule.iloc[stop_labels.index(chosen_stop_label)]
            matching_forecast = forecast_steps[forecast_steps.stop_id.astype(str) == str(stop_row.stop_id)] if not forecast_steps.empty else pd.DataFrame()
            st.write(f"**Stop:** {stop_row.stop_name} ({stop_row.stop_id})")
            st.write(f"**Scheduled arrival:** {stop_row.arrival_time}")
            if not matching_forecast.empty:
                mr = matching_forecast.iloc[-1]
                st.write(f"**Predicted arrival:** {mr.predicted_arrival_local}")
                st.write(f"**Predicted delay:** {fmt_minutes(mr.predicted_delay_min)}")
                st.write(f"**Forecast horizon:** {int(mr.forecast_horizon)} stop(s)")
            else:
                st.caption("No prediction is stored for this stop in the selected forecast snapshot.")

# -----------------------------------------------------------------------------
# Historical analytics
# -----------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_current_weather():
    """Latest hourly Open-Meteo current/forecast snapshot for the T410 reference point."""
    try:
        frame = db.read_df("""
            SELECT observed_at_local, precipitation_mm, rain_mm, weather_category,
                   weather_code, source, fetched_at_utc
            FROM weather_observations
            WHERE location_key='T410_KL_REFERENCE'
              AND source='open_meteo_forecast'
            ORDER BY observed_at_local
        """)
        if frame.empty:
            return {}
        frame["weather_time"] = pd.to_datetime(frame["observed_at_local"], errors="coerce")
        now = pd.Timestamp.now(tz="Asia/Kuala_Lumpur").tz_localize(None)
        frame = frame.dropna(subset=["weather_time"])
        frame["_distance"] = (frame["weather_time"] - now).abs()
        return frame.sort_values("_distance").iloc[0].to_dict()
    except Exception:
        return {}


@st.cache_data(ttl=45, show_spinner=False)
def load_reliability():
    return build_reliability(db.get_reliability_source())



def historical_reliability():
    section("Historical Reliability", "GPS-observed T410 arrivals with service, weather and calendar context.")
    rel = load_reliability()
    trips = rel["trips"].copy()
    if trips.empty:
        show_empty(
            "No reliability scores can be calculated from the current database.",
            "Requires matched F_live_causal_v2 observations with GPS-derived arrival times, scheduled times and delay."
        )
        return

    dmin = pd.to_datetime(trips.collection_date).min().date()
    dmax = pd.to_datetime(trips.collection_date).max().date()
    f1, f2, f3 = st.columns(3)
    with f1:
        date_range = st.date_input("Service date range", (dmin, dmax), min_value=dmin, max_value=dmax, key="rel_date")
    with f2:
        day = st.selectbox("Weekday", ["All"] + safe_select_options(trips, "day_of_week"), key="rel_day")
    with f3:
        period = st.selectbox("Scheduled operating period", ["All"] + safe_select_options(trips, "scheduled_period"), key="rel_period")

    f4, f5, f6 = st.columns(3)
    weather_opts = ["All"] + safe_select_options(trips, "weather_category")
    with f4:
        weather_choice = st.selectbox("Weather", weather_opts, key="rel_weather")
    with f5:
        public_choice = st.selectbox("Public holiday", ["All", "Holiday", "Non-holiday", "Unknown"], key="rel_public_holiday")
    with f6:
        school_choice = st.selectbox("School holiday", ["All", "Holiday", "Non-holiday", "Unknown"], key="rel_school_holiday")

    filtered = trips.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        dates = pd.to_datetime(filtered.collection_date).dt.date
        filtered = filtered[(dates >= date_range[0]) & (dates <= date_range[1])]
    if day != "All":
        filtered = filtered[filtered.day_of_week.astype(str) == day]
    if period != "All":
        filtered = filtered[filtered.scheduled_period.astype(str) == period]
    if weather_choice != "All" and "weather_category" in filtered:
        filtered = filtered[filtered.weather_category.fillna("Unknown").astype(str) == weather_choice]

    def filter_holiday(frame, column, choice):
        if choice == "All" or column not in frame:
            return frame
        values = pd.to_numeric(frame[column], errors="coerce")
        if choice == "Holiday":
            return frame[values == 1]
        if choice == "Non-holiday":
            return frame[values == 0]
        return frame[values.isna()]

    filtered = filter_holiday(filtered, "public_holiday", public_choice)
    filtered = filter_holiday(filtered, "school_holiday", school_choice)
    if filtered.empty:
        show_empty("No trip groups match the selected filters.")
        return

    kpis = [
        ("Composite reliability", f'{filtered.composite_score.mean():.1f}' if filtered.composite_score.notna().any() else "—", "Index / 100"),
        ("Average delay", fmt_minutes(filtered.mean_delay_min.mean()), "GPS-derived arrival delay"),
        ("SA", fmt_percent(filtered.SA.mean()), "Schedule Adherence"),
        ("TC", fmt_percent(filtered.TC.mean()), "Travel-Time Consistency"),
        ("OTP", fmt_percent(filtered.OTP.mean()), "On-Time Performance · ±5 min"),
        ("DC", fmt_percent(filtered.DC.mean()), "Delay Consistency"),
    ]
    for row_start in (0, 3):
        cols = st.columns(3)
        for col, (label, value, help_text) in zip(cols, kpis[row_start:row_start+3]):
            with col:
                kpi(label, value, help_text)
    st.caption(
        f"Trip groups: {len(filtered):,} · scored: {filtered.composite_score.notna().sum():,} "
        "· provisional sample flags: ≥20 arrivals and ≥10 consecutive intervals."
    )

    with st.expander("Understanding the reliability indicators", expanded=False):
        st.markdown("""
        - **Composite reliability:** equal-weighted index from 0–100 combining SA, TC, OTP and DC. It is not a probability.
        - **Average delay:** mean GPS-derived estimated arrival delay relative to schedule; negative values indicate early arrivals.
        - **SA — Schedule Adherence:** inverse-normalised mean absolute arrival delay.
        - **TC — Travel-Time Consistency:** inverse-normalised variability in observed versus scheduled travel-time deviations between consecutive stops.
        - **OTP — On-Time Performance:** proportion of matched arrivals within ±5 minutes of schedule.
        - **DC — Delay Consistency:** inverse-normalised variability in arrival delay.
        """)
    with st.expander("Scoring methodology", expanded=False):
        weights = rel.get("metadata", {}).get("weights", {"SA": .25, "TC": .25, "OTP": .25, "DC": .25})
        st.dataframe(pd.DataFrame({
            "Indicator": ["SA", "TC", "OTP", "DC"],
            "Weight": [f"{weights.get(x, .25)*100:.0f}%" for x in ["SA", "TC", "OTP", "DC"]],
            "Filtered mean": [filtered[x].mean() for x in ["SA", "TC", "OTP", "DC"]],
        }), use_container_width=True, hide_index=True)
        st.latex(r"RI = 100(0.25SA + 0.25TC + 0.25OTP + 0.25DC)")
        st.caption(
            "The index is comparative, not probabilistic. Normalisation references follow the existing "
            "reliability calculation; weather and holiday variables are not included in this formula."
        )

    left, right = st.columns(2)
    with left:
        section("Trip reliability score distribution")
        scored = filtered.dropna(subset=["composite_score"])
        if scored.empty:
            show_empty("No scored trips for the selected filters.")
        else:
            st.plotly_chart(
                px.histogram(scored, x="composite_score", nbins=15,
                             labels={"composite_score": "Composite index (0–100)"}),
                use_container_width=True
            )
        with st.expander("How to interpret this distribution", expanded=False):
            st.write(
                "Each bar counts trip groups whose composite reliability index falls within that score range. "
                "A concentration toward higher values indicates more trip groups received higher index scores. "
                "Check the number of scored trips and the provisional sample flags before interpreting the shape; "
                "the histogram does not show the probability that a particular future trip will be reliable."
            )
    with right:
        section("Reliability by weekday and operating period")
        plot = filtered.groupby(["day_of_week", "scheduled_period"], as_index=False).composite_score.mean()
        if not plot.empty:
            fig = px.density_heatmap(
                plot, x="scheduled_period", y="day_of_week", z="composite_score",
                color_continuous_scale="Blues",
                labels={"composite_score": "Mean reliability index"}
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            show_empty("No weekday/period groups are available.")
        with st.expander("How to interpret this heatmap", expanded=False):
            st.write(
                "Each cell represents the mean trip-level composite index for trips assigned to that weekday "
                "and scheduled operating period. Darker cells indicate higher mean index values. Blank cells "
                "mean there were no matching observations for that combination. Differences are descriptive "
                "and do not establish that the weekday or time period caused the reliability difference."
            )

    st.divider()
    section(
        "Weather and holiday context",
        "Descriptive comparisons only. Weather and calendar attributes do not enter the four reliability indicators."
    )
    c1, c2 = st.columns(2)
    with c1:
        section("Reliability across weather categories")
        if "weather_category" in filtered and filtered.weather_category.notna().any():
            wp = filtered.groupby("weather_category", dropna=False).agg(
                trips=("trip_id", "size"),
                reliability=("composite_score", "mean"),
                mean_delay=("mean_delay_min", "mean"),
                otp=("OTP", "mean")
            ).reset_index()
            wp["weather_category"] = wp.weather_category.fillna("Unknown")
            wp = wp.sort_values("reliability")
            valid = wp.reliability.dropna()
            if not valid.empty:
                low, high = float(valid.min()), float(valid.max())
                spread = max(high - low, 0.5)
                pad = max(spread * 0.35, 0.25)
                axis_low = max(0.0, low - pad)
                axis_high = min(100.0, high + pad)
            else:
                axis_low, axis_high = 0.0, 100.0
            fig = px.bar(
                wp, x="weather_category", y="reliability",
                hover_data={"trips": True, "mean_delay": ":.2f", "otp": ":.1%"},
                labels={
                    "weather_category": "Weather category",
                    "reliability": "Mean composite reliability index"
                },
                text=wp.reliability.map(lambda x: f"{x:.1f}" if pd.notna(x) else "—")
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(range=[axis_low, axis_high], title="Mean composite index (0–100; truncated scale)")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                f"Displayed y-axis: {axis_low:.1f}–{axis_high:.1f} (truncated to make small differences visible). "
                "The full index range is 0–100; compare the numeric values and sample counts below."
            )
            weather_table = wp.rename(columns={
                "weather_category": "Weather",
                "trips": "Trip groups",
                "reliability": "Mean reliability index",
                "mean_delay": "Mean delay (min)",
                "otp": "OTP"
            }).copy()
            weather_table["OTP"] = weather_table["OTP"].map(fmt_percent)
            st.dataframe(weather_table, use_container_width=True, hide_index=True)
        else:
            show_empty(
                "Weather context is unavailable for this filtered period.",
                "Weather observations must exist for the corresponding GPS observation hours."
            )
        with st.expander("How to interpret the weather comparison", expanded=False):
            st.write(
                "The bars compare average trip-level reliability scores across the recorded weather categories. "
                "The vertical axis is intentionally truncated and labelled, so the visual difference is enlarged; "
                "use the table for the actual values and trip-group counts. Weather is matched hourly using one "
                "T410 reference location, not separate measurements at every stop. Because the route and stops "
                "are geographically close, trips may share a similar broad weather context. Local rainfall "
                "variation may therefore be missed, and weather effects may also be masked by traffic or other "
                "operational factors. These are possible explanations, not causes established by this comparison."
            )

    with c2:
        section("Holiday comparison")
        holiday_parts = []
        for col, label in (("public_holiday", "Public holiday"), ("school_holiday", "School holiday")):
            if col in filtered:
                temp = filtered.copy()
                temp["Status"] = pd.to_numeric(temp[col], errors="coerce").map(
                    {1: "Holiday", 0: "Non-holiday"}
                ).fillna("Unknown")
                temp["Holiday type"] = label
                holiday_parts.append(
                    temp.groupby(["Holiday type", "Status"], as_index=False).agg(
                        trip_groups=("trip_id", "size"),
                        mean_reliability=("composite_score", "mean"),
                        mean_delay_min=("mean_delay_min", "mean"),
                        otp=("OTP", "mean")
                    )
                )
        if holiday_parts:
            hp = pd.concat(holiday_parts, ignore_index=True)
            hp_display = hp.rename(columns={
                "Holiday type": "Calendar type",
                "Status": "Date status",
                "trip_groups": "Trip groups",
                "mean_reliability": "Mean reliability index",
                "mean_delay_min": "Mean delay (min)",
                "otp": "OTP"
            }).copy()
            hp_display["OTP"] = hp_display["OTP"].map(fmt_percent)
            st.dataframe(hp_display, use_container_width=True, hide_index=True)
            st.caption(
                "Numerical comparison of trip groups assigned to holiday, non-holiday and unknown dates. "
                "Groups with unavailable calendar flags are retained as Unknown."
            )
        else:
            show_empty(
                "Public/school holiday calendar context is unavailable.",
                "Check that calendar_reference contains the corresponding holiday date ranges."
            )
        with st.expander("How to interpret the holiday comparison", expanded=False):
            st.write(
                "The table reports the number of trip groups, mean reliability index, mean delay and OTP "
                "for each calendar status. Compare the sample counts as well as the averages; a small number "
                "of holiday observations can make the average unstable. These are descriptive associations, "
                "not evidence that a holiday caused a change in bus reliability."
            )

        # Show the actual holiday dates represented in calendar_reference.
        st.markdown('<div class="tr-panel-heading">Calendar dates within the selected period</div>', unsafe_allow_html=True)
        try:
            calendar = db.read_df("""
                SELECT calendar_type, start_date, end_date, description, source
                FROM calendar_reference
                WHERE is_holiday = 1
                ORDER BY start_date, calendar_type
            """)
        except Exception:
            calendar = pd.DataFrame()

        if not calendar.empty:
            start_date = date_range[0] if isinstance(date_range, tuple) and len(date_range) == 2 else dmin
            end_date = date_range[1] if isinstance(date_range, tuple) and len(date_range) == 2 else dmax
            calendar["start_date"] = pd.to_datetime(calendar["start_date"], errors="coerce").dt.date
            calendar["end_date"] = pd.to_datetime(calendar["end_date"], errors="coerce").dt.date
            calendar = calendar.dropna(subset=["start_date", "end_date"])
            calendar = calendar[
                (calendar["end_date"] >= start_date) & (calendar["start_date"] <= end_date)
            ].copy()
            if not calendar.empty:
                # Expand each holiday date range into individual service dates so
                # the operator can identify exactly which dates are flagged.
                calendar_rows = []
                for _, event in calendar.iterrows():
                    first_day = max(event["start_date"], start_date)
                    last_day = min(event["end_date"], end_date)
                    for holiday_day in pd.date_range(first_day, last_day, freq="D"):
                        calendar_rows.append({
                            "Date": holiday_day.date(),
                            "Calendar type": event["calendar_type"],
                            "Holiday description": event.get("description"),
                            "Source": event.get("source"),
                        })
                calendar_display = pd.DataFrame(calendar_rows)
                if not calendar_display.empty:
                    st.dataframe(
                        calendar_display.sort_values(["Date", "Calendar type"]),
                        use_container_width=True, hide_index=True
                    )
            else:
                st.caption("No holiday date ranges from calendar_reference overlap the selected service period.")
        else:
            st.caption("No holiday date ranges are available from calendar_reference for display.")

    # Rebuild stop aggregates from arrival-level rows belonging to the filtered trip groups.
    section(
        "Stop-level reliability diagnostics",
        "One row per stop, aggregated across the selected date range and filters. These are descriptive stop-level indicators, not trip composite scores."
    )
    source = db.get_reliability_source()
    selected_keys = filtered[["collection_date", "trip_id", "vehicle_id"]].drop_duplicates().copy()
    if not source.empty:
        source["collection_date"] = pd.to_datetime(source["collection_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        selected_keys["collection_date"] = pd.to_datetime(selected_keys["collection_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        source["trip_id"] = source["trip_id"].astype(str)
        selected_keys["trip_id"] = selected_keys["trip_id"].astype(str)
        source["vehicle_id"] = source["vehicle_id"].fillna("").astype(str)
        selected_keys["vehicle_id"] = selected_keys["vehicle_id"].fillna("").astype(str)
        source = source.merge(selected_keys, on=["collection_date", "trip_id", "vehicle_id"], how="inner")
    if source.empty:
        show_empty("Stop-level diagnostics are not available for these filters.")
        return

    source["stop_sequence"] = pd.to_numeric(source.stop_sequence, errors="coerce")
    agg = source.groupby(["stop_sequence", "stop_id", "stop_name"], dropna=True).agg(
        matched_arrival_observations=("delay_min", "count"),
        distinct_trips=("trip_id", "nunique"),
        mean_delay_min=("delay_min", "mean"),
        mean_absolute_delay_min=("delay_min", lambda x: x.abs().mean()),
        otp_5_percent=("delay_min", lambda x: x.dropna().abs().le(5).mean() * 100),
    ).reset_index().sort_values("stop_sequence")
    stop_labels = ["All"] + [
        f'{int(r.stop_sequence) if pd.notna(r.stop_sequence) else "—"} · {r.stop_name}'
        for _, r in agg.iterrows()
    ]
    selected_stop = st.selectbox("Bus stop", stop_labels, key="rel_stop")
    if selected_stop != "All":
        idx = stop_labels.index(selected_stop) - 1
        agg = agg.iloc[[idx]]
    display_cols = [
        "stop_sequence", "stop_name", "matched_arrival_observations", "distinct_trips",
        "mean_delay_min", "mean_absolute_delay_min", "otp_5_percent"
    ]
    st.dataframe(
        agg[display_cols].rename(columns={
            "stop_sequence": "Sequence", "stop_name": "Stop",
            "matched_arrival_observations": "Matched arrivals", "distinct_trips": "Trips",
            "mean_delay_min": "Mean delay (min)", "mean_absolute_delay_min": "Mean absolute delay (min)",
            "otp_5_percent": "OTP (%)"
        }),
        use_container_width=True, hide_index=True
    )
    with st.expander("How to interpret the stop-level table", expanded=False):
        st.markdown("""
        - **Matched arrivals:** number of GPS-derived arrival records contributing to that stop's statistics.
        - **Trips:** number of distinct bus trip IDs represented in those matched arrivals.
        - **Mean delay:** average signed arrival delay; a negative value means early arrival.
        - **Mean absolute delay:** average delay magnitude, regardless of whether the bus was early or late.
        - **OTP:** percentage of matched arrivals within ±5 minutes of the scheduled arrival.

        A larger matched-arrival count does not necessarily mean more distinct journeys. Use both the
        matched-arrival and trip counts to judge the amount of supporting data behind each stop's summary.
        """)

    with st.expander("Breakdown by weekday and operating period", expanded=False):
        detail_keys = filtered[
            ["collection_date", "trip_id", "vehicle_id", "day_of_week", "scheduled_period"]
        ].drop_duplicates().copy()
        detail_keys["collection_date"] = pd.to_datetime(detail_keys["collection_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        detail_keys["trip_id"] = detail_keys["trip_id"].astype(str)
        detail_keys["vehicle_id"] = detail_keys["vehicle_id"].fillna("").astype(str)
        detail_source = source.merge(detail_keys, on=["collection_date", "trip_id", "vehicle_id"], how="inner")
        detail = detail_source.groupby(
            ["day_of_week", "scheduled_period", "stop_sequence", "stop_id", "stop_name"], dropna=True
        ).agg(
            matched_arrival_observations=("delay_min", "count"),
            distinct_trips=("trip_id", "nunique"),
            mean_delay_min=("delay_min", "mean"),
            mean_absolute_delay_min=("delay_min", lambda x: x.abs().mean()),
            otp_5_percent=("delay_min", lambda x: x.dropna().abs().le(5).mean() * 100),
        ).reset_index()
        if day != "All":
            detail = detail[detail.day_of_week.astype(str) == day]
        if period != "All":
            detail = detail[detail.scheduled_period.astype(str) == period]
        if selected_stop != "All":
            detail = detail[detail.stop_name.astype(str) == selected_stop.split(" · ", 1)[1]]
        if not detail.empty:
            st.dataframe(detail.rename(columns={
                "day_of_week": "Day", "scheduled_period": "Scheduled period",
                "stop_sequence": "Sequence", "stop_name": "Stop",
                "matched_arrival_observations": "Matched arrivals", "distinct_trips": "Trips",
                "mean_delay_min": "Mean delay (min)", "mean_absolute_delay_min": "Mean absolute delay (min)",
                "otp_5_percent": "OTP (%)"
            }), use_container_width=True, hide_index=True)
        else:
            show_empty("No detailed stop breakdown is available for the selected filters.")

def historical_model_performance():
    section(
        "Prediction Model Performance",
        "HistGradientBoostingRegressor · next-stop delay prediction · recursive multi-stop forecasting."
    )
    st.markdown(
        '<div class="tr-note">One-step and recursive results describe different evaluation settings. '
        'Recursive performance is the primary operational reference; one-step performance is supplementary.</div>',
        unsafe_allow_html=True
    )
    one = REFERENCE_METRICS["one_step"]
    rec = REFERENCE_METRICS["recursive"]
    a, b = st.columns(2)
    with a:
        section("One-step final test")
        x1, x2, x3 = st.columns(3)
        with x1:
            kpi("MAE", f"{one['mae']:.4f} min")
        with x2:
            kpi("RMSE", f"{one['rmse']:.4f} min")
        with x3:
            kpi("R²", f"{one['r2']:.4f}")
    with b:
        section("Recursive fixed-origin evaluation")
        x1, x2, x3 = st.columns(3)
        with x1:
            kpi("MAE", f"{rec['mae']:.4f} min")
        with x2:
            kpi("RMSE", f"{rec['rmse']:.4f} min")
        with x3:
            kpi("R²", f"{rec['r2']:.4f}")
        st.caption(
            f"Bias {rec['bias']:+.4f} min · matched coverage {rec['coverage']:.2f}% · "
            f"{rec['matched_predictions']:,}/{rec['predicted_stops']:,} predicted stops matched"
        )

    with st.expander("What these results tell us", expanded=True):
        st.markdown(f"""
        **One-step test: the model performs well when predicting just the next stop.**

        - The MAE of **{one['mae']:.2f} minutes** means the average absolute error was under one minute.
        - The RMSE of **{one['rmse']:.2f} minutes** is higher than the MAE, indicating that some larger errors
          had a noticeable effect on the overall error.
        - The R² of **{one['r2']:.2f}** indicates that the model explained a substantial proportion of
          the variation in next-stop delay in this test set.

        **Recursive evaluation: accuracy weakens when predictions are extended across several stops.**

        - The MAE increases to **{rec['mae']:.2f} minutes**, around **{rec['mae']/one['mae']:.1f} times**
          the one-step MAE.
        - The RMSE increases to **{rec['rmse']:.2f} minutes**, showing that larger prediction errors become
          more influential in the multi-stop setting.
        - R² falls from **{one['r2']:.2f}** to **{rec['r2']:.2f}**. The model therefore explains much less
          of the variation when it must repeatedly use its own earlier predictions.

        **Operational interpretation:** the model is more dependable for short, next-stop estimates than
        for a long sequence of predictions. Error accumulation and changing traffic conditions are plausible
        contributors, but these metrics alone do not identify the cause.

        **Evaluation coverage:** only **{rec['matched_predictions']:,} of {rec['predicted_stops']:,}**
        predicted stops (**{rec['coverage']:.2f}%**) had eligible matched actual arrivals. The reported
        recursive metrics describe this matched subset, so the coverage limitation should be considered
        when interpreting performance.
        """)
        st.caption(
            f"The recursive bias is {rec['bias']:+.2f} minutes (predicted minus actual). "
            "Its negative sign indicates a small average underprediction of delay."
        )

    evaluation = load_forecast_evaluation()
    if evaluation.empty:
        show_empty(
            "Detailed evaluation charts are not available in the current dashboard data.",
            "The one-step and recursive summary metrics above are the completed reference evaluation results. "
            "The database does not currently contain the row-level actual-versus-predicted observations "
            "needed to draw the scatter, residual and horizon charts. This does not change or invalidate "
            "the reported summary metrics."
        )
        return

    evaluation["predicted_delay_min"] = pd.to_numeric(evaluation.predicted_delay_min, errors="coerce")
    evaluation["actual_delay_min"] = pd.to_numeric(evaluation.actual_delay_min, errors="coerce")
    evaluation = evaluation.dropna(subset=["predicted_delay_min", "actual_delay_min"])
    if evaluation.empty:
        show_empty("Forecast records exist, but no matched actual delay values are stored yet.")
        return

    ef1, ef2 = st.columns(2)
    with ef1:
        date_values = pd.to_datetime(evaluation.collection_date, errors="coerce").dt.date
        valid_dates = date_values.dropna()
        if len(valid_dates):
            eval_range = st.date_input(
                "Evaluation period", (valid_dates.min(), valid_dates.max()), key="model_eval_period"
            )
        else:
            eval_range = None
    with ef2:
        horizon_values = sorted(
            pd.to_numeric(evaluation.forecast_horizon, errors="coerce").dropna().astype(int).unique().tolist()
        )
        horizon_choice = st.selectbox(
            "Forecast horizon", ["All"] + horizon_values, key="model_eval_horizon"
        )
    if isinstance(eval_range, tuple) and len(eval_range) == 2:
        evaluation = evaluation[(date_values >= eval_range[0]) & (date_values <= eval_range[1])]
    if horizon_choice != "All":
        evaluation = evaluation[
            pd.to_numeric(evaluation.forecast_horizon, errors="coerce") == int(horizon_choice)
        ]
    if evaluation.empty:
        show_empty("No matched evaluation observations match these filters.")
        return

    evaluation["residual_min"] = evaluation.predicted_delay_min - evaluation.actual_delay_min
    left, right = st.columns(2)
    with left:
        section("Actual vs predicted delay")
        fig = px.scatter(
            evaluation, x="actual_delay_min", y="predicted_delay_min", color="forecast_horizon",
            labels={
                "actual_delay_min": "Actual delay (min)",
                "predicted_delay_min": "Predicted delay (min)",
                "forecast_horizon": "Forecast horizon"
            }
        )
        lo = min(evaluation.actual_delay_min.min(), evaluation.predicted_delay_min.min())
        hi = max(evaluation.actual_delay_min.max(), evaluation.predicted_delay_min.max())
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line={"dash": "dash", "color": "gray"})
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("How to interpret actual vs predicted delay", expanded=False):
            st.write(
                f"The dashed diagonal is perfect agreement. In this filtered view, the mean absolute error is "
                f"{(evaluation.predicted_delay_min - evaluation.actual_delay_min).abs().mean():.2f} minutes. "
                f"There are {len(evaluation):,} matched forecast-step outcomes. Points above the line are "
                "overpredictions and points below it are underpredictions; colour identifies the forecast horizon. "
                "Use the point spread around the diagonal to see whether errors widen at later horizons."
            )
    with right:
        section("Residual distribution")
        st.plotly_chart(
            px.histogram(
                evaluation, x="residual_min", nbins=30,
                labels={"residual_min": "Predicted − actual delay (min)"}
            ),
            use_container_width=True
        )
        with st.expander("How to interpret the residual distribution", expanded=False):
            st.write(
                f"For the currently filtered observations, the mean residual is {evaluation.residual_min.mean():+.2f} "
                f"minutes and the median residual is {evaluation.residual_min.median():+.2f} minutes. "
                "The distribution's concentration around zero indicates how often predictions were close to "
                "the observed delay. A long tail on either side represents occasional larger misses. Positive "
                "values mean overprediction; negative values mean underprediction."
            )

    horizon = evaluation.groupby("forecast_horizon").apply(
        lambda g: pd.Series({
            "MAE": (g.predicted_delay_min - g.actual_delay_min).abs().mean(),
            "RMSE": np.sqrt(((g.predicted_delay_min - g.actual_delay_min) ** 2).mean()),
            "Bias": (g.predicted_delay_min - g.actual_delay_min).mean(),
            "n": len(g),
        }),
        include_groups=False
    ).reset_index()
    section("Error by forecast horizon")
    st.plotly_chart(
        px.line(
            horizon, x="forecast_horizon", y=["MAE", "RMSE", "Bias"], markers=True,
            labels={
                "forecast_horizon": "Forecast horizon (stops)",
                "value": "Error (min)",
                "variable": "Metric"
            }
        ),
        use_container_width=True
    )
    with st.expander("How to interpret error by forecast horizon", expanded=False):
        st.write(
            "Look at how the error lines change as the horizon increases. If MAE and RMSE rise, predictions "
            "are becoming less accurate further along the route; if they remain broadly flat, error is not "
            "growing much over those horizons. The Bias line shows whether the model tends to over- or "
            "underpredict at particular horizons. Check the n column: a horizon supported by fewer matched "
            "stops may have a less stable error estimate."
        )
    st.dataframe(horizon, use_container_width=True, hide_index=True)

def historical_transfer_risk():
    section(
        "Transfer-Risk Assessment",
        "Empirical residual-exceedance methodology for nominal bus–MRT transfer opportunities."
    )
    risks = db.read_df("SELECT * FROM transfer_risk_estimates ORDER BY calculated_at_utc DESC")
    calibration = load_full_calibration()

    if calibration.empty:
        show_empty(
            "No residual calibration rows are currently imported into forecast_residual_calibration.",
            "The transfer-risk calculator requires a horizon-specific empirical residual pool. "
            "The dashboard will not substitute a normal distribution or invent a probability when calibration is missing."
        )
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("Calibration rows", f"{len(calibration):,}")
        with c2:
            kpi("Unique journeys", f"{calibration.journey_cluster.nunique():,}")
        with c3:
            kpi("Forecast horizons", f"{calibration.forecast_horizon.nunique():,}")
        st.caption(
            f"Calibration version(s): {', '.join(sorted(calibration.calibration_version.dropna().astype(str).unique()))}"
        )
        with st.expander("What the calibration data represents", expanded=False):
            st.write(
                "The calibration table contains historical arrival residuals grouped by stop and forecast horizon. "
                "These residuals form the empirical reference pool used to estimate how often bus arrival uncertainty "
                "could exceed the available transfer buffer. Calibration rows and unique journeys describe sample "
                "support; they are not passenger-level missed-connection outcomes."
            )

        by_h = calibration.groupby("forecast_horizon").agg(
            sample_count=("arrival_residual_min", "count"),
            journeys=("journey_cluster", "nunique"),
            mean_residual=("arrival_residual_min", "mean"),
            residual_sd=("arrival_residual_min", "std")
        ).reset_index()
        l, r = st.columns(2)
        with l:
            section("Residual distribution by horizon")
            st.plotly_chart(
                px.box(
                    calibration, x="forecast_horizon", y="arrival_residual_min",
                    labels={
                        "forecast_horizon": "Forecast horizon (stops)",
                        "arrival_residual_min": "Arrival residual (min)"
                    }
                ),
                use_container_width=True
            )
            with st.expander("How to interpret residuals by horizon", expanded=False):
                st.write(
                    "Each box summarises the empirical arrival-residual distribution at a forecast horizon. "
                    "The centre line is the median, the box spans the interquartile range, and points beyond "
                    "the whiskers indicate more extreme observations. Wider distributions indicate greater "
                    "historical forecast uncertainty. These are calibration residuals, not observed train-miss labels."
                )
        with r:
            section("Calibration sample support")
            st.plotly_chart(
                px.bar(
                    by_h, x="forecast_horizon", y="sample_count",
                    labels={
                        "forecast_horizon": "Forecast horizon (stops)",
                        "sample_count": "Residual observations"
                    },
                    hover_data=["journeys", "mean_residual", "residual_sd"]
                ),
                use_container_width=True
            )
            with st.expander("How to interpret calibration sample support", expanded=False):
                st.write(
                    "The bars show the number of residual observations available at each horizon. Hover details "
                    "include the number of distinct journey clusters and residual summary statistics. A larger "
                    "sample provides more empirical support, but does not automatically guarantee that the "
                    "calibration sample represents every operating condition."
                )
        st.dataframe(by_h, use_container_width=True, hide_index=True)

    if risks.empty:
        show_empty(
            "No transfer-risk estimates have been persisted yet.",
            "A forecast, nominal train departure opportunities, active walking assumptions and calibrated residual pool are all required."
        )
    else:
        st.divider()
        section("Stored transfer-risk estimates")
        f1, f2, f3 = st.columns(3)
        stops = ["All"] + sorted(risks.transfer_stop_name.dropna().astype(str).unique().tolist())
        with f1:
            stop = st.selectbox("Transfer point", stops, key="risk_stop_filter")

        risks["metadata"] = risks.assumptions_json.map(db.safe_json)
        risks["direction"] = risks.metadata.map(lambda x: str(x.get("direction_id", "Unknown")))
        risks["forecast_horizon"] = risks.metadata.map(lambda x: x.get("forecast_horizon"))
        risks["ci_lower_95"] = risks.metadata.map(lambda x: x.get("probability_ci_lower_95"))
        risks["ci_upper_95"] = risks.metadata.map(lambda x: x.get("probability_ci_upper_95"))
        risks["unique_journeys"] = risks.metadata.map(lambda x: x.get("calibration_unique_journeys"))
        risks["residual_pool_source"] = risks.metadata.map(lambda x: x.get("residual_pool_source"))

        direction_labels = {
            "All": "All directions",
            "0": "Kwasa Damansara → Kajang",
            "1": "Kajang → Kwasa Damansara",
        }
        direction_options = ["All"] + sorted(risks.direction.unique())
        with f2:
            direction = st.selectbox(
                "Train direction", direction_options,
                format_func=lambda value: direction_labels.get(str(value), f"Direction {value}"),
                key="risk_direction_filter"
            )
        with f3:
            buffer_min = st.number_input(
                "Maximum transfer buffer (min)", min_value=0.0, value=60.0,
                step=5.0, key="risk_buffer_filter"
            )

        if stop != "All":
            risks = risks[risks.transfer_stop_name == stop]
        if direction != "All":
            risks = risks[risks.direction == direction]
        risks = risks[pd.to_numeric(risks.transfer_buffer_min, errors="coerce").le(buffer_min)]
        risks["estimated_miss_probability"] = pd.to_numeric(risks.estimated_miss_probability, errors="coerce")
        risks["transfer_buffer_min"] = pd.to_numeric(risks.transfer_buffer_min, errors="coerce")
        risks["sample_count"] = pd.to_numeric(risks.sample_count, errors="coerce")
        probs = pd.to_numeric(risks.estimated_miss_probability, errors="coerce")

        x1, x2, x3 = st.columns(3)
        with x1:
            kpi("Scenarios", str(len(risks)))
        with x2:
            kpi("Mean estimated miss probability", fmt_percent(probs.mean()))
        with x3:
            kpi("Mean transfer buffer", fmt_minutes(risks.transfer_buffer_min.mean()))

        l, r = st.columns(2)
        with l:
            section("Transfer buffer vs estimated miss probability")
            st.plotly_chart(
                px.scatter(
                    risks, x="transfer_buffer_min", y="estimated_miss_probability",
                    color="transfer_stop_name", size="sample_count",
                    hover_data=["trip_id", "nominal_train_departure_local", "calibration_version"],
                    labels={
                        "transfer_buffer_min": "Transfer buffer (min)",
                        "estimated_miss_probability": "Estimated miss probability",
                        "transfer_stop_name": "Transfer point"
                    }
                ),
                use_container_width=True
            )
            with st.expander("How to interpret the transfer-buffer chart", expanded=False):
                st.write(
                    "Each point is a stored transfer scenario. The horizontal axis is the available time buffer "
                    "after accounting for the configured walk; the vertical axis is the empirical estimated "
                    "probability that arrival uncertainty exceeds that buffer. Points are coloured by transfer "
                    "point and sized by residual sample count. The estimate is conditional on the model residual "
                    "pool, nominal train departure and walking-time assumption."
                )
        with r:
            section("Pintu A / Pintu B comparison")
            compare = risks.groupby("transfer_stop_name").estimated_miss_probability.mean().reset_index()
            st.plotly_chart(
                px.bar(
                    compare, x="transfer_stop_name", y="estimated_miss_probability",
                    labels={
                        "transfer_stop_name": "Transfer point",
                        "estimated_miss_probability": "Mean conditional estimate"
                    }
                ),
                use_container_width=True
            )
            with st.expander("How to interpret the transfer-point comparison", expanded=False):
                st.write(
                    "The bars compare the mean estimated miss probability among the currently filtered stored "
                    "scenarios for each transfer point. Compare the number and type of scenarios as well as the "
                    "means; the groups may not contain identical dates, journeys, buffers or directions. This "
                    "is not a controlled comparison of the physical entrances."
                )

        table_columns = [
            "collection_date", "trip_id", "transfer_stop_name", "direction", "forecast_horizon",
            "predicted_platform_arrival_local", "nominal_train_departure_local", "walking_time_min",
            "transfer_buffer_min", "estimated_miss_probability", "ci_lower_95", "ci_upper_95",
            "sample_count", "unique_journeys", "residual_pool_source", "calibration_version"
        ]
        table = risks[table_columns].copy()
        table["estimated_miss_probability"] = table.estimated_miss_probability.map(fmt_percent)
        table["ci_lower_95"] = table.ci_lower_95.map(fmt_percent)
        table["ci_upper_95"] = table.ci_upper_95.map(fmt_percent)
        st.dataframe(
            table.rename(columns={
                "collection_date": "Date", "trip_id": "Trip", "transfer_stop_name": "Transfer point",
                "direction": "Direction", "forecast_horizon": "Horizon",
                "predicted_platform_arrival_local": "Platform arrival",
                "nominal_train_departure_local": "Nominal train departure",
                "walking_time_min": "Walk (min)", "transfer_buffer_min": "Buffer (min)",
                "estimated_miss_probability": "Estimated miss probability",
                "ci_lower_95": "95% CI lower", "ci_upper_95": "95% CI upper",
                "sample_count": "Residual n", "unique_journeys": "Journeys",
                "residual_pool_source": "Residual pool", "calibration_version": "Calibration"
            }),
            use_container_width=True, hide_index=True
        )
        with st.expander("How to read the transfer-risk table and confidence interval", expanded=False):
            st.write(
                "The transfer buffer is the time remaining between the predicted bus platform-arrival time "
                "and the nominal train departure after the configured walking time. The estimated miss "
                "probability is derived from the empirical residual pool. The 95% interval describes uncertainty "
                "in that empirical estimate under the stored method; it does not account for every possible "
                "source of operational or passenger variation. Residual n and Journeys indicate calibration "
                "sample support."
            )

    st.markdown(
        '<div class="tr-note">Validation boundary: probability estimates are conditional on nominal '
        'frequency-derived train departures and configured walking time. They are not independently verified '
        'passenger-level missed-train outcomes. A Brier score or observed-frequency calibration chart is shown '
        'only if independent evaluation outcomes are actually stored.</div>',
        unsafe_allow_html=True
    )

def technical_documentation():
    section(
        "Technical Documentation",
        "A concise overview of the methods and assumptions behind the T410 decision-support system."
    )

    with st.expander("1. System overview and data flow", expanded=True):
        st.markdown("""
        TransReliant combines transport data and contextual information to assess T410 feeder-bus
        reliability and estimate bus–MRT transfer risk.

        **Processing flow**

        1. GTFS Static supplies scheduled trips, stops and route geometry.
        2. GTFS-Realtime supplies vehicle-position observations.
        3. GPS observations are matched to scheduled stops.
        4. Matched data is combined with weather and calendar context.
        5. The delay model forecasts upcoming bus arrivals.
        6. The transfer-risk component compares predicted bus arrivals with nominal MRT departure opportunities.
        7. Results are stored in SQLite and displayed in the dashboard.

        The dashboard reads stored results. Live collection and forecasting run separately;
        refreshing this page does not generate new predictions.
        """)

    with st.expander("2. GPS matching and delay calculation"):
        st.markdown("""
        GPS observations are matched to stops in chronological order, while respecting the
        scheduled stop sequence. Each observation can be used only once per journey, and
        backward movement along the route is penalised. Some stops may remain unmatched,
        so matching coverage is reported separately.

        **Arrival delay**

        \\(D_i = A_i - S_i\\)

        - \\(A_i\\): GPS-derived estimated arrival time
        - \\(S_i\\): scheduled arrival time

        The arrival time is an estimate derived from GPS matching, not an independent
        physical ground-truth measurement.
        """)

    with st.expander("3. Historical service reliability"):
        st.markdown("""
        Reliability is assessed using four indicators:

        - **Schedule Adherence (SA):** reflects the magnitude of arrival delay.
        - **Travel-Time Consistency (TC):** reflects variation in travel time between adjacent stops.
        - **On-Time Performance (OTP):** percentage of matched arrivals within ±5 minutes of schedule.
        - **Delay Consistency (DC):** reflects variation in arrival delay.

        Each indicator is normalised using its trip-level 90th-percentile reference.
        The composite index gives each component an equal weight:

        \\(RI = 100 \\times (0.25SA + 0.25TC + 0.25OTP + 0.25DC)\\)

        The resulting score ranges from 0 to 100. It is a comparative reliability index,
        not a probability.
        """)

    with st.expander("4. Delay forecasting and dependability"):
        st.markdown("""
        **Model:** HistGradientBoostingRegressor  
        **Target:** arrival delay in minutes.

        - **One-step evaluation** predicts the next stop using observed input features.
        - **Recursive forecasting** predicts several upcoming stops, feeding earlier predictions
          into later steps.

        Recursive forecasts use scheduled coordinates for future locations, hold the latest
        observed speed and weather constant, derive bearing from scheduled coordinates, and
        carry the previous predicted delay into the next step.

        **Reference evaluation results**

        """)
        one = REFERENCE_METRICS["one_step"]
        rec = REFERENCE_METRICS["recursive"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**One-step final test**")
            st.write(f"MAE: {one['mae']:.4f} min · RMSE: {one['rmse']:.4f} min")
            st.write(f"R²: {one['r2']:.4f}")
        with c2:
            st.markdown("**Recursive fixed-origin evaluation**")
            st.write(f"MAE: {rec['mae']:.4f} min · RMSE: {rec['rmse']:.4f} min")
            st.write(f"R²: {rec['r2']:.4f}")
            st.caption(
                f"Bias: {rec['bias']:+.4f} min · matched coverage: {rec['coverage']:.2f}% "
                f"({rec['matched_predictions']:,}/{rec['predicted_stops']:,} stops)"
            )
        st.caption(
            "These are different evaluation settings. Recursive results are the more relevant "
            "reference for multi-stop operation."
        )
        st.markdown("""
        **Forecast dependability** is the percentage of historical recursive predictions at the
        same stop and forecast horizon that were within ±2 minutes of the GPS-derived arrival estimate.
        It describes historical performance and does not guarantee the accuracy of a current forecast.
        """)

    with st.expander("5. MRT transfer-risk estimation and limitations"):
        st.markdown("""
        The calculator estimates the proportion of historical bus-arrival
        residuals that exceed the available transfer buffer.

        **Residual**
        """)

        st.latex(r"e_i = A_i^{\text{actual}} - A_i^{\text{predicted}}")

        st.markdown("""
    A positive residual means the bus arrived later than predicted.
    The calculation uses same-stop and same-horizon residuals where
    sample support is sufficient; otherwise, it may use a route-wide
    pool for the same horizon.

    **Key assumptions**

    - At least 30 residual observations and 20 unique journeys are required.
    - Assumed walking time is 2 minutes for Pintu A and 4 minutes for Pintu B.
    - MRT departures are estimated from nominal service frequency;
      live train positions or departures are not tracked.
    - The 95% interval represents uncertainty in the empirical estimate.

    The result is conditional on the bus forecast, historical residual
    sample, assumed train departures and walking time. It is not an
    independently verified passenger-level missed-connection probability.

    **Documented analysis periods:** calibration from 28 September–2 October
    2026; later-period evaluation from 2–5 November 2026.
    """)

# -----------------------------------------------------------------------------
# Page dispatch
# -----------------------------------------------------------------------------
if page == "Forecasting":
    render_forecasting()
elif page == "Historical Assessment / Bus Service Reliability":
    historical_reliability()
elif page == "Historical Assessment / Prediction Model Performance":
    historical_model_performance()
elif page == "Historical Assessment / Transfer-Risk Assessment":
    historical_transfer_risk()
elif page == "Technical Documentation":
    technical_documentation()

st.divider()
st.caption("TransReliant · T410 only · Research decision-support prototype · Historical arrival basis: GPS-derived estimated arrival proxy")
