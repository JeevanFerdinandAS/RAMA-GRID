"""
RamaGrid - Energy Meter Anomaly Dashboard
-----------------------------------------
Run:      streamlit run dashboard.py
Install:  pip install streamlit pandas numpy scikit-learn altair streamlit-autorefresh

Data sources (pick in the sidebar):
  * Simulated meters - built-in generator, new readings arrive on every refresh
  * CSV file         - re-read from disk on EVERY refresh (no caching).
                       Columns: timestamp, meter_id, voltage, current[, power_kw]
"""

import html as _html
import os
import random
import time
from urllib.parse import quote

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest

try:
    from streamlit_autorefresh import st_autorefresh

    HAS_AUTOREFRESH = True
except ImportError:  # falls back to sleep + rerun at the end of the script
    HAS_AUTOREFRESH = False

st.set_page_config(
    page_title="RamaGrid",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
COLUMNS = ["timestamp", "meter_id", "voltage", "current", "power_kw"]
FEATURES = ["voltage", "current", "power_kw"]
METERS = [f"MTR-{101 + i}" for i in range(6)]
BASE_CURRENT = {"MTR-101": 12, "MTR-102": 18, "MTR-103": 9,
                "MTR-104": 24, "MTR-105": 15, "MTR-106": 20}
MAX_ROWS = 3000
PALETTE = ["#a78bfa", "#f472b6", "#34d399", "#fbbf24", "#60a5fa", "#fb7185",
           "#2dd4bf", "#fb923c"]

PAGES = {
    "Overview": {
        "icon": "🏠", "bg1": "#0b0618", "bg2": "#1b0b36",
        "accent": "#a78bfa", "accent2": "#f472b6",
        "glow1": "rgba(139,92,246,.30)", "glow2": "rgba(236,72,153,.20)",
        "sub": "Fleet-wide health of every connected energy meter.",
    },
    "Live Readings": {
        "icon": "📈", "bg1": "#04110d", "bg2": "#0a2a20",
        "accent": "#34d399", "accent2": "#a3e635",
        "glow1": "rgba(16,185,129,.28)", "glow2": "rgba(132,204,22,.16)",
        "sub": "Voltage, current and power streaming in from each meter.",
    },
    "Anomaly Detection": {
        "icon": "🚨", "bg1": "#150509", "bg2": "#2e0b17",
        "accent": "#fb7185", "accent2": "#fbbf24",
        "glow1": "rgba(244,63,94,.28)", "glow2": "rgba(245,158,11,.18)",
        "sub": "Isolation Forest outliers plus your hard threshold limits.",
    },
    "Data & Setup": {
        "icon": "⚙️", "bg1": "#120a03", "bg2": "#2a1707",
        "accent": "#fbbf24", "accent2": "#fb923c",
        "glow1": "rgba(245,158,11,.26)", "glow2": "rgba(234,88,12,.18)",
        "sub": "Where the readings come from and how to connect your own.",
    },
}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def md(s: str) -> None:
    """Render HTML. Lines are stripped and joined so markdown never turns
    indented HTML into a code block."""
    st.markdown("".join(line.strip() for line in s.splitlines()),
                unsafe_allow_html=True)


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def do_rerun() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:  # very old Streamlit
        st.experimental_rerun()


def fmt(v) -> str:
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, (float, np.floating)):
        return "—" if np.isnan(v) else f"{v:,.2f}"
    return str(v)


def net_svg(color: str, seed: int) -> str:
    """Background of glowing nodes joined by lines (machine-connection look)."""
    rnd = random.Random(seed)
    w, h = 1400, 900
    pts = [(rnd.randint(30, w - 30), rnd.randint(30, h - 30)) for _ in range(42)]
    lines, dots = [], []
    for x, y in pts:
        near = sorted(range(len(pts)),
                      key=lambda j: (pts[j][0] - x) ** 2 + (pts[j][1] - y) ** 2)[1:3]
        for j in near:
            x2, y2 = pts[j]
            lines.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}"/>')
        dots.append(f'<circle cx="{x}" cy="{y}" r="3.2"/>')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
        f'<g stroke="{color}" stroke-opacity="0.16" stroke-width="1">{"".join(lines)}</g>'
        f'<g fill="{color}" fill-opacity="0.5">{"".join(dots)}</g></svg>'
    )
    return "data:image/svg+xml;utf8," + quote(svg)


# ----------------------------------------------------------------------------
# Data layer  (this is what makes the readings update)
# ----------------------------------------------------------------------------
def simulate_readings(ts: pd.Timestamp, anomaly_rate: float = 0.04) -> pd.DataFrame:
    rows = []
    for m in METERS:
        v = np.random.normal(230, 2.5)
        i = max(0.5, np.random.normal(BASE_CURRENT[m], 1.2))
        if np.random.rand() < anomaly_rate:
            kind = np.random.choice(["spike", "sag", "surge"])
            if kind == "spike":
                v += np.random.uniform(25, 40)
            elif kind == "sag":
                v -= np.random.uniform(30, 50)
            else:
                i *= np.random.uniform(1.8, 2.6)
        pf = np.random.uniform(0.92, 0.99)
        rows.append({"timestamp": ts, "meter_id": m, "voltage": round(v, 2),
                     "current": round(i, 2), "power_kw": round(v * i * pf / 1000, 3)})
    return pd.DataFrame(rows, columns=COLUMNS)


def seed_history(interval: int, ticks: int = 40) -> pd.DataFrame:
    now = pd.Timestamp.now().floor("s")
    frames = [simulate_readings(now - pd.Timedelta(seconds=(ticks - k) * interval))
              for k in range(ticks)]
    return pd.concat(frames, ignore_index=True)


def load_csv(path: str) -> pd.DataFrame:
    """Always re-reads the file from disk - never cached."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in ("timestamp", "meter_id", "voltage", "current")
               if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing column(s): {', '.join(missing)}")
    if "power_kw" not in df.columns:
        df["power_kw"] = df["voltage"] * df["current"] / 1000
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].dt.tz is not None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    for c in ("voltage", "current", "power_kw"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=FEATURES)
    return df[COLUMNS].tail(MAX_ROWS).reset_index(drop=True)


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("data", pd.DataFrame(columns=COLUMNS))
    ss.setdefault("last_fetch", 0.0)
    ss.setdefault("active_source", None)


def update_data(source: str, csv_path: str, interval: int, live_on: bool):
    """Runs on EVERY rerun. Returns an error string or None."""
    ss = st.session_state
    err = None
    if ss.active_source != source:
        ss.active_source = source
        ss.data = pd.DataFrame(columns=COLUMNS)
        ss.last_fetch = 0.0

    if source == "CSV file":
        try:
            ss.data = load_csv(csv_path)
        except FileNotFoundError:
            err = f"File not found: {csv_path}"
        except Exception as e:  # noqa: BLE001
            err = str(e)
    else:
        if ss.data.empty:
            ss.data = seed_history(interval)
            ss.last_fetch = time.time()
        elif live_on and time.time() - ss.last_fetch >= interval * 0.9:
            new = simulate_readings(pd.Timestamp.now().floor("s"))
            ss.data = (pd.concat([ss.data, new], ignore_index=True)
                       .tail(MAX_ROWS).reset_index(drop=True))
            ss.last_fetch = time.time()
    return err


# ----------------------------------------------------------------------------
# Anomaly detection
# ----------------------------------------------------------------------------
def detect(df, window, contamination, v_min, v_max, i_max, p_max) -> pd.DataFrame:
    d = df.tail(int(window)).copy()
    d["anomaly_score"] = np.nan
    d["flag_model"] = False

    # One Isolation Forest per meter, so a 24 A meter isn't an "outlier"
    # just because a 9 A meter exists.
    for _, g in d.groupby("meter_id"):
        if len(g) < 20:
            continue
        X = g[FEATURES].astype(float)
        model = IsolationForest(n_estimators=100, contamination=contamination,
                                random_state=42).fit(X)
        d.loc[g.index, "flag_model"] = model.predict(X) == -1
        d.loc[g.index, "anomaly_score"] = (-model.score_samples(X)).round(3)

    d["flag_voltage"] = (d["voltage"] < v_min) | (d["voltage"] > v_max)
    d["flag_current"] = d["current"] > i_max
    d["flag_power"] = d["power_kw"] > p_max
    d["is_anomaly"] = d[["flag_model", "flag_voltage",
                         "flag_current", "flag_power"]].any(axis=1)

    reason = (
        d["flag_model"].map({True: "Isolation Forest outlier; ", False: ""})
        + d["flag_voltage"].map({True: "Voltage out of range; ", False: ""})
        + d["flag_current"].map({True: "Current above limit; ", False: ""})
        + d["flag_power"].map({True: "Power above limit; ", False: ""})
    )
    d["reason"] = reason.str.rstrip("; ").replace("", "—")
    d["status"] = np.where(d["is_anomaly"], "⚠ ANOMALY", "● Normal")
    return d


# ----------------------------------------------------------------------------
# UI building blocks
# ----------------------------------------------------------------------------
def build_css(theme: dict, page_index: int) -> str:
    svg = net_svg(theme["accent"], seed=7 + page_index * 11)
    bg = (
        f'url("{svg}"), '
        "repeating-linear-gradient(0deg, rgba(255,255,255,.022) 0 1px, transparent 1px 56px), "
        "repeating-linear-gradient(90deg, rgba(255,255,255,.022) 0 1px, transparent 1px 56px), "
        f"radial-gradient(900px 520px at 8% -8%, {theme['glow1']}, transparent 60%), "
        f"radial-gradient(800px 520px at 100% 0%, {theme['glow2']}, transparent 55%), "
        f"linear-gradient(160deg, {theme['bg1']}, {theme['bg2']})"
    )
    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp {font-family:'Inter',-apple-system,'Segoe UI',sans-serif;}
.stApp {background: __BG__; background-size: cover, auto, auto, auto, auto, auto; background-repeat: no-repeat; background-attachment: fixed; color:#e5e7eb;}
.block-container {padding-top:2.2rem; max-width:1280px;}
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"] {background:transparent;}
h1,h2,h3,h4 {color:#fff; letter-spacing:-.01em;}
[data-testid="stSidebar"] {background:linear-gradient(180deg, rgba(9,7,18,.94), rgba(9,7,18,.84)); backdrop-filter:blur(14px); border-right:1px solid __ACCENT_A__;}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p {color:#e5e7eb;}
.brand {display:flex; align-items:center; gap:.75rem; margin:.2rem 0 1.1rem 0;}
.brand .logo {width:42px; height:42px; border-radius:12px; background:linear-gradient(135deg,__ACCENT__,__ACCENT2__); display:grid; place-items:center; font-size:1.3rem; box-shadow:0 0 22px __ACCENT_C__;}
.brand .name {font-weight:800; font-size:1.3rem; color:#fff; line-height:1.1;}
.brand .tag {font-size:.68rem; color:#9ca3af; letter-spacing:.12em; text-transform:uppercase;}
.side-h {margin:1.1rem 0 .4rem 0; font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:__ACCENT__;}
[data-testid="stSidebar"] div[role="radiogroup"] {gap:.4rem;}
[data-testid="stSidebar"] div[role="radiogroup"] > label {background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); border-radius:12px; padding:.65rem .9rem; width:100%; transition:all .15s ease; cursor:pointer;}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {border-color:__ACCENT_A__; background:rgba(255,255,255,.08);}
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {display:none;}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {background:linear-gradient(90deg,__ACCENT_B__,__ACCENT2_B__); border-color:__ACCENT__; box-shadow:0 0 18px __ACCENT_C__;}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {color:#fff; font-weight:700;}
[data-testid="stNumberInput"] div[data-baseweb="input"], [data-testid="stNumberInput"] div[data-baseweb="base-input"], [data-testid="stTextInput"] div[data-baseweb="input"], [data-testid="stTextInput"] div[data-baseweb="base-input"] {background:rgba(0,0,0,.45) !important; border-radius:10px !important;}
[data-testid="stNumberInput"] div[data-baseweb="input"], [data-testid="stTextInput"] div[data-baseweb="input"] {border:1px solid __ACCENT_A__ !important;}
input, textarea {color:#f8fafc !important; -webkit-text-fill-color:#f8fafc !important; background:transparent !important; caret-color:__ACCENT__; font-weight:600;}
[data-testid="stNumberInput"] button {background:rgba(255,255,255,.08) !important; color:#f8fafc !important; border:none !important;}
[data-testid="stNumberInput"] button:hover {background:__ACCENT_B__ !important;}
div[data-baseweb="select"] > div {background:rgba(0,0,0,.45) !important; border:1px solid __ACCENT_A__ !important; border-radius:10px !important; color:#f8fafc !important;}
div[data-baseweb="select"] span, div[data-baseweb="select"] div {color:#f8fafc;}
ul[role="listbox"] {background:#14101f !important;}
li[role="option"] {color:#f8fafc !important;}
li[role="option"]:hover {background:__ACCENT_B__ !important;}
div[data-baseweb="slider"] div[role="slider"] {background:__ACCENT__ !important; box-shadow:0 0 12px __ACCENT_C__;}
.page-title {font-size:2.1rem; font-weight:800; letter-spacing:-.02em; background:linear-gradient(90deg,#fff,__ACCENT__ 70%,__ACCENT2__); -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; line-height:1.15;}
.page-sub {color:#9ca3af; margin:.2rem 0 1.1rem 0;}
.rg-status {display:flex; align-items:center; gap:.8rem; flex-wrap:wrap; padding:.85rem 1.1rem; border-radius:14px; background:linear-gradient(90deg,__ACCENT_B__,__ACCENT2_B__); border:1px solid __ACCENT_A__; color:#fff; font-weight:700; letter-spacing:.03em; margin-bottom:1.1rem; backdrop-filter:blur(8px);}
.rg-status .dot {width:11px; height:11px; border-radius:50%; background:currentColor; animation:rgpulse 1.6s infinite;}
.rg-status .detail {margin-left:auto; font-weight:500; color:#d1d5db; font-size:.85rem; letter-spacing:0;}
@keyframes rgpulse {0%{box-shadow:0 0 0 0 currentColor;} 70%{box-shadow:0 0 0 10px transparent;} 100%{box-shadow:0 0 0 0 transparent;}}
.kpi {background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.09); border-radius:16px; padding:1rem 1.15rem; backdrop-filter:blur(8px); position:relative; overflow:hidden; margin-bottom:.9rem;}
.kpi:before {content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background:linear-gradient(180deg,__ACCENT__,__ACCENT2__);}
.kpi .lbl {font-size:.7rem; letter-spacing:.1em; text-transform:uppercase; color:#9ca3af;}
.kpi .val {font-size:1.85rem; font-weight:800; color:#fff; line-height:1.25;}
.kpi .sub {font-size:.78rem; color:#9ca3af;}
.section-h {font-size:1.05rem; font-weight:700; color:#fff; margin:1.2rem 0 .6rem 0;}
.rg-wrap {max-height:460px; overflow:auto; border:1px solid rgba(255,255,255,.1); border-radius:14px; background:rgba(8,6,16,.6); backdrop-filter:blur(8px);}
table.rg {width:100%; border-collapse:collapse; font-size:.86rem;}
table.rg th {position:sticky; top:0; background:rgba(16,12,30,.97); color:__ACCENT__; text-align:left; padding:.65rem .85rem; font-weight:700; letter-spacing:.06em; font-size:.72rem; text-transform:uppercase; border-bottom:1px solid __ACCENT_A__;}
table.rg td {padding:.55rem .85rem; color:#e5e7eb; border-bottom:1px solid rgba(255,255,255,.05);}
table.rg tr:hover td {background:rgba(255,255,255,.04);}
table.rg tr.bad td {background:rgba(244,63,94,.13); color:#fff;}
table.rg tr.bad td:first-child {box-shadow:inset 3px 0 0 #fb7185;}
.stTabs [data-baseweb="tab-list"] {gap:.4rem;}
.stTabs [data-baseweb="tab"] {background:rgba(255,255,255,.05); border-radius:10px; padding:.4rem 1rem; color:#e5e7eb;}
.stTabs [aria-selected="true"] {background:linear-gradient(90deg,__ACCENT_B__,__ACCENT2_B__); color:#fff;}
.stDownloadButton button, .stButton button {background:linear-gradient(90deg,__ACCENT_B__,__ACCENT2_B__); color:#fff; border:1px solid __ACCENT_A__; border-radius:10px; font-weight:600;}
.stDownloadButton button:hover, .stButton button:hover {border-color:__ACCENT__; color:#fff;}
</style>
"""
    tokens = {
        "__BG__": bg,
        "__ACCENT2_B__": rgba(theme["accent2"], 0.16),
        "__ACCENT_A__": rgba(theme["accent"], 0.35),
        "__ACCENT_B__": rgba(theme["accent"], 0.22),
        "__ACCENT_C__": rgba(theme["accent"], 0.30),
        "__ACCENT2__": theme["accent2"],
        "__ACCENT__": theme["accent"],
    }
    for k, v in tokens.items():
        css = css.replace(k, v)
    return css


def kpi(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="kpi"><div class="lbl">{_html.escape(label)}</div>'
            f'<div class="val">{_html.escape(value)}</div>'
            f'<div class="sub">{_html.escape(sub)}</div></div>')


def status_banner(df, err, source, live_on, interval) -> None:
    now = pd.Timestamp.now()
    if err:
        color, title = "#ef4444", "LIVE DATA CONNECTION: OFFLINE"
        detail = err
    elif df.empty:
        color, title = "#f59e0b", "LIVE DATA CONNECTION: WAITING FOR DATA"
        detail = "No readings received yet"
    else:
        last = df["timestamp"].max()
        age = max(0, int((now - last).total_seconds()))
        detail = f"Last reading {last.strftime('%H:%M:%S')} · {len(df):,} readings loaded"
        if source == "CSV file" and age > max(60, 5 * interval):
            color, title = "#f59e0b", "LIVE DATA CONNECTION: NO NEW READINGS"
            detail = (f"Newest reading is {age // 60} min old - "
                      "is something still writing to the CSV?")
        elif not live_on:
            color, title = "#f59e0b", "LIVE DATA CONNECTION: PAUSED"
        else:
            color, title = "#22c55e", "LIVE DATA CONNECTION: ONLINE"
    md(f'<div class="rg-status"><span class="dot" style="color:{color}"></span>'
       f'<span>{title}</span><span class="detail">{_html.escape(detail)}</span></div>')


def render_table(df: pd.DataFrame, columns, max_rows: int = 150) -> None:
    """Dark-theme HTML table. columns = [(key, label), ...]."""
    d = df.head(max_rows)
    head = "".join(f"<th>{_html.escape(lbl)}</th>" for _, lbl in columns)
    body = []
    for _, r in d.iterrows():
        cls = ' class="bad"' if bool(r.get("is_anomaly", False)) else ""
        tds = "".join(f"<td>{_html.escape(fmt(r[k]))}</td>" for k, _ in columns)
        body.append(f"<tr{cls}>{tds}</tr>")
    if not body:
        body = [f'<tr><td colspan="{len(columns)}">No rows to show.</td></tr>']
    md(f'<div class="rg-wrap"><table class="rg"><thead><tr>{head}</tr></thead>'
       f'<tbody>{"".join(body)}</tbody></table></div>')


def style_chart(chart: alt.Chart) -> alt.Chart:
    return (chart.configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#cbd5e1", titleColor="#cbd5e1",
                            gridColor="rgba(255,255,255,0.07)",
                            domainColor="rgba(255,255,255,0.18)")
            .configure_legend(labelColor="#e2e8f0", titleColor="#e2e8f0"))


def line_chart(d: pd.DataFrame, y: str, title: str, height: int = 320):
    d = d[["timestamp", "meter_id", y, "is_anomaly"]]
    meters = sorted(d["meter_id"].unique())
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(meters))]
    tip = ["meter_id:N", alt.Tooltip("timestamp:T", format="%H:%M:%S"), f"{y}:Q"]
    lines = alt.Chart(d).mark_line(strokeWidth=2, interpolate="monotone").encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y(f"{y}:Q", title=title, scale=alt.Scale(zero=False)),
        color=alt.Color("meter_id:N", scale=alt.Scale(domain=meters, range=colors),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=tip,
    )
    bad = alt.Chart(d[d["is_anomaly"]]).mark_point(
        shape="diamond", size=120, filled=True, color="#fb7185",
        stroke="white", strokeWidth=1,
    ).encode(x="timestamp:T", y=f"{y}:Q", tooltip=tip)
    return style_chart((lines + bad).properties(height=height))


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
init_state()

with st.sidebar:
    md('<div class="brand"><div class="logo">⚡</div><div>'
       '<div class="name">RamaGrid</div><div class="tag">Meter Intelligence</div>'
       '</div></div>')
    page = st.radio("Navigation", list(PAGES.keys()),
                    format_func=lambda p: f"{PAGES[p]['icon']}  {p}",
                    label_visibility="collapsed")

    md('<div class="side-h">Live feed</div>')
    live_on = st.toggle("Live updates", value=True)
    interval = st.slider("Refresh every (seconds)", 2, 60, 5)
    source = st.selectbox("Data source", ["Simulated meters", "CSV file"])
    csv_path = "readings.csv"
    if source == "CSV file":
        csv_path = st.text_input("CSV path", value="readings.csv")

    md('<div class="side-h">Detection settings</div>')
    window = st.number_input("Analysis window (rows)", min_value=100,
                             max_value=MAX_ROWS, value=600, step=50)
    contamination = st.slider("Expected anomaly rate", 0.01, 0.30, 0.05, 0.01)
    v_min = st.number_input("Min voltage (V)", value=207.0, step=1.0)
    v_max = st.number_input("Max voltage (V)", value=253.0, step=1.0)
    i_max = st.number_input("Max current (A)", value=35.0, step=1.0)
    p_max = st.number_input("Max power (kW)", value=8.0, step=0.5)

theme = PAGES[page]
md(build_css(theme, list(PAGES).index(page)))

# 1) trigger a rerun on a timer  2) pull fresh data on every rerun
if live_on and HAS_AUTOREFRESH:
    st_autorefresh(interval=int(interval * 1000), key="rg_autorefresh")

err = update_data(source, csv_path, interval, live_on)
df = st.session_state.data

md(f'<div class="page-title">{_html.escape(page)}</div>'
   f'<div class="page-sub">{_html.escape(theme["sub"])}</div>')
status_banner(df, err, source, live_on, interval)

if df.empty:
    st.info("Waiting for readings. Check the data source in the sidebar.")
else:
    det = detect(df, window, contamination, v_min, v_max, i_max, p_max)
    latest = det.sort_values("timestamp").groupby("meter_id").tail(1)
    latest = latest.sort_values("meter_id")
    n_bad = int(det["is_anomaly"].sum())

    # ---------------------------------------------------------------- Overview
    if page == "Overview":
        c = st.columns(4)
        c[0].markdown(kpi("Readings analysed", f"{len(det):,}", "in current window"),
                      unsafe_allow_html=True)
        c[1].markdown(kpi("Active meters", str(latest["meter_id"].nunique()),
                          "reporting now"), unsafe_allow_html=True)
        c[2].markdown(kpi("Anomalies flagged", f"{n_bad:,}",
                          f"{n_bad / max(len(det), 1):.1%} of readings"),
                      unsafe_allow_html=True)
        c[3].markdown(kpi("Avg voltage", f"{det['voltage'].mean():.1f} V",
                          "across all meters"), unsafe_allow_html=True)
        c = st.columns(3)
        c[0].markdown(kpi("Total load now", f"{latest['power_kw'].sum():.2f} kW",
                          "sum of latest meter readings"), unsafe_allow_html=True)
        c[1].markdown(kpi("Peak power", f"{det['power_kw'].max():.2f} kW",
                          "highest reading in window"), unsafe_allow_html=True)
        c[2].markdown(kpi("Meters in alert", str(int(latest["is_anomaly"].sum())),
                          "latest reading flagged"), unsafe_allow_html=True)

        md('<div class="section-h">Power draw over time</div>')
        st.altair_chart(line_chart(det, "power_kw", "Power (kW)"), theme=None)

        md('<div class="section-h">Meter status</div>')
        render_table(latest, [("meter_id", "Meter"), ("voltage", "Voltage (V)"),
                              ("current", "Current (A)"), ("power_kw", "Power (kW)"),
                              ("status", "Status")])

    # ------------------------------------------------------------ Live Readings
    elif page == "Live Readings":
        all_meters = sorted(det["meter_id"].unique())
        chosen = st.multiselect("Meters", all_meters, default=all_meters)
        view = det[det["meter_id"].isin(chosen)]
        if view.empty:
            st.info("Select at least one meter.")
        else:
            t1, t2, t3 = st.tabs(["Voltage", "Current", "Power"])
            with t1:
                st.altair_chart(line_chart(view, "voltage", "Voltage (V)"), theme=None)
            with t2:
                st.altair_chart(line_chart(view, "current", "Current (A)"), theme=None)
            with t3:
                st.altair_chart(line_chart(view, "power_kw", "Power (kW)"), theme=None)
            md('<div class="section-h">Latest readings</div>')
            recent = view.sort_values("timestamp", ascending=False)
            render_table(recent, [("timestamp", "Time"), ("meter_id", "Meter"),
                                  ("voltage", "Voltage (V)"), ("current", "Current (A)"),
                                  ("power_kw", "Power (kW)"), ("status", "Status")],
                         max_rows=60)

    # --------------------------------------------------------- Anomaly Detection
    elif page == "Anomaly Detection":
        by_model = int(det["flag_model"].sum())
        by_limit = int((det["flag_voltage"] | det["flag_current"] | det["flag_power"]).sum())
        c = st.columns(3)
        c[0].markdown(kpi("Anomalies flagged", f"{n_bad:,}",
                          f"{n_bad / max(len(det), 1):.1%} of window"),
                      unsafe_allow_html=True)
        c[1].markdown(kpi("Isolation Forest", f"{by_model:,}", "statistical outliers"),
                      unsafe_allow_html=True)
        c[2].markdown(kpi("Limit breaches", f"{by_limit:,}", "voltage / current / power"),
                      unsafe_allow_html=True)

        bad_df = det[det["is_anomaly"]].sort_values("timestamp", ascending=False)
        if bad_df.empty:
            st.success("No anomalies in the current window.")
        else:
            md('<div class="section-h">Anomalies by meter</div>')
            counts = bad_df.groupby("meter_id").size().reset_index(name="anomalies")
            bars = alt.Chart(counts).mark_bar(
                cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=theme["accent"],
            ).encode(x=alt.X("meter_id:N", title=None, axis=alt.Axis(labelAngle=0)),
                     y=alt.Y("anomalies:Q", title="Anomalies"),
                     tooltip=["meter_id:N", "anomalies:Q"]).properties(height=240)
            st.altair_chart(style_chart(bars), theme=None)

            md('<div class="section-h">Flagged readings</div>')
            render_table(bad_df, [("timestamp", "Time"), ("meter_id", "Meter"),
                                  ("voltage", "Voltage (V)"), ("current", "Current (A)"),
                                  ("power_kw", "Power (kW)"),
                                  ("anomaly_score", "Score"), ("reason", "Why flagged")],
                         max_rows=200)
            export = bad_df[["timestamp", "meter_id", "voltage", "current",
                             "power_kw", "anomaly_score", "reason"]]
            st.download_button("Download anomalies (CSV)",
                               data=export.to_csv(index=False).encode("utf-8"),
                               file_name="ramagrid_anomalies.csv", mime="text/csv")

    # ------------------------------------------------------------- Data & Setup
    else:
        md('<div class="section-h">How readings update</div>')
        st.markdown(
            f"- **Source:** {source}\n"
            f"- **Refresh:** every {interval}s "
            f"({'streamlit-autorefresh' if HAS_AUTOREFRESH else 'sleep + rerun fallback - install streamlit-autorefresh for smoother updates'})\n"
            f"- **Rows held in memory:** {len(df):,} (max {MAX_ROWS:,})\n"
            f"- **Newest reading:** {df['timestamp'].max().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        md('<div class="section-h">Connect your own meters (CSV)</div>')
        st.code("timestamp,meter_id,voltage,current,power_kw\n"
                "2026-12-13 14:05:01,MTR-101,231.4,12.3,2.71\n"
                "2026-12-13 14:05:01,MTR-102,229.8,17.9,3.90",
                language="text")
        st.caption("power_kw is optional - it is computed from voltage x current if missing. "
                   "The file is re-read on every refresh, so anything that appends rows "
                   "to it shows up automatically.")
        if source == "Simulated meters" and st.button("Reset collected readings"):
            st.session_state.data = pd.DataFrame(columns=COLUMNS)
            do_rerun()

# Fallback when streamlit-autorefresh isn't installed
if live_on and not HAS_AUTOREFRESH:
    time.sleep(interval)
    do_rerun()
