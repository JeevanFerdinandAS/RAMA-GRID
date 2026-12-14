import os
import html
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from math import gcd, cos, pi


def ramanujan_sum(q, n):
    """Return the classical integer Ramanujan sum c_q(n)."""
    q = int(q)
    n = int(n)
    if q < 1:
        raise ValueError("q must be a positive integer")
    total = sum(
        cos(2 * pi * k * n / q)
        for k in range(1, q + 1)
        if gcd(k, q) == 1
    )
    nearest = round(total)
    return int(nearest) if abs(total - nearest) < 1e-9 else float(total)


def ramanujan_pattern_analysis(energy_values):
    """Compare a demeaned energy signal with Ramanujan-sum bases."""
    values = np.asarray(energy_values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 8:
        return pd.DataFrame()

    signal = values - np.mean(values)
    signal_norm = np.linalg.norm(signal)
    if signal_norm < 1e-10:
        return pd.DataFrame()

    rows = []
    for q in range(2, min(24, len(signal) // 2) + 1):
        basis = np.asarray(
            [ramanujan_sum(q, n) for n in range(len(signal))],
            dtype=float
        )
        basis -= np.mean(basis)
        basis_norm = np.linalg.norm(basis)
        if basis_norm < 1e-10:
            continue
        score = abs(float(np.dot(signal, basis))) / (signal_norm * basis_norm)
        rows.append({
            "Candidate q (readings)": q,
            "Pattern similarity (%)": round(score * 100, 2)
        })
    return pd.DataFrame(rows)

px.defaults.color_discrete_sequence = ["#FFB547", "#8B5CF6", "#34D399", "#FB7185", "#60A5FA", "#F97316"]

st.set_page_config(
    page_title="RAMA GRID | Smart Electricity Monitoring",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_FILE = os.path.join(DATA_DIR, "electricity_readings.csv")
LIVE_FILE = os.path.join(DATA_DIR, "live_readings.csv")

REQUIRED_COLUMNS = [
    "meter_id", "timestamp", "energy_kwh", "voltage_v", "current_a"
]

# ---------------- MODERN THEME ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{
  --bg:#09080F; --surface:#131019; --surface-2:#1C1728; --line:rgba(190,170,230,.14);
  --text:#F4EFFC; --muted:#A99FC0; --accent:#FFB547; --accent-2:#8B5CF6;
  --red:#F87171; --amber:#FBBF24; --green:#34D399; --violet:#A78BFA; --blue:#60A5FA;
}
html, body, .stApp { font-family:'Inter',system-ui,sans-serif; }
.stApp { background:
  radial-gradient(900px 420px at 88% -8%, rgba(139,92,246,.16), transparent 60%),
  radial-gradient(700px 380px at 10% 0%, rgba(255,181,71,.10), transparent 60%),
  var(--bg); color:var(--text); }
header[data-testid="stHeader"] { background:transparent; }
.block-container { position:relative; z-index:1; }
.block-container { padding-top:2.2rem; max-width:1400px; }
h1,h2,h3,h4 { font-family:'Inter',sans-serif !important; color:var(--text) !important; letter-spacing:-.01em; }

/* ---------- LEFT NAVIGATION ---------- */
[data-testid="stSidebar"] { background:linear-gradient(180deg,#110D1B 0%,#0A0811 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1rem; }
[data-testid="stSidebar"] h3 { font-size:11px !important; font-weight:700; letter-spacing:.12em; color:var(--muted) !important; text-transform:uppercase; margin:6px 0 8px; }
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] .stMarkdown p, [data-testid="stSidebar"] .stCaption { color:#DDD6EE; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:2px; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:10px 12px; border-radius:10px; border:1px solid transparent; transition:background .15s, border-color .15s; width:100%; cursor:pointer; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display:none; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size:14px; font-weight:500; color:#C8BFDC; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(190,170,230,.08); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:linear-gradient(90deg,rgba(255,181,71,.16),rgba(139,92,246,.10)); border-color:rgba(255,181,71,.35); box-shadow:inset 3px 0 0 var(--accent); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:#FFFFFF; font-weight:600; }
.brand { display:flex; align-items:center; gap:10px; padding:4px 4px 14px; }
.brand-mark { width:36px; height:36px; border-radius:10px; display:grid; place-items:center; font-size:19px; background:linear-gradient(135deg,var(--accent),var(--accent-2)); box-shadow:0 6px 18px rgba(255,181,71,.25); }
.brand-name { font-weight:800; font-size:17px; letter-spacing:.02em; color:#fff; line-height:1.1; }
.brand-sub { font-size:11px; color:var(--muted); margin-top:2px; }

/* ---------- SIDEBAR INPUTS: lighter inner fill so values are always visible ---------- */
[data-testid="stSidebar"] [data-testid="stNumberInput"] * { background:transparent !important; box-shadow:none !important; }
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"],
[data-testid="stSidebar"] [data-baseweb="select"] > div { background:#2A2240 !important; border:1px solid rgba(255,181,71,.45) !important; border-radius:10px !important; }
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"]:focus-within { border-color:#FFB547 !important; box-shadow:0 0 0 3px rgba(255,181,71,.22) !important; }
[data-testid="stSidebar"] [data-testid="stNumberInput"] input { color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; caret-color:#FFB547; font-weight:700 !important; font-size:15px !important; opacity:1 !important; }
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button { color:#FFB547 !important; border:none !important; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color:#FFFFFF !important; }
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] { color:var(--accent) !important; font-weight:700; }
[data-testid="stSidebar"] [data-testid="stTickBarMin"], [data-testid="stSidebar"] [data-testid="stTickBarMax"] { color:var(--muted) !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background:rgba(19,32,56,.55); border:1px solid var(--line); border-radius:12px; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding:10px 12px; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary p { color:#fff; font-weight:600; }
[data-testid="stSidebar"] hr { margin:14px 0; }

/* ---------- MAIN ---------- */
hr { border-color:var(--line); }
.section-title { font-size:15px; font-weight:700; color:var(--text); letter-spacing:.01em; margin:30px 0 14px; display:flex; align-items:center; gap:10px; }
.section-title::after { content:""; flex:1; height:1px; background:linear-gradient(90deg,var(--line),transparent); }
div[data-testid="stMetric"] { background:linear-gradient(160deg,var(--surface-2),var(--surface)); border:1px solid var(--line); border-top:2px solid var(--accent); border-radius:14px; padding:16px 18px; box-shadow:0 10px 28px rgba(0,0,0,.25); }
div[data-testid="stMetric"] label, div[data-testid="stMetric"] label p { color:var(--muted) !important; font-size:12px !important; font-weight:600; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#fff !important; font-weight:700; font-variant-numeric:tabular-nums; }
.stButton button,.stDownloadButton button { background:linear-gradient(110deg,#FFB547,#FF7A45); color:#1A0E00; border:0; border-radius:10px; font-weight:600; padding:.55rem 1rem; }
.stButton button:hover,.stDownloadButton button:hover { filter:brightness(1.08); color:#1A0E00; box-shadow:0 8px 22px rgba(255,181,71,.25); }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:12px; background:rgba(19,16,25,.65); }
[data-testid="stPlotlyChart"] { background:var(--surface); border:1px solid var(--line); border-radius:14px; padding:8px; }
[data-testid="stAlert"] { border-radius:12px; border:1px solid var(--line); }

/* ---------- ALERT TOAST ---------- */
[data-testid="stToast"], div[data-baseweb="toast"] { background:#1C1629 !important; border:1px solid rgba(248,113,113,.45) !important; border-radius:12px !important; box-shadow:0 14px 34px rgba(0,0,0,.45) !important; }
[data-testid="stToast"] *, div[data-baseweb="toast"] * { color:#F1F5FB !important; }

/* ---------- TOP BAR ---------- */
.topbar { display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; padding:20px 24px; margin-bottom:6px; border:1px solid var(--line); border-radius:16px; background:linear-gradient(120deg,rgba(255,181,71,.10),rgba(139,92,246,.10) 60%,rgba(19,16,25,.65)); }
.topbar h1 { font-size:26px !important; font-weight:800; margin:0 !important; padding:0 !important; }
.topbar p { color:var(--muted); font-size:13px; margin:4px 0 0; }
.live-pill { display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px; font-size:12px; font-weight:600; color:#A7F3D0; background:rgba(52,211,153,.12); border:1px solid rgba(52,211,153,.35); }
.live-dot { width:8px; height:8px; border-radius:50%; background:var(--green); box-shadow:0 0 0 0 rgba(52,211,153,.6); animation:pulse 1.8s infinite; }
@keyframes pulse { 70%{box-shadow:0 0 0 8px rgba(52,211,153,0);} 100%{box-shadow:0 0 0 0 rgba(52,211,153,0);} }
.crumb { color:var(--muted); font-size:12px; font-weight:500; margin:10px 2px 0; }
.crumb b { color:var(--accent); font-weight:600; }

/* ---------- DATA TABLE ---------- */
.rg-wrap { border:1px solid var(--line); border-radius:14px; overflow:auto; background:var(--surface); max-height:460px; box-shadow:0 10px 28px rgba(0,0,0,.25); }
table.rg { width:100%; border-collapse:collapse; font-size:13px; color:var(--text); font-variant-numeric:tabular-nums; }
table.rg thead th { position:sticky; top:0; z-index:1; background:#241C38; color:var(--muted); text-align:left; font-weight:600; font-size:12px; padding:12px 16px; border-bottom:1px solid var(--line); white-space:nowrap; }
table.rg td { padding:11px 16px; border-bottom:1px solid rgba(190,170,230,.08); white-space:nowrap; }
table.rg td.num, table.rg th.num { text-align:right; }
table.rg td.wrap { white-space:normal; min-width:220px; color:#DDD6EE; }
table.rg tbody tr:nth-child(even) { background:rgba(190,170,230,.03); }
table.rg tbody tr:hover { background:rgba(255,181,71,.07); }
.badge { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-size:11.5px; font-weight:700; letter-spacing:.02em; border:1px solid transparent; }
.badge::before { content:""; width:6px; height:6px; border-radius:50%; background:currentColor; }
.b-red{color:var(--red);background:rgba(248,113,113,.12);border-color:rgba(248,113,113,.35);}
.b-amber{color:var(--amber);background:rgba(251,191,36,.12);border-color:rgba(251,191,36,.35);}
.b-green{color:var(--green);background:rgba(52,211,153,.12);border-color:rgba(52,211,153,.35);}
.b-violet{color:var(--violet);background:rgba(167,139,250,.12);border-color:rgba(167,139,250,.35);}
.b-blue{color:var(--blue);background:rgba(96,165,250,.12);border-color:rgba(96,165,250,.35);}
.b-muted{color:var(--muted);background:rgba(190,170,230,.08);border-color:rgba(190,170,230,.2);}
.rg-note { color:var(--muted); font-size:12px; margin:8px 2px 0; }
</style>
""", unsafe_allow_html=True)


import random
import time
import urllib.parse
from functools import lru_cache

_FLOW = ('<style>@keyframes f{to{stroke-dashoffset:-80}}'
         '.flow{stroke-dasharray:8 16;animation:f 4s linear infinite}</style>')
_AMB, _VIO = "#FFB547", "#8B5CF6"


def _wrap(body, w=1600, h=1000):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'preserveAspectRatio="xMidYMid slice">{_FLOW}{body}</svg>')


def _node(rnd, x, y):
    c = rnd.choice([_AMB, _AMB, _VIO])
    r = rnd.choice([2.5, 3, 3.5, 5])
    ring = (f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r*3:.0f}" fill="none" stroke="{c}" '
            f'stroke-opacity=".35"/>' if rnd.random() < .18 else "")
    return f'{ring}<circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" fill="{c}" fill-opacity=".9"/>'


def _svg_network(seed, n=95, link=230):
    rnd = random.Random(seed)
    pts = [(rnd.uniform(0, 1600), rnd.uniform(0, 1000)) for _ in range(n)]
    out = []
    for i, (x1, y1) in enumerate(pts):
        for x2, y2 in pts[i + 1:]:
            d = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** .5
            if d < link:
                cls = ' class="flow"' if rnd.random() < .12 else ""
                out.append(f'<line{cls} x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" '
                           f'stroke="{_AMB}" stroke-opacity="{.65 * (1 - d / link):.2f}" stroke-width="1.2"/>')
    out += [_node(rnd, x, y) for x, y in pts]
    return _wrap("".join(out))


def _svg_circuit(seed, traces=34):
    rnd = random.Random(seed)
    out = []
    for _ in range(traces):
        x, y = rnd.randrange(0, 32) * 50, rnd.randrange(0, 20) * 50
        d, horiz = f"M{x} {y}", rnd.random() < .5
        for _ in range(rnd.randint(3, 6)):
            step = rnd.choice([-1, 1]) * rnd.randrange(2, 7) * 50
            if horiz:
                x += step
                d += f" H{x}"
            else:
                y += step
                d += f" V{y}"
            horiz = not horiz
        c = rnd.choice([_AMB, _AMB, _VIO])
        cls = ' class="flow"' if rnd.random() < .3 else ""
        out.append(f'<path{cls} d="{d}" fill="none" stroke="{c}" stroke-opacity=".5" '
                   f'stroke-width="1.6" stroke-linejoin="round"/>')
        out.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#09080F" stroke="{c}" stroke-width="1.6"/>')
        out.append(f'<circle cx="{x}" cy="{y}" r="2" fill="{c}"/>')
    for _ in range(14):  # chip footprints
        cx, cy = rnd.randrange(2, 30) * 50, rnd.randrange(2, 18) * 50
        out.append(f'<rect x="{cx}" y="{cy}" width="70" height="46" rx="4" fill="none" '
                   f'stroke="{_VIO}" stroke-opacity=".4"/>')
    return _wrap("".join(out))


def _svg_layers(seed):
    rnd = random.Random(seed)
    sizes, out, cols = [5, 9, 11, 9, 6], [], []
    for k, n in enumerate(sizes):
        x = 160 + k * 320
        cols.append([(x + rnd.uniform(-12, 12), 100 + (j + .5) * (800 / n)) for j in range(n)])
    for a, b in zip(cols, cols[1:]):
        for x1, y1 in a:
            for x2, y2 in b:
                if rnd.random() < .55:
                    cls = ' class="flow"' if rnd.random() < .08 else ""
                    out.append(f'<line{cls} x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" '
                               f'stroke="{_VIO}" stroke-opacity=".32" stroke-width="1"/>')
    for col in cols:
        out += [_node(rnd, x, y) for x, y in col]
    return _wrap("".join(out))


def _svg_mesh(seed, cols=17, rows=11):
    rnd = random.Random(seed)
    gx, gy = 1600 / (cols - 1), 1000 / (rows - 1)
    g = [[(c * gx + rnd.uniform(-28, 28), r * gy + rnd.uniform(-28, 28)) for c in range(cols)]
         for r in range(rows)]
    out = []
    for r in range(rows):
        for c in range(cols):
            x1, y1 = g[r][c]
            for dr, dc in ((0, 1), (1, 0), (1, 1)):
                if r + dr < rows and c + dc < cols and rnd.random() < .8:
                    x2, y2 = g[r + dr][c + dc]
                    col = _VIO if dr and dc else _AMB
                    cls = ' class="flow"' if rnd.random() < .06 else ""
                    out.append(f'<line{cls} x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" '
                               f'stroke="{col}" stroke-opacity=".34" stroke-width="1"/>')
            if rnd.random() < .22:
                out.append(_node(rnd, x1, y1))
    return _wrap("".join(out))


PAGE_BG = {
    "Overview": (_svg_network, 11),
    "Live Monitoring": (_svg_circuit, 21),
    "Anomaly Detection": (_svg_circuit, 33),
    "AI / ML Analysis": (_svg_layers, 5),
    "Ramanujan Analysis": (_svg_layers, 29),
    "Meter Health": (_svg_mesh, 8),
    "Analytics & Forecast": (_svg_mesh, 17),
    "Reports & Downloads": (_svg_network, 42),
}


@lru_cache(maxsize=16)
def _bg_css(page_name):
    builder, seed = PAGE_BG.get(page_name, (_svg_network, 1))
    svg = builder(seed).replace('"', "'")
    uri = "data:image/svg+xml;utf8," + urllib.parse.quote(svg, safe=" =:/.,'-()")
    return (
        '<style>.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;'
        f'background:url("{uri}") center/cover no-repeat;opacity:.62;'
        '-webkit-mask-image:radial-gradient(ellipse 90% 80% at 65% 30%,#000 25%,rgba(0,0,0,.4) 80%);'
        'mask-image:radial-gradient(ellipse 90% 80% at 65% 30%,#000 25%,rgba(0,0,0,.4) 80%);}</style>'
    )


def apply_page_background(page_name):
    st.markdown(_bg_css(page_name), unsafe_allow_html=True)


def section(title):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


BADGE_COLUMNS = {
    "severity", "status", "combined_status", "ml_anomaly",
    "risk_level", "risk", "health_status", "health", "type"
}
LONG_TEXT_COLUMNS = {"anomaly_reason", "reason", "explanation", "diagnosis", "recommendation"}
MAX_TABLE_ROWS = 200


def _badge_class(text):
    t = str(text).upper()
    if "RULE + ML" in t or "CRITICAL" in t or "ABNORMAL" in t:
        return "b-red"
    if "HIGH" in t or "RULE" in t or "WARNING" in t or "WATCH" in t:
        return "b-amber"
    if "ML" in t:
        return "b-violet"
    if "MEDIUM" in t:
        return "b-blue"
    if "NORMAL" in t or "HEALTHY" in t or "LOW" in t or "GOOD" in t:
        return "b-green"
    return "b-muted"


def _cell(column, value):
    name = str(column).lower()
    if isinstance(value, (bool, np.bool_)):
        if name == "ml_anomaly":
            return ('<span class="badge b-violet">ML FLAGGED</span>' if value
                    else '<span class="badge b-muted">CLEAR</span>')
        return ('<span class="badge b-red">YES</span>' if value
                else '<span class="badge b-muted">NO</span>')
    if pd.isna(value):
        return '<span style="color:#6F6585">-</span>'
    if name in BADGE_COLUMNS:
        return f'<span class="badge {_badge_class(value)}">{html.escape(str(value))}</span>'
    if isinstance(value, (float, np.floating)):
        return f"{value:,.2f}" if abs(value) < 1000 else f"{value:,.1f}"
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return html.escape(str(value))


def show_table(data, title=None):
    """Theme-matched table renderer (HTML) with status badges."""
    if title:
        section(title)

    if data is None or data.empty:
        st.info("No records available.")
        return

    total = len(data)
    view = data.head(MAX_TABLE_ROWS)

    head = "".join(
        f'<th class="{"num" if pd.api.types.is_numeric_dtype(view[c]) and not pd.api.types.is_bool_dtype(view[c]) else ""}">'
        f'{html.escape(str(c))}</th>'
        for c in view.columns
    )

    rows = []
    for rec in view.itertuples(index=False):
        tds = []
        for col, val in zip(view.columns, rec):
            is_num = (
                pd.api.types.is_numeric_dtype(view[col])
                and not pd.api.types.is_bool_dtype(view[col])
                and str(col).lower() not in BADGE_COLUMNS
            )
            cls = "num" if is_num else ("wrap" if str(col).lower() in LONG_TEXT_COLUMNS else "")
            tds.append(f'<td class="{cls}">{_cell(col, val)}</td>')
        rows.append("<tr>" + "".join(tds) + "</tr>")

    st.markdown(
        f'<div class="rg-wrap"><table class="rg"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>',
        unsafe_allow_html=True
    )
    if total > MAX_TABLE_ROWS:
        st.markdown(
            f'<div class="rg-note">Showing the first {MAX_TABLE_ROWS:,} of {total:,} rows. '
            f'Use Reports & Downloads for the full data.</div>',
            unsafe_allow_html=True
        )


# ---------------- HEADER ----------------

st.markdown("""
<div class="topbar">
  <div>
    <h1>RAMA GRID</h1>
    <p>Intelligent electricity monitoring: simulated telemetry, AI anomaly detection and grid insights</p>
  </div>
  <div class="live-pill"><span class="live-dot"></span>Demo data &middot; refreshes every 10 s</div>
</div>
""", unsafe_allow_html=True)

# ---------------- AUTO REFRESH ----------------

try:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=10000, key="rama_grid_refresh")
except ImportError:
    st.warning("Install streamlit-autorefresh for automatic refresh.")


# ---------------- SIDEBAR: LEFT NAVIGATION ----------------

NAV_ICONS = {
    "Overview": "🏠",
    "Tamil Nadu Grid": "🗺️",
    "Live Monitoring": "📡",
    "Anomaly Detection": "🚨",
    "AI / ML Analysis": "🧠",
    "Ramanujan Analysis": "➗",
    "Meter Health": "🩺",
    "Analytics & Forecast": "📈",
    "Reports & Downloads": "📥",
}

st.sidebar.markdown(
    """
<div class="brand">
  <div class="brand-mark">⚡</div>
  <div><div class="brand-name">RAMA GRID</div><div class="brand-sub">Grid control interface</div></div>
</div>
""",
    unsafe_allow_html=True
)
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Open module",
    list(NAV_ICONS.keys()),
    format_func=lambda name: f"{NAV_ICONS[name]}\u2002{name}",
    label_visibility="collapsed"
)
apply_page_background(page)
st.markdown(
    f"<div class='crumb'>Dashboard &nbsp;/&nbsp; <b>{page}</b></div>",
    unsafe_allow_html=True
)
st.sidebar.divider()

with st.sidebar.expander("⚙️  Detection settings", expanded=True):
    st.caption("Adjust monitoring thresholds")
    voltage_min = st.number_input(
        "Minimum voltage (V)", value=200.0, step=1.0
    )
    voltage_max = st.number_input(
        "Maximum voltage (V)", value=250.0, step=1.0
    )
    current_limit = st.number_input(
        "Maximum current (A)", value=15.0, step=1.0
    )
    energy_multiplier = st.slider(
        "High-energy threshold multiplier", 1.5, 6.0, 3.0, 0.5
    )
    ml_contamination = st.slider(
        "ML anomaly sensitivity", 0.01, 0.20, 0.05, 0.01
    )

with st.sidebar.expander("📡  System information", expanded=False):
    st.write("Refresh interval: 10 seconds")
    st.write("Data mode: session-generated simulated readings")
    st.write("New demo readings are generated every 10 seconds per visitor session.")
    st.write("Session readings reset when the session or app restarts.")
    st.write("Detection: Rules + Isolation Forest")
    st.write("Forecast: Linear Regression")


# ---------------- DATA LOADING ----------------

def load_one_file(path):
    if not os.path.exists(path):
        return pd.DataFrame()

    try:
        frame = pd.read_csv(path)
        frame.columns = frame.columns.astype(str).str.strip()

        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in frame.columns
        ]

        if missing:
            st.warning(
                f"{os.path.basename(path)} is missing columns: "
                + ", ".join(missing)
            )
            return pd.DataFrame()

        frame = frame[REQUIRED_COLUMNS].copy()
        frame["data_source"] = os.path.basename(path)
        return frame

    except Exception as exc:
        st.error(f"Could not read {os.path.basename(path)}: {exc}")
        return pd.DataFrame()


def clean_readings(frame):
    if frame.empty:
        return pd.DataFrame(
            columns=REQUIRED_COLUMNS + ["data_source"]
        )

    cleaned = frame.copy()
    cleaned["meter_id"] = cleaned["meter_id"].astype(str).str.strip()

    cleaned["timestamp"] = pd.to_datetime(
        cleaned["timestamp"], errors="coerce"
    )

    for column in ["energy_kwh", "voltage_v", "current_a"]:
        cleaned[column] = pd.to_numeric(
            cleaned[column], errors="coerce"
        )

    cleaned = cleaned.dropna(subset=REQUIRED_COLUMNS)
    cleaned = cleaned[
        (cleaned["meter_id"] != "")
        & (cleaned["energy_kwh"] >= 0)
    ].copy()

    return cleaned


def load_readings():
    original_raw = load_one_file(DATA_FILE)
    live_raw = load_one_file(LIVE_FILE)

    original = clean_readings(original_raw)
    live = clean_readings(live_raw)
    live_count = len(live)

    frames = []
    if not original.empty:
        frames.append(original)
    if not live.empty:
        frames.append(live)

    if not frames:
        return pd.DataFrame(), 0

    data = pd.concat(frames, ignore_index=True)

    data = data.drop_duplicates(
        subset=[
            "meter_id", "timestamp", "energy_kwh",
            "voltage_v", "current_a"
        ],
        keep="last"
    )

    data = data.sort_values(
        "timestamp", ascending=True
    ).reset_index(drop=True)

    return data, live_count


raw_df, live_count = load_readings()

# ---------------- TAMIL NADU MODEL GRID ----------------
# Demonstration network: 38 districts x 1 model transformer x 5 model meters.
# These are synthetic readings, not official utility or physical-meter data.
TN_DISTRICTS = [
    ("Ariyalur", "ARI"), ("Chengalpattu", "CGL"), ("Chennai", "CHN"),
    ("Coimbatore", "CBE"), ("Cuddalore", "CDL"), ("Dharmapuri", "DPI"),
    ("Dindigul", "DGL"), ("Erode", "ERD"), ("Kallakurichi", "KCK"),
    ("Kancheepuram", "KPM"), ("Kanniyakumari", "KKI"), ("Karur", "KRR"),
    ("Krishnagiri", "KGI"), ("Madurai", "MDU"), ("Mayiladuthurai", "MYD"),
    ("Nagapattinam", "NGP"), ("Namakkal", "NMK"), ("Nilgiris", "NIL"),
    ("Perambalur", "PBL"), ("Pudukkottai", "PDK"), ("Ramanathapuram", "RMD"),
    ("Ranipet", "RPT"), ("Salem", "SLM"), ("Sivaganga", "SVG"),
    ("Tenkasi", "TSI"), ("Thanjavur", "TNJ"), ("Theni", "THN"),
    ("Thoothukudi", "TUT"), ("Tiruchirappalli", "TRY"), ("Tirunelveli", "TNV"),
    ("Tirupathur", "TPR"), ("Tiruppur", "TPR2"), ("Tiruvallur", "TVL"),
    ("Tiruvannamalai", "TVM"), ("Tiruvarur", "TVR"), ("Vellore", "VLR"),
    ("Viluppuram", "VPM"), ("Virudhunagar", "VNR")
]

MODEL_METER_META = {}
MODEL_TRANSFORMERS = []
for district_name, district_code in TN_DISTRICTS:
    transformer_id = f"TN-{district_code}-TX-001"
    MODEL_TRANSFORMERS.append({
        "district": district_name, "transformer_id": transformer_id,
        "transformer_capacity_kva": 250
    })
    for meter_number in range(1, 6):
        meter_id = f"{transformer_id}-M{meter_number:03d}"
        MODEL_METER_META[meter_id] = {
            "district": district_name, "transformer_id": transformer_id,
            "transformer_capacity_kva": 250, "network_type": "TN model network"
        }

if "rama_model_seeded" not in st.session_state:
    rng_seed = np.random.default_rng(20261214)
    seed_rows = []
    seed_now = pd.Timestamp.now().floor("10s")
    for meter_id, meta in MODEL_METER_META.items():
        base_energy = float(rng_seed.uniform(0.35, 1.65))
        district_code = meta["transformer_id"].split("-")[1]
        # A few meters are intentionally kept abnormal to demonstrate persistence.
        persistent_demo = meter_id.endswith("M005") and (sum(ord(ch) for ch in district_code) % 4 == 0)
        for step in range(6, 0, -1):
            energy = base_energy * float(rng_seed.uniform(0.82, 1.18))
            voltage = float(rng_seed.normal(230, 3.5))
            current = float(rng_seed.uniform(1.5, 11.5))
            if persistent_demo:
                current = 18.0 + float(rng_seed.uniform(0.2, 1.2))
            seed_rows.append({
                "meter_id": meter_id,
                "timestamp": seed_now - pd.Timedelta(seconds=step * 10),
                "energy_kwh": energy, "voltage_v": voltage,
                "current_a": current, "data_source": "TN_model_simulated_seed"
            })
    st.session_state.rama_model_seeded = True
    st.session_state.rama_model_seed_rows = pd.DataFrame(seed_rows)

model_seed_rows = st.session_state.rama_model_seed_rows.copy()
if not model_seed_rows.empty:
    raw_df = pd.concat([raw_df, model_seed_rows], ignore_index=True)

if raw_df.empty:
    st.error(
        "No valid readings found. Please check the data folder "
        "and CSV files."
    )
    st.stop()


# ---------------- HOSTED DEMO SIMULATOR ----------------
# Each visitor session generates its own demo readings.
# This does not connect to a physical meter or share data between visitors.
if "rama_session_readings" not in st.session_state:
    st.session_state.rama_session_readings = pd.DataFrame(
        columns=REQUIRED_COLUMNS + ["data_source"]
    )
    st.session_state.rama_last_generated = 0.0

now_seconds = time.time()
if now_seconds - st.session_state.rama_last_generated >= 10:
    rng = np.random.default_rng()
    new_rows = []
    meter_ids = sorted(set(raw_df["meter_id"].dropna().astype(str).unique()) | set(MODEL_METER_META))

    for meter_id in meter_ids:
        meter_history = raw_df.loc[
            raw_df["meter_id"].astype(str) == meter_id, "energy_kwh"
        ]
        baseline = float(meter_history.median()) if not meter_history.empty else 1.0
        baseline = max(baseline, 0.1)

        energy = float(baseline * rng.uniform(0.75, 1.25))
        voltage = float(rng.normal(230, 4))
        current = float(rng.uniform(1.0, 12.0))

        # Persistent demo cases stay abnormal across refreshes so the watchlist can be demonstrated.
        meta = MODEL_METER_META.get(meter_id, {})
        district_code = meta.get("transformer_id", "").split("-")[1] if meta else ""
        persistent_demo = bool(meta) and meter_id.endswith("M005") and (sum(ord(ch) for ch in district_code) % 4 == 0)
        if persistent_demo:
            current = float(rng.uniform(17.5, 20.5))
        # Occasionally create an additional synthetic anomaly for the demo.
        elif rng.random() < 0.08:
            anomaly_kind = rng.choice(["energy", "voltage", "current"])
            if anomaly_kind == "energy":
                energy = float(baseline * rng.uniform(3.2, 4.0))
            elif anomaly_kind == "voltage":
                voltage = float(rng.choice([rng.uniform(185, 198), rng.uniform(252, 265)]))
            else:
                current = float(rng.uniform(16, 22))

        new_rows.append({
            "meter_id": meter_id,
            "timestamp": pd.Timestamp.now().floor("s"),
            "energy_kwh": energy,
            "voltage_v": voltage,
            "current_a": current,
            "data_source": "session_generated_demo"
        })

    if new_rows:
        generated_batch = pd.DataFrame(new_rows)
        st.session_state.rama_session_readings = pd.concat(
            [st.session_state.rama_session_readings, generated_batch],
            ignore_index=True
        ).tail(5000)

    st.session_state.rama_last_generated = now_seconds

session_readings = st.session_state.rama_session_readings.copy()
if not session_readings.empty:
    raw_df = pd.concat([raw_df, session_readings], ignore_index=True)
    raw_df = raw_df.drop_duplicates(
        subset=["meter_id", "timestamp", "energy_kwh", "voltage_v", "current_a"],
        keep="last"
    ).sort_values("timestamp").reset_index(drop=True)


# ---------------- DATA DIAGNOSTICS ----------------

latest_timestamp = raw_df["timestamp"].max()

with st.sidebar.expander("📂  Data file check", expanded=False):
    st.write(f"Project folder: `{BASE_DIR}`")
    st.write(f"Original CSV exists: {os.path.exists(DATA_FILE)}")
    st.write(f"Live CSV exists: {os.path.exists(LIVE_FILE)}")
    st.write(f"Live records loaded: {live_count:,}")
    st.write(f"Total records loaded: {len(raw_df):,}")
    st.write(f"Latest timestamp: {latest_timestamp}")

# ---------------- RULE-BASED ANOMALY DETECTION ----------------

def detect_rule_anomalies(data):
    """Vectorized detection for faster processing."""

    df = data.copy()
    df = df.sort_values(
        ["meter_id", "timestamp"]
    ).reset_index(drop=True)

    baseline = df.groupby("meter_id")["energy_kwh"].transform("median")
    previous = df.groupby("meter_id")["energy_kwh"].shift(1)

    high_energy = (
        (baseline > 0)
        & (df["energy_kwh"] > baseline * energy_multiplier)
    )

    abnormal_voltage = (
        (df["voltage_v"] < voltage_min)
        | (df["voltage_v"] > voltage_max)
    )

    high_current = df["current_a"] > current_limit

    sudden_spike = (
        (previous > 0)
        & (df["energy_kwh"] > previous * 3)
    )

    reasons = pd.Series("", index=df.index, dtype="object")

    reasons.loc[high_energy] += "High Energy Consumption, "
    reasons.loc[abnormal_voltage] += "Abnormal Voltage, "
    reasons.loc[high_current] += "High Current, "
    reasons.loc[sudden_spike] += "Sudden Usage Spike, "

    df["anomaly_reason"] = reasons.str.rstrip(", ")
    df.loc[
        df["anomaly_reason"] == "",
        "anomaly_reason"
    ] = "Normal"

    df["status"] = np.where(
        reasons != "",
        "ABNORMAL",
        "NORMAL"
    )

    df["severity"] = "NORMAL"
    df.loc[high_energy | sudden_spike, "severity"] = "HIGH"
    df.loc[
        abnormal_voltage | high_current,
        "severity"
    ] = "CRITICAL"

    return df


rule_df = detect_rule_anomalies(raw_df)


# ---------------- MACHINE LEARNING DETECTION ----------------

@st.cache_data(ttl=30, show_spinner=False)
def run_cached_ml_detection(data, contamination):
    features = ["energy_kwh", "voltage_v", "current_a"]

    model = IsolationForest(
        n_estimators=60,
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )

    predictions = model.fit_predict(data[features])

    return predictions == -1


def detect_ml_anomalies(df):
    features = ["energy_kwh", "voltage_v", "current_a"]

    try:
        df = df.copy()

        valid_data = df[features].replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

        if len(valid_data) < 10:
            df["ml_anomaly"] = False
        else:
            df["ml_anomaly"] = run_cached_ml_detection(
                valid_data,
                ml_contamination
            )

    except Exception as exc:
        df["ml_anomaly"] = False
        st.warning(f"ML detection could not run: {exc}")

    return df



full_df = detect_ml_anomalies(rule_df)


# ---------------- COMBINED DETECTION ----------------

rule_flag = full_df["status"].eq("ABNORMAL")
ml_flag = full_df["ml_anomaly"].fillna(False).astype(bool)

full_df["combined_status"] = np.select(
    [
        rule_flag & ml_flag,
        rule_flag,
        ml_flag
    ],
    [
        "RULE + ML DETECTED",
        "RULE ONLY",
        "ML ONLY"
    ],
    default="NORMAL"
)

# Attach district and transformer labels to model meters; legacy CSV meters remain visible as unassigned.
full_df["district"] = full_df["meter_id"].map(lambda value: MODEL_METER_META.get(str(value), {}).get("district", "Unassigned / Existing CSV"))
full_df["transformer_id"] = full_df["meter_id"].map(lambda value: MODEL_METER_META.get(str(value), {}).get("transformer_id", "Existing meter / not mapped"))
full_df["transformer_capacity_kva"] = full_df["meter_id"].map(lambda value: MODEL_METER_META.get(str(value), {}).get("transformer_capacity_kva", np.nan))
full_df = full_df.sort_values(["meter_id", "timestamp"]).reset_index(drop=True)
normal_break = full_df["status"].ne("ABNORMAL").groupby(full_df["meter_id"]).cumsum()
full_df["abnormal_streak"] = full_df.groupby(["meter_id", normal_break]).cumcount() + 1
full_df.loc[full_df["status"].ne("ABNORMAL"), "abnormal_streak"] = 0
full_df["inspection_watch"] = full_df["abnormal_streak"] >= 3

# ---------------- ALERT EXPLANATIONS ----------------

def explain_alert(row):

    reason = str(row["anomaly_reason"])
    explanations = []

    if "High Energy Consumption" in reason:
        explanations.append(
            "Energy consumption is significantly higher than "
            "the meter's normal baseline."
        )

    if "Abnormal Voltage" in reason:
        explanations.append(
            "Voltage is outside the configured monitoring range."
        )

    if "High Current" in reason:
        explanations.append(
            "Current exceeds the configured monitoring limit."
        )

    if "Sudden Usage Spike" in reason:
        explanations.append(
            "A sudden increase in energy usage was detected."
        )

    if not explanations:
        return (
            "No rule-based anomaly detected.",
            "Continue regular monitoring."
        )

    return (
        " ".join(explanations),
        "Check meter readings, connected electrical loads and "
        "wiring. If the abnormal reading continues, request "
        "inspection by a qualified electrician."
    )


explanations = full_df.apply(explain_alert, axis=1)

full_df["alert_explanation"] = [
    item[0] for item in explanations
]

full_df["recommendation"] = [
    item[1] for item in explanations
]


# ---------------- METER FILTER ----------------

st.sidebar.divider()
st.sidebar.markdown("### Tamil Nadu region filter")
district_options = ["All Districts"] + [name for name, _ in TN_DISTRICTS] + ["Unassigned / Existing CSV"]
selected_district = st.sidebar.selectbox("Select district", district_options)
region_df = full_df.copy() if selected_district == "All Districts" else full_df[full_df["district"] == selected_district].copy()
transformer_options = ["All Transformers"] + sorted(region_df["transformer_id"].dropna().astype(str).unique().tolist())
selected_transformer = st.sidebar.selectbox("Select transformer", transformer_options)
if selected_transformer != "All Transformers":
    region_df = region_df[region_df["transformer_id"] == selected_transformer].copy()

st.sidebar.markdown("### Meter filter")
meter_options = ["All Meters"] + sorted(region_df["meter_id"].unique().tolist())
selected_meter = st.sidebar.selectbox(
    "Select electricity meter",
    meter_options
)

if selected_meter == "All Meters":
    df = region_df.copy()
else:
    df = region_df[region_df["meter_id"] == selected_meter].copy()

if df.empty:
    st.warning("No readings available for this meter.")
    st.stop()

# Shared summary values are used by multiple navigation pages.
total_readings = len(df)
total_meters = df["meter_id"].nunique()
total_abnormal = int((df["status"] == "ABNORMAL").sum())
total_normal = total_readings - total_abnormal
critical_count = int((df["severity"] == "CRITICAL").sum())
high_count = int((df["severity"] == "HIGH").sum())

# ---------------- ALERT NOTIFICATIONS ----------------

if "seen_alerts" not in st.session_state:
    st.session_state.seen_alerts = set()

new_alerts = (
    df[df["status"] == "ABNORMAL"]
    .sort_values("timestamp", ascending=False)
    .head(20)
)

for alert in new_alerts.itertuples(index=False):

    alert_key = (
        str(alert.meter_id),
        str(alert.timestamp),
        float(alert.energy_kwh),
        float(alert.voltage_v),
        float(alert.current_a)
    )

    if alert_key not in st.session_state.seen_alerts:
        st.session_state.seen_alerts.add(alert_key)

        st.toast(
            f"{alert.meter_id}: {alert.anomaly_reason}",
            icon="🚨"
        )
if page == "Tamil Nadu Grid":
    section("🗺️ TAMIL NADU MODEL GRID")
    st.info("DEMO MODEL ONLY: 38 districts, 38 model transformers and 190 model meters. Readings are simulated for demonstration; this is not a live TANGEDCO feed or a connection to physical meters.")
    latest_grid = full_df.sort_values("timestamp").groupby("meter_id", as_index=False).tail(1)
    model_latest = latest_grid[latest_grid["transformer_id"].astype(str).str.startswith("TN-")].copy()
    watch_latest = model_latest[model_latest["inspection_watch"]].copy()
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("DISTRICTS MODELLED", len(TN_DISTRICTS))
    g2.metric("MODEL TRANSFORMERS", len(MODEL_TRANSFORMERS))
    g3.metric("MODEL METERS", len(MODEL_METER_META))
    g4.metric("METERS ON INSPECTION WATCH", int(watch_latest["meter_id"].nunique()))

    district_summary = (model_latest.groupby("district", as_index=False)
        .agg(meters=("meter_id", "nunique"), abnormal_meters=("status", lambda x: int((x == "ABNORMAL").sum())),
             watchlist_meters=("inspection_watch", "sum"), avg_voltage_v=("voltage_v", "mean"), avg_energy_kwh=("energy_kwh", "mean")))
    district_summary["normal_meters"] = district_summary["meters"] - district_summary["abnormal_meters"]
    district_summary = district_summary.sort_values(["abnormal_meters", "district"], ascending=[False, True])
    section("DISTRICT-WISE METER STATUS")
    district_fig = px.bar(district_summary.sort_values("district"), x="district", y=["normal_meters", "abnormal_meters"],
                          barmode="stack", title="Latest model meter status by district",
                          labels={"value": "Meters", "district": "District", "variable": "Status"},
                          color_discrete_map={"normal_meters": "#34D399", "abnormal_meters": "#F87171"})
    district_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font=dict(color="#E5EDF5"), height=430, xaxis_tickangle=-45)
    st.plotly_chart(district_fig, use_container_width=True)
    show_table(district_summary.rename(columns={"district":"District", "meters":"Meters", "abnormal_meters":"Abnormal now",
        "watchlist_meters":"Inspection watch", "normal_meters":"Normal now", "avg_voltage_v":"Average voltage (V)",
        "avg_energy_kwh":"Average energy (kWh)"}), "DISTRICT SUMMARY")

    section("TRANSFORMER STATUS")
    transformer_summary = (model_latest.groupby(["district", "transformer_id", "transformer_capacity_kva"], as_index=False)
        .agg(connected_meters=("meter_id", "nunique"), abnormal_meters=("status", lambda x: int((x == "ABNORMAL").sum())),
             inspection_watch=("inspection_watch", "sum"), latest_reading=("timestamp", "max")))
    show_table(transformer_summary.sort_values(["abnormal_meters", "district"], ascending=[False, True]), "MODEL TRANSFORMERS")

    section("PERSISTENT ABNORMALITY — INSPECTION WATCHLIST")
    if watch_latest.empty:
        st.success("No model meters currently meet the 3-consecutive-reading watch threshold.")
    else:
        watch_cols = ["district", "transformer_id", "meter_id", "timestamp", "abnormal_streak", "energy_kwh", "voltage_v", "current_a", "anomaly_reason"]
        show_table(watch_latest[watch_cols].sort_values(["abnormal_streak", "district"], ascending=[False, True]), "METERS WITH 3+ CONSECUTIVE ABNORMAL READINGS")
    st.caption("Inspection watch means the model has detected at least 3 consecutive abnormal readings. It is an inspection priority only—not proof of theft, damage, or a confirmed fault. Existing CSV meters remain available under the 'Unassigned / Existing CSV' district filter.")


if page == 'Overview':
    # ---------------- SYSTEM OVERVIEW ----------------

    section("📊 SYSTEM OVERVIEW")

    total_readings = len(df)
    total_meters = df["meter_id"].nunique()
    total_abnormal = int((df["status"] == "ABNORMAL").sum())
    total_normal = total_readings - total_abnormal
    critical_count = int((df["severity"] == "CRITICAL").sum())
    high_count = int((df["severity"] == "HIGH").sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("TOTAL READINGS", f"{total_readings:,}")
    c2.metric("ACTIVE METERS", total_meters)
    c3.metric("NORMAL READINGS", total_normal)
    c4.metric("ABNORMAL READINGS", total_abnormal)

    c5, c6, c7, c8 = st.columns(4)

    c5.metric("CRITICAL ALERTS", critical_count)
    c6.metric("HIGH ALERTS", high_count)
    c7.metric("ML ANOMALIES", int(df["ml_anomaly"].sum()))
    c8.metric("SIMULATED CSV READINGS", live_count)

    st.caption(
        f"Latest reading timestamp: {df['timestamp'].max()}"
    )





if page == 'Live Monitoring':
    # ---------------- LIVE MONITORING DASHBOARD ----------------

    section("📡 LIVE ELECTRICITY MONITORING")

    st.info(
        "This public demo adds newly generated simulated readings every 10 seconds "
        "for this visitor session. It is not connected to a physical electricity "
        "meter or to the simulator running on your laptop. Session-generated "
        "readings are not shared between visitors and may reset when the session restarts."
    )

    latest_live = df.sort_values("timestamp", ascending=False).copy()
    latest_row = latest_live.iloc[0]
    abnormal_live = int((df["status"] == "ABNORMAL").sum())
    normal_live = int((df["status"] == "NORMAL").sum())

    lm1, lm2, lm3, lm4 = st.columns(4)
    lm1.metric("TOTAL READINGS", f"{len(df):,}")
    lm2.metric("NORMAL READINGS", f"{normal_live:,}")
    lm3.metric("ABNORMAL READINGS", f"{abnormal_live:,}")
    lm4.metric("LATEST METER", str(latest_row["meter_id"]))

    st.caption(
        f"Latest reading: {latest_row['timestamp']} | "
        f"Energy: {latest_row['energy_kwh']:.2f} kWh | "
        f"Voltage: {latest_row['voltage_v']:.2f} V | "
        f"Current: {latest_row['current_a']:.2f} A"
    )

    # Keep charts responsive by plotting at most the latest 500 readings.
    chart_data = (
        df.sort_values("timestamp", ascending=True)
        .tail(500)
        .copy()
    )

    section("⚡ ENERGY CONSUMPTION TREND")
    energy_fig = px.line(
        chart_data,
        x="timestamp",
        y="energy_kwh",
        color="meter_id",
        markers=True,
        title="Recent Electricity Consumption",
        labels={
            "timestamp": "Time",
            "energy_kwh": "Energy (kWh)",
            "meter_id": "Meter"
        }
    )
    energy_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5EDF5"),
        height=420,
        hovermode="x unified"
    )
    st.plotly_chart(energy_fig, use_container_width=True)

    voltage_col, current_col = st.columns(2)

    with voltage_col:
        section("🔌 VOLTAGE MONITORING")
        voltage_fig = px.line(
            chart_data,
            x="timestamp",
            y="voltage_v",
            color="meter_id",
            title="Voltage Over Time",
            labels={"timestamp": "Time", "voltage_v": "Voltage (V)"}
        )
        voltage_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E5EDF5"),
            height=350
        )
        st.plotly_chart(voltage_fig, use_container_width=True)

    with current_col:
        section("🔋 CURRENT MONITORING")
        current_fig = px.line(
            chart_data,
            x="timestamp",
            y="current_a",
            color="meter_id",
            title="Current Over Time",
            labels={"timestamp": "Time", "current_a": "Current (A)"}
        )
        current_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E5EDF5"),
            height=350
        )
        st.plotly_chart(current_fig, use_container_width=True)

    # Show the latest 50 rows so the page remains quick to load.
    section("📟 LATEST ELECTRICITY READINGS")
    latest_table = latest_live.head(50)[
        [
            "meter_id", "timestamp", "energy_kwh", "voltage_v",
            "current_a", "status", "severity", "anomaly_reason"
        ]
    ]
    show_table(latest_table, "LATEST 50 METER READINGS")

    section("🚨 LATEST ABNORMAL READINGS")
    latest_abnormal = latest_live[
        latest_live["status"] == "ABNORMAL"
    ].head(20)
    if latest_abnormal.empty:
        st.success("No abnormal readings in the selected data.")
    else:
        show_table(
            latest_abnormal[
                [
                    "meter_id", "timestamp", "energy_kwh", "voltage_v",
                    "current_a", "severity", "anomaly_reason"
                ]
            ],
            "LATEST 20 ANOMALY ALERTS"
        )

    st.caption(
        f"Bundled/local CSV live-file rows: {live_count:,} | "
        f"New readings generated in this session: {len(session_readings):,}. "
        "Synthetic readings are generated at 10-second intervals for this session only."
    )


if page == 'Overview':

    # ---------------- CONSUMPTION TREND ----------------

    section("📈 CONSUMPTION TREND")

    trend_data = df.copy()

    trend_data["timestamp"] = pd.to_datetime(
        trend_data["timestamp"],
        errors="coerce"
    )

    trend_data = trend_data.dropna(
        subset=["timestamp", "energy_kwh"]
    )

    trend_data = trend_data.sort_values("timestamp")

    # Limit chart points for faster rendering
    if len(trend_data) > 2000:
        trend_data = trend_data.tail(2000)

    fig = px.line(
        trend_data,
        x="timestamp",
        y="energy_kwh",
        color="meter_id",
        title="Electricity Consumption Over Time",
        labels={
            "timestamp": "Time",
            "energy_kwh": "Energy Consumption (kWh)",
            "meter_id": "Electricity Meter"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        height=450,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ---------------- PEAK CONSUMPTION ----------------

    section("📈 PEAK CONSUMPTION ANALYSIS")

    peak_row = df.loc[df["energy_kwh"].idxmax()]

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "PEAK ENERGY",
        f"{peak_row['energy_kwh']:.2f} kWh"
    )

    p2.metric(
        "METER",
        str(peak_row["meter_id"])
    )

    p3.metric(
        "PEAK VOLTAGE",
        f"{peak_row['voltage_v']:.2f} V"
    )

    st.caption(
        f"Peak reading recorded at: {peak_row['timestamp']}"
    )


    # ---------------- SEVERITY DISTRIBUTION ----------------

    section("🚨 ALERT SEVERITY DISTRIBUTION")

    severity_data = (
        df["severity"]
        .value_counts()
        .rename_axis("Severity")
        .reset_index(name="Count")
    )

    fig_severity = px.pie(
        severity_data,
        names="Severity",
        values="Count",
        hole=0.55,
        title="Reading Severity Breakdown"
    )

    fig_severity.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5EDF5")
    )

    st.plotly_chart(
        fig_severity,
        use_container_width=True
    )




if page == 'Anomaly Detection':
    # ---------------- ANOMALY DISTRIBUTION ----------------

    section("🔍 ANOMALY DISTRIBUTION")

    abnormal_data = df[
        df["status"] == "ABNORMAL"
    ].copy()

    if not abnormal_data.empty:

        reason_counts = (
            abnormal_data["anomaly_reason"]
            .str.split(", ")
            .explode()
            .value_counts()
            .rename_axis("Anomaly")
            .reset_index(name="Count")
        )

        fig_anomaly = px.bar(
            reason_counts,
            x="Anomaly",
            y="Count",
            color="Anomaly",
            text="Count",
            title="Detected Anomaly Categories"
        )

        fig_anomaly.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E5EDF5"),
            showlegend=False
        )

        st.plotly_chart(
            fig_anomaly,
            use_container_width=True
        )

    else:
        st.success(
            "No rule-based anomalies detected in selected readings."
        )
    # ---------------- LATEST ALERTS ----------------

    latest_alerts = (
        df[df["status"] == "ABNORMAL"]
        .sort_values("timestamp", ascending=False)
        .head(5)
    )

    show_table(
        latest_alerts[
            [
                "meter_id", "timestamp", "energy_kwh",
                "voltage_v", "current_a", "severity",
                "anomaly_reason"
            ]
        ],
        "🚨 LATEST INSTANT ALERTS - TOP 5"
    )


    # ---------------- SMART ALERT DIAGNOSIS ----------------

    section("🧠 SMART ALERT DIAGNOSIS")

    if not latest_alerts.empty:

        for _, alert in latest_alerts.iterrows():

            with st.expander(
                f"{alert['meter_id']} | {alert['severity']} | "
                f"{alert['timestamp']}"
            ):

                st.write(
                    "**Detected issue:**",
                    alert["anomaly_reason"]
                )

                st.write(
                    "**Explanation:**",
                    alert["alert_explanation"]
                )

                st.write(
                    "**Recommended action:**",
                    alert["recommendation"]
                )

    else:
        st.info(
            "No alert diagnosis is required at this moment."
        )


    # ---------------- COMPLETE ANOMALY REPORT ----------------

    all_alerts = (
        df[df["status"] == "ABNORMAL"]
        .sort_values("timestamp", ascending=False)
    )

    show_table(
        all_alerts[
            [
                "meter_id", "timestamp", "energy_kwh",
                "voltage_v", "current_a", "anomaly_reason",
                "severity", "combined_status"
            ]
        ],
        "📋 COMPLETE ANOMALY REPORT"
    )




if page == 'Meter Health':
    # ---------------- METER HEALTH AND RISK ----------------

    section("🛡️ METER HEALTH & RISK ASSESSMENT")

    meter_health = (
        df.groupby("meter_id")
        .agg(
            total_readings=("status", "count"),
            abnormal_readings=(
                "status",
                lambda x: x.eq("ABNORMAL").sum()
            ),
            average_energy=("energy_kwh", "mean"),
            average_voltage=("voltage_v", "mean"),
            average_current=("current_a", "mean")
        )
        .reset_index()
    )

    meter_health["risk_score"] = (
        meter_health["abnormal_readings"]
        .div(meter_health["total_readings"])
        .mul(100)
        .round(2)
    )

    meter_health["health_indicator"] = (
        100 - meter_health["risk_score"]
    ).round(2)

    meter_health["risk_level"] = np.select(
        [
            meter_health["risk_score"] >= 50,
            meter_health["risk_score"] >= 20
        ],
        [
            "HIGH RISK",
            "MEDIUM RISK"
        ],
        default="LOW RISK"
    )

    show_table(
        meter_health,
        "METER HEALTH REPORT"
    )
    # ---------------- METER PERFORMANCE RANKING ----------------

    ranking = (
        meter_health.sort_values(
            "risk_score",
            ascending=True
        ).reset_index(drop=True)
    )

    ranking.insert(
        0,
        "Rank",
        range(1, len(ranking) + 1)
    )

    show_table(
        ranking[
            [
                "Rank", "meter_id", "risk_score",
                "health_indicator", "risk_level"
            ]
        ],
        "🏆 METER PERFORMANCE RANKING"
    )

    st.caption(
        "Ranking is based on the percentage of rule-based abnormal "
        "readings. It is not a guarantee of meter safety."
    )


    # ---------------- SUSPICIOUS USAGE INVESTIGATION ----------------

    section("🔎 SUSPICIOUS USAGE INVESTIGATION")

    investigation = (
        df.groupby("meter_id")
        .agg(
            total_readings=("status", "count"),
            abnormal_readings=(
                "status",
                lambda x: (x == "ABNORMAL").sum()
            )
        )
        .reset_index()
    )

    investigation["anomaly_rate"] = (
        investigation["abnormal_readings"]
        / investigation["total_readings"] * 100
    ).round(2)


    def investigation_priority(rate):
        if rate >= 50:
            return "HIGH PRIORITY"
        if rate >= 20:
            return "MEDIUM PRIORITY"
        return "LOW PRIORITY"


    investigation["priority"] = (
        investigation["anomaly_rate"].apply(
            investigation_priority
        )
    )

    show_table(
        investigation,
        "METER INVESTIGATION SUMMARY"
    )

    st.caption(
        "Investigation flags are monitoring indicators only. "
        "Abnormal readings do not prove electricity theft or tampering."
    )


    # ---------------- CONSUMPTION MONITORING INDICATOR ----------------

    section("⚡ CONSUMPTION MONITORING INDICATOR")

    abnormal_rate = (
        total_abnormal / total_readings * 100
    ) if total_readings else 0

    monitoring_indicator = 100 - abnormal_rate

    e1, e2, e3 = st.columns(3)

    e1.metric(
        "TOTAL READINGS",
        total_readings
    )

    e2.metric(
        "ABNORMAL READING RATE",
        f"{abnormal_rate:.2f}%"
    )

    e3.metric(
        "MONITORING INDICATOR",
        f"{monitoring_indicator:.2f}%"
    )

    st.progress(
        float(monitoring_indicator / 100)
    )

    st.caption(
        "Monitoring indicator = 100% minus abnormal reading percentage. "
        "It is not a measurement of physical electricity efficiency."
    )




if page == 'Analytics & Forecast':
    # ---------------- METER COMPARISON ----------------

    section("📊 METER COMPARISON ANALYTICS")

    meter_comparison = (
        df.groupby("meter_id")
        .agg(
            average_energy=("energy_kwh", "mean"),
            average_voltage=("voltage_v", "mean"),
            average_current=("current_a", "mean")
        )
        .reset_index()
    )

    comparison_metric = st.selectbox(
        "Choose comparison parameter",
        [
            "average_energy",
            "average_voltage",
            "average_current"
        ],
        format_func=lambda value: {
            "average_energy": "Average Energy (kWh)",
            "average_voltage": "Average Voltage (V)",
            "average_current": "Average Current (A)"
        }[value]
    )

    fig_comparison = px.bar(
        meter_comparison,
        x="meter_id",
        y=comparison_metric,
        color="meter_id",
        text_auto=".2f",
        title="Meter Performance Comparison"
    )

    fig_comparison.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5EDF5"),
        showlegend=False
    )

    st.plotly_chart(
        fig_comparison,
        use_container_width=True
    )


    # ---------------- LATEST ELECTRICITY READINGS ----------------

    section("📟 LATEST ELECTRICITY READINGS")

    latest_readings = (
        df.sort_values(
            "timestamp",
            ascending=False
        )
        .head(10)
        .copy()
    )

    show_table(
        latest_readings[
            [
                "meter_id", "timestamp", "energy_kwh",
                "voltage_v", "current_a", "severity",
                "combined_status"
            ]
        ],
        "LATEST 10 METER READINGS"
    )


if page == 'AI / ML Analysis':
    # ---------------- MACHINE LEARNING REPORT ----------------

    section("🤖 MACHINE LEARNING ANOMALY REPORT")

    ml_alerts = (
        df.loc[df["ml_anomaly"].eq(True)]
        .sort_values("timestamp", ascending=False)
    )

    m1, m2 = st.columns(2)

    m1.metric(
        "TOTAL ML ANOMALIES",
        len(ml_alerts)
    )

    m2.metric(
        "ML NORMAL READINGS",
        len(df) - len(ml_alerts)
    )

    if not ml_alerts.empty:

        display_ml_alerts = ml_alerts.head(100)

        show_table(
            display_ml_alerts[
                [
                    "meter_id", "timestamp", "energy_kwh",
                    "voltage_v", "current_a", "ml_anomaly",
                    "combined_status"
                ]
            ],
            "LATEST 100 ISOLATION FOREST DETECTION RESULTS"
        )

        st.caption(
            f"Showing the latest {len(display_ml_alerts)} "
            f"of {len(ml_alerts)} ML anomalies."
        )

    else:
        st.success(
            "No statistical outliers identified by ML."
        )

    st.caption(
        "Isolation Forest identifies unusual patterns. An ML anomaly "
        "is a statistical outlier, not proof of theft or equipment failure."
    )
    # ---------------- COMBINED INTELLIGENCE REPORT ----------------

    section("🧠 COMBINED INTELLIGENCE REPORT")

    combined_summary = (
        df["combined_status"]
        .value_counts()
        .rename_axis("Detection Result")
        .reset_index(name="Count")
    )

    show_table(
        combined_summary,
        "RULE-BASED + MACHINE LEARNING SUMMARY"
    )

    fig_combined = px.bar(
        combined_summary,
        x="Detection Result",
        y="Count",
        color="Detection Result",
        text="Count",
        title="Combined Detection Analysis"
    )

    fig_combined.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5EDF5")
    )

    st.plotly_chart(
        fig_combined,
        use_container_width=True
    )




if page == 'Analytics & Forecast':
    # ---------------- ENERGY FORECASTING ----------------


    section("🔮 ENERGY CONSUMPTION FORECASTING")

    st.write(
        "Estimate future energy consumption using recent electricity "
        "usage patterns and a short-term linear regression model."
    )

    forecast_meters = sorted(
        df["meter_id"].astype(str).unique().tolist()
    )

    forecast_meter = st.selectbox(
        "Select meter for forecasting",
        forecast_meters,
        key="forecast_meter"
    )

    forecast_data = (
        df[df["meter_id"].astype(str) == forecast_meter]
        .sort_values("timestamp")
        .copy()
    )

    forecast_data["energy_kwh"] = pd.to_numeric(
        forecast_data["energy_kwh"], errors="coerce"
    )

    forecast_data = forecast_data.dropna(
        subset=["timestamp", "energy_kwh"]
    )

    if len(forecast_data) >= 5:

        try:
            # Use recent readings instead of the entire history
            recent_data = forecast_data.tail(60).copy()

            recent_data["time_numeric"] = (
                recent_data["timestamp"]
                - recent_data["timestamp"].min()
            ).dt.total_seconds()

            recent_data = recent_data.drop_duplicates(
                subset=["time_numeric"]
            )

            if len(recent_data) < 5:
                st.info("More unique readings are required.")
            else:
                X = recent_data[["time_numeric"]].values
                y = recent_data["energy_kwh"].values

                forecast_model = LinearRegression()
                forecast_model.fit(X, y)

                last_time = float(
                    recent_data["time_numeric"].max()
                )

                time_steps = (
                    recent_data["time_numeric"]
                    .diff()
                    .dropna()
                )

                positive_steps = time_steps[
                    time_steps > 0
                ]

                interval_seconds = (
                    float(positive_steps.median())
                    if not positive_steps.empty
                    else 300.0
                )

                future_times = [
                    last_time + interval_seconds * i
                    for i in range(1, 7)
                ]

                future_predictions = forecast_model.predict(
                    pd.DataFrame({
                        "time_numeric": future_times
                    }).values
                )

                # Prevent physically impossible negative predictions
                future_predictions = [
                    max(0.0, float(value))
                    for value in future_predictions
                ]

                future_dates = [
                    recent_data["timestamp"].max()
                    + pd.to_timedelta(
                        interval_seconds * i,
                        unit="s"
                    )
                    for i in range(1, 7)
                ]

                historical_chart = recent_data[
                    ["timestamp", "energy_kwh"]
                ].copy()

                historical_chart["Type"] = "Historical"

                future_chart = pd.DataFrame({
                    "timestamp": future_dates,
                    "energy_kwh": future_predictions,
                    "Type": "Forecast"
                })

                combined_forecast = pd.concat(
                    [historical_chart, future_chart],
                    ignore_index=True
                )

                fig_forecast = px.line(
                    combined_forecast,
                    x="timestamp",
                    y="energy_kwh",
                    color="Type",
                    markers=True,
                    title=f"Smart Energy Forecast - {forecast_meter}"
                )

                fig_forecast.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#E5EDF5"),
                    xaxis_title="Time",
                    yaxis_title="Energy Consumption (kWh)"
                )

                st.plotly_chart(
                    fig_forecast,
                    use_container_width=True
                )

                f1, f2, f3 = st.columns(3)

                f1.metric(
                    "NEXT ESTIMATED READING",
                    f"{future_predictions[0]:.3f} kWh"
                )

                f2.metric(
                    "SIXTH ESTIMATED READING",
                    f"{future_predictions[-1]:.3f} kWh"
                )

                f3.metric(
                    "RECENT AVERAGE",
                    f"{recent_data['energy_kwh'].mean():.3f} kWh"
                )

                forecast_table = pd.DataFrame({
                    "Forecast Time": future_dates,
                    "Predicted Energy (kWh)": [
                        round(value, 3)
                        for value in future_predictions
                    ]
                })

                show_table(
                    forecast_table,
                    "SIX-READING SMART FORECAST"
                )

        except Exception as exc:
            st.warning(
                f"Forecast could not be generated: {exc}"
            )

    else:
        st.info(
            "At least 5 readings are required for forecasting."
        )

    st.caption(
        "Forecasts use recent historical trends. They are experimental "
        "estimates based on simulated readings, not guaranteed predictions."
    )





if page == 'Reports & Downloads':
    # ---------------- DOWNLOAD CENTRE ----------------

    section("📥 REPORT DOWNLOAD CENTRE")

    complete_report = df.copy()

    anomaly_report = df[
        df["status"] == "ABNORMAL"
    ].copy()

    ml_report = df[
        df["ml_anomaly"] == True
    ].copy()

    combined_report = df[
        df["combined_status"] != "NORMAL"
    ].copy()

    d1, d2 = st.columns(2)

    with d1:
        st.download_button(
            "⬇️ DOWNLOAD ANOMALY REPORT",
            data=anomaly_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="RAMA_GRID_Anomaly_Report.csv",
            mime="text/csv",
            use_container_width=True
        )

    with d2:
        st.download_button(
            "⬇️ DOWNLOAD COMPLETE REPORT",
            data=complete_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="RAMA_GRID_Complete_Report.csv",
            mime="text/csv",
            use_container_width=True
        )

    d3, d4 = st.columns(2)

    with d3:
        st.download_button(
            "⬇️ DOWNLOAD ML REPORT",
            data=ml_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="RAMA_GRID_ML_Report.csv",
            mime="text/csv",
            use_container_width=True
        )

    with d4:
        st.download_button(
            "⬇️ DOWNLOAD COMBINED REPORT",
            data=combined_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="RAMA_GRID_Combined_Report.csv",
            mime="text/csv",
            use_container_width=True
        )


    # ---------------- SYSTEM INFORMATION ----------------

    section("ℹ️ SYSTEM INFORMATION")

    s1, s2, s3 = st.columns(3)

    s1.metric("DETECTION ENGINE", "RULE-BASED")
    s2.metric("AI ENGINE", "ISOLATION FOREST")
    s3.metric("FORECAST ENGINE", "LINEAR REGRESSION")

    st.caption(
        "RAMA GRID is a hackathon prototype using simulated electricity "
        "readings. Risk scores and alerts are monitoring indicators, "
        "not proof of theft, equipment damage or actual electricity loss."
    )




# ---------------- RAMANUJAN SUM ANALYSIS ----------------

if page == "Ramanujan Analysis":
    section("➗ RAMANUJAN SUMS — ELECTRICITY PATTERN ANALYSIS")
    st.info(
        "Ramanujan Sums are periodic mathematical functions. RAMA GRID "
        "uses them to examine recurring patterns in electricity readings. "
        "This is a complementary pattern-analysis tool, not a standalone "
        "electricity-theft or fault detector."
    )

    st.latex(
        r"c_q(n)=\sum_{\substack{1\leq k\leq q\\ \\gcd(k,q)=1}}"
        r"\cos\left(\frac{2\pi kn}{q}\right)"
    )
    st.write(
        "**Beginner explanation:** For a chosen q and n, the formula "
        "adds cosine values for integers k that share no common factor "
        "with q other than 1. The resulting sequence repeats every q "
        "samples and can be compared with electricity-use patterns."
    )

    section("1. RAMANUJAN SUM CALCULATOR")
    calc_q, calc_n = st.columns(2)
    with calc_q:
        q_value = st.number_input(
            "Enter q", min_value=1, max_value=100, value=5, step=1,
            key="rama_sum_q"
        )
    with calc_n:
        n_value = st.number_input(
            "Enter n", min_value=0, max_value=10000, value=2, step=1,
            key="rama_sum_n"
        )
    st.metric("RAMANUJAN SUM  c_q(n)", f"{ramanujan_sum(q_value, n_value):.4f}")

    section("2. ELECTRICITY PERIODICITY ANALYSIS")
    # Analyse one meter at a time, even when the sidebar is set to All Meters.
    if selected_meter == "All Meters":
        meter_choices = sorted(region_df["meter_id"].astype(str).unique().tolist())
        analysis_meter = st.selectbox(
            "Select a meter for Ramanujan analysis", meter_choices,
            key="rama_analysis_meter"
        ) if meter_choices else None
    else:
        analysis_meter = selected_meter
        st.caption(f"Selected meter: {analysis_meter}")

    if analysis_meter is None:
        st.warning("No meters are available for analysis under the current filters.")
    else:
        meter_signal = (
            region_df[region_df["meter_id"].astype(str) == str(analysis_meter)]
            .sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="last")
            .tail(500)
            .copy()
        )
        if len(meter_signal) < 8:
            st.warning("At least 8 readings are required. Generate or load more readings and try again.")
        else:
            energy_values = meter_signal["energy_kwh"].to_numpy(dtype=float)
            pattern_results = ramanujan_pattern_analysis(energy_values)
            if pattern_results.empty:
                st.info("The selected energy readings have too little variation for a useful comparison.")
            else:
                best = pattern_results.sort_values(
                    "Pattern similarity (%)", ascending=False
                ).iloc[0]
                m1, m2, m3 = st.columns(3)
                m1.metric("READINGS ANALYSED", len(energy_values))
                m2.metric("BEST CANDIDATE q", int(best["Candidate q (readings)"]))
                m3.metric("PATTERN SIMILARITY", f"{best['Pattern similarity (%)']:.2f}%")

                section("RAMANUJAN PATTERN SIMILARITY")
                ram_fig = px.bar(
                    pattern_results, x="Candidate q (readings)",
                    y="Pattern similarity (%)",
                    color="Pattern similarity (%)",
                    color_continuous_scale=["#8B5CF6", "#FFB547"],
                    title="Energy signal similarity to Ramanujan-sum bases"
                )
                ram_fig.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#E5EDF5"), height=400
                )
                st.plotly_chart(ram_fig, use_container_width=True)

                section("ENERGY READINGS USED")
                energy_fig = px.line(
                    meter_signal, x="timestamp", y="energy_kwh",
                    markers=True, title=f"Energy signal — {analysis_meter}"
                )
                energy_fig.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#E5EDF5"), height=340
                )
                st.plotly_chart(energy_fig, use_container_width=True)
                show_table(
                    pattern_results.sort_values("Pattern similarity (%)", ascending=False),
                    "CANDIDATE PERIOD RESULTS"
                )

                section("3. COMPARISON WITH EXISTING DETECTION")
                latest = meter_signal.sort_values("timestamp").iloc[-1]
                c1, c2, c3 = st.columns(3)
                c1.metric("RULE-BASED STATUS", str(latest.get("status", "N/A")))
                ml_value = latest.get("ml_anomaly", False)
                c2.metric("ISOLATION FOREST", "ANOMALY" if bool(ml_value) else "NORMAL")
                c3.metric("RAMANUJAN CANDIDATE", f"q = {int(best['Candidate q (readings)'])}")
                st.caption(
                    "The similarity score is a normalized mathematical comparison, "
                    "not an anomaly probability or accuracy score. q is measured in "
                    "number of readings, not minutes or hours. Interpreting it as "
                    "clock time requires evenly spaced readings. Rule-based and "
                    "Isolation Forest alerts remain separate indicators."
                )


# ---------------- FOOTER ----------------

st.markdown("""
<div style="margin-top:48px;padding:22px 0 8px;border-top:1px solid rgba(190,170,230,.14);
            display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;color:#A99FC0;font-size:12px;">
  <span><b style="color:#F4EFFC;">RAMA GRID</b> &middot; Intelligent electricity monitoring</span>
  <span>Simulated data &middot; Anomaly detection &middot; Machine learning</span>
  <span>v6.0</span>
</div>
""", unsafe_allow_html=True)
