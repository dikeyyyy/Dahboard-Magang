"""Two-page IPB publication analytics dashboard.

Launch: streamlit run app.py
Data were prepared from bahan.zip and the supplied analysis notebook.
"""
from __future__ import annotations

from collections import Counter
from html import escape
from io import BytesIO
from pathlib import Path
import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BLUE = "#237bf1"
NAVY = "#102a5c"
GREEN = "#2abe7d"
PURPLE = "#a16be2"
ORANGE = "#ffab19"
TEAL = "#31b3bc"
COLORS = [BLUE, GREEN, PURPLE, ORANGE, TEAL, "#f3768c", "#4765c9", "#f98a50", "#7baf57", "#8b73df"]
CHART_CONFIG = {"displayModeBar": False, "responsive": True, "scrollZoom": False}

st.set_page_config(
    page_title="IPB Publication Analytics",
    page_icon=str(ROOT / "assets" / "ipb_logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_data():
    df = pd.read_csv(DATA_DIR / "publications.csv.gz", low_memory=False)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype(int)
    df["cluster"] = pd.to_numeric(df["cluster"], errors="coerce").astype(int)
    df["Citation count"] = pd.to_numeric(df["Citation count"], errors="coerce").fillna(0)
    summary = pd.read_csv(DATA_DIR / "cluster_summary.csv")
    weights = pd.read_csv(DATA_DIR / "keyword_weights.csv")
    coords = pd.read_csv(DATA_DIR / "cluster_coords.csv")
    return df, summary, weights, coords


@st.cache_data(show_spinner=False)
def distinct_authors(author_ids: tuple[str, ...], author_names: tuple[str, ...]) -> int:
    """Unique OpenAlex author IDs; use prefixed names only if IDs are missing."""
    people = set()
    for ids, names in zip(author_ids, author_names):
        if isinstance(ids, str) and ids.strip():
            people.update(x.strip() for x in ids.split("|") if x.strip())
        elif isinstance(names, str) and names.strip():
            people.update("name:" + x.strip().casefold() for x in names.split("|") if x.strip())
    return len(people)


def fmt(n: float | int) -> str:
    return f"{n:,.0f}"


def png_data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def style():
    st.markdown("""
    <style>
      :root { --ink:#09234f; --blue:#237bf1; --line:#e0e9f7; }
      html, body, [data-testid="stApp"] { background:#f4f7fd; color:#102a50; }
      .stApp [data-testid="stMain"] { color:#102a50; }
      /* The collapsed-sidebar toggle is otherwise almost invisible on light pages. */
      [data-testid="stSidebarCollapsedControl"],
      [data-testid="collapsedControl"] {
          background:#102d62 !important; border:1px solid #174780 !important;
          border-radius:10px !important; padding:4px !important;
          box-shadow:0 3px 12px #092b5861 !important;
          z-index:999 !important;
      }
      [data-testid="stSidebarCollapsedControl"] button,
      [data-testid="collapsedControl"] button {
          background:#102d62 !important; color:#fff !important; border-radius:8px !important;
      }
      [data-testid="stSidebarCollapsedControl"] button:hover,
      [data-testid="collapsedControl"] button:hover {background:#1e60a9 !important;}
      [data-testid="stSidebarCollapsedControl"] svg,
      [data-testid="collapsedControl"] svg {color:#fff !important; fill:#fff !important; stroke:#fff !important;}
      [data-testid="stSidebarCollapseButton"] button {color:#fff !important;}
      [data-testid="stSidebarCollapseButton"] svg {color:#fff !important;stroke:#fff !important;}
      [data-testid="stHeader"] { background:transparent; }
      [data-testid="stMainBlockContainer"] {
          max-width:1800px; padding:2.5rem clamp(0.8rem,2vw,1.65rem) 0.55rem !important;
      }
      .block-container {padding-bottom:0.55rem !important;}
      *, *::before, *::after {box-sizing:border-box;}
      .row-gap {height:12px;display:block;}
      /* Reserve an icon-width when the floating collapsed-sidebar control is present. */
      .stApp:has([data-testid="stSidebarCollapsedControl"]) .page-header {
          padding-left:46px !important;
      }
      @media(max-width:760px) {
        .stApp:has([data-testid="stSidebarCollapsedControl"]) .page-header {padding-left:42px !important;}
      }
      /* Streamlit 1.3x–1.5x collapsed sidebar trigger styling. */
      [data-testid="stSidebarCollapsedControl"],
      [data-testid="stSidebarCollapsedControl"] button,
      [data-testid="stSidebarCollapsedControl"] [data-testid^="stBaseButton"],
      [data-testid="collapsedControl"],
      [data-testid="collapsedControl"] button {
          background-color:#10366f !important;
          color:#ffffff !important;
          border-color:#10366f !important;
          border-radius:9px !important;
      }
      [data-testid="stSidebarCollapsedControl"] svg,
      [data-testid="collapsedControl"] svg,
      [data-testid="stSidebarCollapsedControl"] button svg {
          stroke:#ffffff !important; fill:none !important; color:#ffffff !important;
      }
      [data-testid="stSidebarCollapsedControl"]:hover,
      [data-testid="stSidebarCollapsedControl"] button:hover {background:#1a5eac !important;}

      [data-testid="stMain"] [data-testid="stVerticalBlock"] {row-gap:.85rem;}
      [data-testid="stSidebar"] {
          background: linear-gradient(160deg,#14356a 0%, #0d2a59 100%);
          border-right:1px solid #d9e6f7;
      }
      [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding:1.2rem 0.95rem; }
      [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
      [data-testid="stSidebar"] p,[data-testid="stSidebar"] label,
      [data-testid="stSidebar"] span,[data-testid="stSidebar"] div { color:#f7fbff; }
      /* Center the full crest; retain its natural aspect ratio to prevent clipping. */
      [data-testid="stSidebar"] [data-testid="stImage"] {
          display:flex; justify-content:center; align-items:center;
          width:100%; margin:0 auto 0.25rem;
          overflow:visible;
      }
      [data-testid="stSidebar"] [data-testid="stImage"] img {
          display:block; width:auto; max-width:100%; height:auto;
          object-fit:contain; object-position:center;
      }
      [data-testid="stSidebar"] .stRadio label [data-testid="stMarkdownContainer"] p {color:white!important;}
      .brand-name { font-size:25px; line-height:1.1; font-weight:800; color:white; margin:2px 0 4px; }
      .brand-sub { font-size:11px; color:#c5daff; margin-top:0; }
      .side-title { font-size:21px; font-weight:800; line-height:1.25; padding-top:22px; }
      .side-description { color:#d6e5ff !important; font-size:13px; line-height:1.5; padding:11px 0 25px; }
      [data-testid="stSidebar"] div[role="radiogroup"] { gap:8px; }
      [data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {display:none!important;}
      [data-testid="stSidebar"] div[role="radiogroup"] label {
          padding:12px 10px; border-radius:12px; transition:background .12s;
      }
      [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
          background:linear-gradient(95deg,#217df4,#3188ff); box-shadow:0 4px 12px #0a224d66;
      }
      [data-testid="stSidebar"] div[role="radiogroup"] label:hover {background:#25518b;}
      [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked):hover { background:#2678dd; }
      [data-testid="stSidebar"] div[role="radiogroup"] [data-testid="stMarkdownContainer"] p {
          font-weight:600; font-size:14px; color:white;
      }
      [data-testid="stSidebar"] div[role="radiogroup"] [data-testid="stRadioButtonIcon"] {display:none;}
      [data-testid="stSidebar"] hr { border-color:#36578b; }
      [data-testid="stSidebar"] summary {color:white;}
      [data-testid="stSidebar"] .stCaption {color:#c7dcfd !important;}
      .page-header {padding:8px 0 5px 0;min-width:0;}
      .page-title {font-size:clamp(22px,2vw,29px);font-weight:800;color:var(--ink);
          line-height:1.3;letter-spacing:-.5px;overflow-wrap:anywhere;}
      .page-title .hdr-icon { color:#277af0; margin-right:12px; }
      .page-subtitle {font-size:12px;color:#385578;margin:4px 0 4px 0;line-height:1.4;}
      .snapshot-tag {color:#1b5ea8;font-weight:650;}
      .kpi-card {min-height:118px;height:auto;width:100%;background:white;border:1px solid #dce6f7;border-radius:15px;
          padding:14px clamp(9px,1vw,15px);display:grid;grid-template-columns:minmax(40px,55px) minmax(0,1fr);
          align-items:start;gap:clamp(7px,.8vw,13px);box-shadow:0 1px 2px #1637680b;}
      .kpi-icon {width:100%;min-width:0;height:55px;border-radius:50%;display:flex;align-items:center;
          justify-content:center;font-size:29px;}
      .kpi-icon.blue {background:#e0edff;color:#237bf1;}
      .kpi-icon.green {background:#dff8ee;color:#29ac73;}
      .kpi-icon.purple {background:#f1e5ff;color:#985ee3;}
      .kpi-icon.orange {background:#fff1e1;color:#f3a00b;}
      .kpi-body {flex:1;min-width:0;}
      .kpi-val {font-size:clamp(18px,1.85vw,26px);font-weight:800;letter-spacing:-.4px;
          color:#08224d;line-height:1.2;overflow-wrap:anywhere;}
      .kpi-label {font-size:12px;font-weight:650;color:#2b4168;line-height:1.35;margin-top:6px;}
      .kpi-foot {font-size:11px;color:#647d9b;margin-top:6px;line-height:1.3;overflow-wrap:anywhere;}
      [data-testid="stVerticalBlockBorderWrapper"] {
          background:#fff; border:1px solid #dfe8f7; border-radius:15px; padding:0.05rem 0.2rem;
          box-shadow:0 1px 2px #102d660b;
      }
      .panel-title {font-size:16px;font-weight:800;color:#09234f;margin:2px 0 8px;}
      .panel-title .panel-icon {font-size:17px;color:#2581ee;margin-right:9px;}
      .panel-note {font-size:12px;color:#4f6580;margin-top:-3px;margin-bottom:7px;line-height:1.4;}
      [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
      [data-testid="stMain"] [data-testid="stCaptionContainer"] span {color:#546982 !important;}
      [data-testid="stMain"] [data-testid="stExpander"] summary,
      [data-testid="stMain"] [data-testid="stMarkdownContainer"] p {color:#162e54;}
      [data-testid="stMain"] div[data-baseweb="select"] span,
      [data-testid="stMain"] div[data-baseweb="select"] input {color:#17355f !important;}
      [data-testid="stMain"] .stPlotlyChart svg text,
      [data-testid="stMain"] .stPlotlyChart .svg-container .xtick text,
      [data-testid="stMain"] .stPlotlyChart .svg-container .ytick text {fill:#334b6a !important;}
      .category-legend {display:flex;flex-direction:column;gap:12px;padding:9px 4px;min-width:0;}
      .category-legend-row {display:flex;align-items:center;gap:9px;min-width:0;}
      .category-dot {width:11px;height:11px;flex:0 0 11px;border-radius:3px;}
      .category-label {font-size:12px;line-height:1.25;color:#1c355e;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;flex:1;}
      .category-percent {font-size:12px;font-weight:750;color:#233f65;white-space:nowrap;}
      .paper-title {font-size:15px;font-weight:800;color:#112b57;line-height:1.4;}
      .paper-meta {font-size:12px;color:#687e9d;margin-top:9px;line-height:1.45;}
      .paper-year {font-size:11px;color:#7c8ea9;margin-top:7px;}
      .citation-count {font-size:25px;font-weight:850;color:#247be8;margin:3px 0 8px;}
      .paper-art {width:clamp(64px,7vw,98px);height:clamp(70px,7vw,98px);border-radius:12px;background:#e6f6e9;display:flex;
          flex-shrink:0;align-items:center;justify-content:center;font-size:59px;}
      .paper-flex {display:flex;gap:12px;align-items:flex-start;min-height:118px;max-width:100%;}
      .paper-flex > div:last-child {min-width:0;flex:1;overflow-wrap:anywhere;}
      .paper-title {display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;}
      .paper-meta {display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;}
      [data-testid="stMain"] [data-testid="stHorizontalBlock"] > div {min-width:0;}
      .section-caption {font-size:12px;color:#667f9c;padding-top:2px;}
      .stSelectbox div[data-baseweb="select"] > div {border-color:#dfe7f5;border-radius:11px;background:white;}
      .stPlotlyChart { padding:0; }
      [data-testid="stMain"] .stPlotlyChart g.legend text {fill:#1a365c !important;}
      [data-testid="stMain"] .stPlotlyChart .annotation-text {fill:#0f2b56 !important;}
      [data-testid="stMain"] .stPlotlyChart .bartext {fill:#0d305e !important;}
      [data-testid="stDataFrame"] {border-radius:10px;}
      /* Cloud theme guard: keep the filters and publication links readable,
         even when the viewer/browser is using a dark Streamlit theme. */
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] div[role="combobox"],
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-testid="stSelectboxBase"],
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-testid="stSelectboxBase"] > div {
          background:#ffffff !important;
          background-color:#ffffff !important;
          color:#122b52 !important;
          border-color:#cad9eb !important;
          border-radius:10px !important;
          color-scheme:light !important;
      }
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] span,
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] input,
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-testid="stSelectboxBase"] span,
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-testid="stSelectboxBase"] input,
      [data-testid="stMain"] [data-testid="stSelectbox"] [role="combobox"] {
          color:#122b52 !important;
          -webkit-text-fill-color:#122b52 !important;
          caret-color:#122b52 !important;
      }
      [data-testid="stMain"] [data-testid="stSelectbox"] svg {
          fill:none !important;
          color:#234d80 !important;
          stroke:#234d80 !important;
      }
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
      [data-testid="stMain"] [data-testid="stSelectbox"] [data-testid="stSelectboxBase"]:hover {
          border-color:#6fa5e8 !important;
          background:#f6faff !important;
      }
      [data-baseweb="popover"] [role="listbox"],
      [data-baseweb="popover"] [role="option"],
      [data-testid="stSelectboxVirtualDropdown"],
      [data-testid="stSelectboxVirtualDropdown"] [role="option"] {
          background:#ffffff !important;
          color:#122b52 !important;
          color-scheme:light !important;
      }
      [data-baseweb="popover"] [role="option"]:hover,
      [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
      [data-baseweb="popover"] [aria-selected="true"],
      [data-testid="stSelectboxVirtualDropdown"] [aria-selected="true"] {
          background:#eaf3ff !important;
          color:#123f75 !important;
      }
      /* Default download buttons also use a white outlined style. */
      [data-testid="stMain"] [data-testid="stDownloadButton"] button,
      [data-testid="stMain"] [data-testid="stLinkButton"] a {
          background:#ffffff !important;
          color:#163a69 !important;
          border:1px solid #c7d7ec !important;
          border-radius:10px !important;
          box-shadow:none !important;
      }
      [data-testid="stMain"] [data-testid="stDownloadButton"] button:hover,
      [data-testid="stMain"] [data-testid="stLinkButton"] a:hover {
          background:#eaf3ff !important;
          color:#155aa9 !important;
          border-color:#86b2e9 !important;
      }
      [data-testid="stMain"] [data-testid="stDownloadButton"] button *,
      [data-testid="stMain"] [data-testid="stLinkButton"] a * {
          color:inherit !important;
          -webkit-text-fill-color:currentColor !important;
      }
      /* A standalone native link avoids host theme overrides on link_button. */
      .publication-link {
          display:flex; align-items:center; justify-content:center;
          min-height:40px; width:100%; padding:9px 14px;
          background:#ffffff !important; color:#163a69 !important;
          -webkit-text-fill-color:#163a69 !important;
          border:1px solid #c7d7ec; border-radius:10px;
          text-decoration:none !important;
          font-size:13px; font-weight:650; line-height:1.35;
          transition:background-color .15s,border-color .15s;
      }
      .publication-link:hover, .publication-link:focus-visible {
          background:#eaf3ff !important; color:#155aa9 !important;
          -webkit-text-fill-color:#155aa9 !important;
          border-color:#86b2e9;
          text-decoration:none !important;
      }
      .publication-link:focus-visible {outline:2px solid #237bf1;outline-offset:2px;}
      @media(max-width:1050px) {
        .kpi-card {min-height:118px;padding:12px 9px;gap:8px;grid-template-columns:40px minmax(0,1fr);}
        .kpi-val {font-size:clamp(17px,2.1vw,22px);}
        .kpi-icon {height:40px;font-size:23px;}
        .page-title {font-size:24px;}
        .paper-art {font-size:39px;}
      }
      @media(max-width:650px) {
        [data-testid="stMainBlockContainer"] {padding-top:2.75rem !important;}
        .kpi-card {min-height:106px;}
        .paper-title {font-size:13px;}
        .page-subtitle {font-size:11px;}
      }
    </style>
    """, unsafe_allow_html=True)


def show_header(title: str, subtitle: str, glyph: str, periods: list[str]):
    left, right = st.columns([6.4, 1.5], gap="large", vertical_alignment="center")
    with left:
        st.markdown(
            f'<div class="page-header"><div class="page-title"><span class="hdr-icon">{glyph}</span>'
            f'{escape(title)}</div><div class="page-subtitle">{escape(subtitle)} '
            '<span class="snapshot-tag">· Data: 4 Nov 2026</span></div></div>', 
            unsafe_allow_html=True,
        )
    with right:
        st.selectbox("Period", periods, key="period_select", label_visibility="collapsed")


def kpi(value: str, label: str, foot: str, icon: str, color: str):
    st.markdown(
        '<div class="kpi-card">'
        f'<div class="kpi-icon {color}">{icon}</div>'
        '<div class="kpi-body">'
        f'<div class="kpi-val">{escape(value)}</div>'
        f'<div class="kpi-label">{escape(label)}</div>'
        f'<div class="kpi-foot">{escape(foot)}</div>'
        '</div></div>', unsafe_allow_html=True,
    )


def panel(title: str, glyph: str, note: str = ""):
    st.markdown(
        f'<div class="panel-title"><span class="panel-icon">{glyph}</span>{escape(title)}</div>',
        unsafe_allow_html=True,
    )
    if note:
        st.markdown(f'<div class="panel-note">{escape(note)}</div>', unsafe_allow_html=True)


def chart_style(fig: go.Figure, height: int, margin: dict | None = None):
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=margin or dict(l=12, r=10, t=13, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color="#223d64", size=12),
        xaxis=dict(tickfont=dict(color="#334b6a", size=11),
                   title_font=dict(color="#223d64"), gridcolor="#e4ebf5"),
        yaxis=dict(tickfont=dict(color="#334b6a", size=11),
                   title_font=dict(color="#223d64"), gridcolor="#e4ebf5"),
        legend=dict(font=dict(color="#223d64", size=11), bgcolor="rgba(255,255,255,0)"),
        hoverlabel=dict(bgcolor="white", font_color="#12345b"),
        showlegend=False,
    )
    return fig


def annual_counts(df: pd.DataFrame):
    if df.empty:
        return pd.Series(dtype=int)
    years = np.arange(int(df.Year.min()), int(df.Year.max()) + 1)
    return df.groupby("Year").size().reindex(years, fill_value=0)


def chart_year_bar(annual: pd.Series) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=annual.index.astype(str).tolist(), y=annual.values,
        marker=dict(color=BLUE, line=dict(color="#1c72e8", width=1),
                    cornerradius=3),
        text=[fmt(v) for v in annual.values], textposition="outside",
        textfont=dict(size=11, color=NAVY),
        customdata=np.array(annual.index),
        hovertemplate="Year %{customdata}<br>%{y:,} publications<extra></extra>",
    ))
    chart_style(fig, 260, dict(l=10, r=10, t=27, b=14))
    fig.update_xaxes(showgrid=False, tickangle=0, tickfont=dict(size=11, color="#304c70"), title=None)
    fig.update_yaxes(showgrid=True, gridcolor="#eaf0fa", zeroline=False, rangemode="tozero", title=None)
    return fig


def cluster_breakdown(df: pd.DataFrame):
    """Five biggest clusters by publication volume and the aggregate remainder."""
    counts = df.cluster.value_counts()
    leading = counts.head(5)
    labels = [f"Cluster {int(cid):02d}" for cid in leading.index]
    values = [int(value) for value in leading]
    if len(counts) > 5:
        labels.append("Other clusters")
        values.append(int(counts.iloc[5:].sum()))
    return labels, values


def chart_top_clusters(df: pd.DataFrame) -> go.Figure:
    labels, values = cluster_breakdown(df)
    palette = [BLUE, GREEN, ORANGE, PURPLE, TEAL, "#c6d7ed"]
    fig = go.Figure(go.Pie(
        values=values, labels=labels, hole=.64, sort=False,
        marker=dict(colors=palette[:len(labels)], line=dict(color="white", width=2)),
        textinfo="none", showlegend=False,
        hovertemplate="%{label}<br>%{value:,} publications (%{percent})<extra></extra>",
    ))
    chart_style(fig, 245, dict(l=0, r=0, t=6, b=6))
    fig.add_annotation(text=f'<b>{fmt(len(df))}</b><br><span style="font-size:11px">Publications</span>',
                       x=.5, y=.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(color=NAVY, size=17), align="center")
    return fig


def render_cluster_legend(df: pd.DataFrame, summary: pd.DataFrame):
    labels, values = cluster_breakdown(df)
    lookup = summary.set_index("cluster")["top10_keyword"].to_dict()
    palette = [BLUE, GREEN, ORANGE, PURPLE, TEAL, "#c6d7ed"]
    total = sum(values)
    rows = []
    for label, value, color in zip(labels, values, palette):
        if label.startswith("Cluster "):
            cid = int(label.split()[1])
            terms = str(lookup.get(cid, "")).split(", ")
            topic = " · ".join(terms[:2])
            visible = f"{label} · {topic}" if topic else label
            tooltip = f"{label} — {lookup.get(cid, '')}"
        else:
            visible = label
            tooltip = label
        rows.append(
            '<div class="category-legend-row">'
            f'<div class="category-dot" style="background:{color}"></div>'
            f'<span class="category-label" title="{escape(tooltip, quote=True)}">{escape(visible)}</span>'
            f'<span class="category-percent">{value / total:.1%}</span>'
            '</div>'
        )
    st.markdown('<div class="category-legend">' + ''.join(rows) + '</div>', unsafe_allow_html=True)


def chart_cluster_citations(df: pd.DataFrame, summary: pd.DataFrame) -> go.Figure:
    """Top five clusters by summed OpenAlex citations in the active period."""
    top = df.groupby("cluster")["Citation count"].sum().nlargest(5).iloc[::-1]
    fig = go.Figure()
    if top.empty:
        return chart_style(fig, 245)
    topics = summary.set_index("cluster")["top10_keyword"].to_dict()
    labels = [f"Cluster {int(cid):02d}" for cid in top.index]
    fig.add_trace(go.Bar(
        y=labels, x=top.to_numpy(dtype=float), orientation="h",
        marker=dict(color=["#90b9fc", "#72a5f7", "#4b92ed", "#347fe6", BLUE]),
        text=[fmt(value) for value in top], textposition="outside",
        textfont=dict(color=NAVY, size=11),
        customdata=[str(topics.get(int(cid), "")) for cid in top.index],
        hovertemplate="%{y}<br>%{x:,.0f} citations<br>Keywords: %{customdata}<extra></extra>",
        cliponaxis=False,
    ))
    chart_style(fig, 245, dict(l=5, r=65, t=8, b=12))
    fig.update_xaxes(showgrid=True, gridcolor="#e5edf9", zeroline=False,
                     title=None, tickfont=dict(color="#405875", size=11))
    fig.update_yaxes(showgrid=False, automargin=True, title=None,
                     tickfont=dict(color="#2b4164", size=11))
    return fig


def render_top_paper(df: pd.DataFrame):
    if df.empty:
        st.info("No publications in this period.")
        return
    paper = df.nlargest(1, "Citation count").iloc[0]
    authors = str(paper["Author"]) if pd.notna(paper["Author"]) else "Author not available"
    short_author = authors.replace("|", ", ")
    if len(short_author) > 115:
        short_author = short_author[:112].rstrip() + "…"
    title = escape(str(paper.Title))
    source = str(paper.Source) if pd.notna(paper.Source) else "Source not recorded"
    st.markdown(
        '<div class="paper-flex"><div class="paper-art">🌿</div><div>'
        f'<div class="paper-title">{title}</div>'
        f'<div class="paper-meta">{escape(short_author)}</div>'
        f'<div class="paper-year">{escape(source)} · {int(paper.Year)}</div>'
        '</div></div>', unsafe_allow_html=True,
    )
    st.markdown('<div class="section-caption">❞ &nbsp; Citations</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="citation-count">{fmt(paper["Citation count"])}</div>', unsafe_allow_html=True)
    doi = paper.DOI if pd.notna(paper.DOI) else None
    if isinstance(doi, str) and doi.startswith(("https://doi.org/", "http://doi.org/")):
        # A regular anchor stays light even if Cloud uses a dark widget theme.
        safe_url = escape(doi, quote=True)
        st.markdown(
            f'<a class="publication-link" href="{safe_url}" target="_blank" '
            'rel="noopener noreferrer">View Publication ↗</a>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("DOI unavailable")


def chart_map(current: pd.DataFrame, summary: pd.DataFrame, coords: pd.DataFrame, top_n: int) -> go.Figure:
    counts = current.cluster.value_counts().rename("selected_size")
    vis = (summary.merge(coords, on="cluster", how="inner")
           .merge(counts, left_on="cluster", right_index=True, how="left"))
    vis["selected_size"] = vis["selected_size"].fillna(0).astype(int)
    vis = vis[vis.selected_size > 0].sort_values("selected_size", ascending=False).head(top_n)
    fig = go.Figure()
    for j, row in enumerate(vis.itertuples(index=False)):
        color = COLORS[j % len(COLORS)]
        s = float(row.selected_size)
        bubble = 22 + 1.23 * np.sqrt(s)
        fig.add_trace(go.Scatter(
            x=[row.x], y=[row.y], mode="markers+text", text=[str(int(row.cluster))],
            textposition="middle center", textfont=dict(size=11, color=NAVY, family="Arial Black"),
            marker=dict(size=bubble, color=color, opacity=.35, line=dict(color=color, width=2)),
            hovertext=[f"Cluster {int(row.cluster):02d}<br>{escape(str(row.nama))}<br>"
                       f"{fmt(s)} publications ({s / len(current):.1%})<br>"
                       f"{escape(str(row.field_dominan))}"],
            hovertemplate="%{hovertext}<extra></extra>", showlegend=False,
        ))
    chart_style(fig, 275, dict(l=6, r=6, t=8, b=6))
    fig.update_xaxes(zeroline=True, zerolinecolor="#d6e4f5", showgrid=True,
                     gridcolor="#edf2fb", title=None, showticklabels=False)
    fig.update_yaxes(zeroline=True, zerolinecolor="#d6e4f5", showgrid=True,
                     gridcolor="#edf2fb", title=None, showticklabels=False,
                     scaleanchor="x", scaleratio=1)
    return fig


def chart_keywords(weights: pd.DataFrame, cluster_id: int) -> go.Figure:
    df = weights[weights.cluster == cluster_id].nsmallest(10, "rank").copy()
    df["relative"] = df.weight / max(float(df.weight.max()), 1e-12)
    df = df.iloc[::-1]
    fig = go.Figure(go.Bar(
        y=df.keyword, x=df.relative, orientation="h",
        marker=dict(color=BLUE, line=dict(color="#1461c8", width=.35)),
        text=df.relative.map(lambda v: f"{v:.2f}"), textposition="outside",
        textfont=dict(size=10, color=NAVY),
        hovertemplate="%{y}<br>Relative c-TF-IDF: %{x:.2f}<extra></extra>",
    ))
    chart_style(fig, 270, dict(l=15, r=30, t=2, b=5))
    fig.update_xaxes(range=[0, 1.16], tick0=0, dtick=.25, showgrid=True,
                     gridcolor="#edf1fa", title=None, tickfont=dict(size=11, color="#304c70"))
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color="#304c70"), automargin=True)
    return fig


@st.cache_data(show_spinner=False, max_entries=24)
def make_cloud(keywords: tuple[str, ...]) -> bytes:
    freq = Counter()
    for s in keywords:
        if isinstance(s, str):
            freq.update({x.strip() for x in s.split("|") if x.strip()})
    if not freq:
        return b""
    # No inferred keywords: every term comes from uploaded publications.
    pal = ["#287ced", "#2eac6c", "#ee9915", "#8b66d9", "#1f7899", "#5669a9"]
    wc = WordCloud(width=900, height=465, background_color="white", max_words=55,
                   random_state=22, prefer_horizontal=.89, collocations=False,
                   margin=7, color_func=lambda *args, **kwargs: pal[hash(args[0]) % len(pal)])
    wc.generate_from_frequencies(freq)
    out = BytesIO()
    wc.to_image().save(out, format="PNG")
    return out.getvalue()


def chart_cluster_trends(current: pd.DataFrame, years: list[int], selected: int) -> go.Figure:
    leading = current.cluster.value_counts().head(5).index.astype(int).tolist()
    if selected not in leading:
        leading[-1] = selected
    counts = current[current.cluster.isin(leading)].groupby(["Year", "cluster"]).size()
    fig = go.Figure()
    for j, cid in enumerate(leading):
        values = [int(counts.get((year, cid), 0)) for year in years]
        fig.add_trace(go.Scatter(
            x=[str(y) for y in years], y=values, mode="lines+markers",
            name=f"Cluster {cid:02d}",
            line=dict(color=COLORS[j], width=2.3), marker=dict(size=5),
            hovertemplate="%{x}<br>%{y:,} publications<extra>" + f"Cluster {cid:02d}" + "</extra>",
        ))
    chart_style(fig, 270, dict(l=12, r=10, t=15, b=5))
    fig.update_layout(showlegend=True, legend=dict(orientation="v", x=1.0, xanchor="left", y=.96,
                                                   font=dict(size=11, color=NAVY)), margin=dict(l=12,r=6,t=20,b=8))
    fig.update_xaxes(domain=[0, .80], showgrid=False, tickfont=dict(size=11, color="#304c70"))
    fig.update_yaxes(showgrid=True, gridcolor="#eaf0f8", zeroline=False, rangemode="tozero")
    return fig


def five_year_periods(df: pd.DataFrame) -> list[str]:
    """Calendar-aligned five-year buckets (2020–2024, 2015–2019, etc)."""
    lo, hi = int(df.Year.min()), int(df.Year.max())
    return ["All Years"] + [
        f"{start}–{min(start + 4, hi)}"
        for start in range((hi // 5) * 5, (lo // 5) * 5 - 1, -5)
    ]


def recent_years(df: pd.DataFrame, selected_period: str) -> list[int]:
    if df.empty:
        return []
    yrs = sorted(int(x) for x in df.Year.unique())
    if selected_period == "All Years":
        # Show latest 10 in visual charts; KPI still summarizes every available year.
        m = int(df.Year.max())
        return list(range(max(min(yrs), m - 9), m + 1))
    return list(range(min(yrs), max(yrs) + 1))


def overview(df: pd.DataFrame, summary: pd.DataFrame, period: str):
    years = recent_years(df, period)
    a = distinct_authors(tuple(df["Author IDs"].fillna("")), tuple(df.Author.fillna("")))
    year_label = f"{df.Year.min()}–{df.Year.max()}" if len(df) else "—"
    c1, c2, c3, c4 = st.columns(4, gap="small")
    with c1:
        kpi(fmt(len(df)), "Total Publications", "IPB-affiliated publications", "▤", "blue")
    with c2:
        kpi(fmt(a), "Total Authors", "Unique author IDs", "♟", "green")
    with c3:
        kpi(fmt(df["Citation count"].sum()), "Total Citations", "Sum of OpenAlex citations", "❞", "purple")
    with c4:
        kpi(year_label, "Publication Years", "Publication year range", "▦", "orange")

    st.markdown('<div class="row-gap"></div>', unsafe_allow_html=True)
    left, right = st.columns([1.85, .97], gap="small")
    with left:
        with st.container(border=True):
            panel("Publications by Year", "▥",
                  "Last 10 years shown; KPI above covers all years." if period == "All Years" else "Counts in the selected period.")
            ann = annual_counts(df).reindex(years, fill_value=0)
            st.plotly_chart(chart_year_bar(ann), use_container_width=True, config=CHART_CONFIG)
    with right:
        with st.container(border=True):
            panel("Most Cited Paper", "🏆")
            render_top_paper(df)

    left, right = st.columns([1.08, 1.00], gap="small")
    with left:
        with st.container(border=True):
            panel("Top 5 Clusters", "◕", "Five largest clusters by number of publications.")
            doughnut_col, legend_col = st.columns([.90, 1.10], gap="small", vertical_alignment="center")
            with doughnut_col:
                st.plotly_chart(chart_top_clusters(df), use_container_width=True, config=CHART_CONFIG)
            with legend_col:
                render_cluster_legend(df, summary)
    with right:
        with st.container(border=True):
            panel("Top 5 Clusters by Citations", "♧", "Total citations by cluster in the selected period.")
            st.plotly_chart(chart_cluster_citations(df, summary),
                            use_container_width=True, config=CHART_CONFIG)

    with st.expander("Explore the most cited publications"):
        cols = ["Title", "Year", "Citation count", "Source", "Field", "DOI"]
        st.dataframe(df.nlargest(30, "Citation count")[cols], hide_index=True, use_container_width=True)
        st.download_button("Download filtered publications (CSV)",
                           df[cols].to_csv(index=False).encode("utf-8-sig"),
                           file_name="ipb_publications_filtered.csv", mime="text/csv")


def clusters_page(df: pd.DataFrame, summary: pd.DataFrame, weights: pd.DataFrame,
                  coords: pd.DataFrame, period: str):
    counts = df.cluster.value_counts()
    ncl = int(counts.size)
    citation_rank = df.groupby("cluster")["Citation count"].sum().sort_values(ascending=False)
    top_cited_id = int(citation_rank.index[0])
    top_cited_count = float(citation_rank.iloc[0])
    largest_id = int(counts.index[0])
    largest_val = int(counts.iloc[0])
    c1, c2, c3, c4 = st.columns(4, gap="small")
    with c1:
        kpi(fmt(ncl), "Total Clusters", "Method: UMAP + HDBSCAN", "▱", "green")
    with c2:
        kpi(fmt(largest_val), "Largest Cluster", f"Cluster {largest_id:02d} · {largest_val/len(df):.1%} of data", "✤", "purple")
    with c3:
        kpi(fmt(len(df)/max(ncl, 1)), "Average Cluster Size", "Publications per active cluster", "⚖", "orange")
    with c4:
        kpi(fmt(top_cited_count), "Most Cited Cluster", f"Cluster {top_cited_id:02d} · total citations", "◆", "blue")

    st.markdown('<div class="row-gap"></div>', unsafe_allow_html=True)
    left, right = st.columns([1.12, 1.12], gap="small")
    with left:
        with st.container(border=True):
            hleft, hright = st.columns([1.0, .42], gap="small", vertical_alignment="center")
            with hleft:
                panel("Intertopic Distance Map", "♧")
            with hright:
                npoints = st.selectbox("Visible", [15, 25, 40, 80, 128], index=1,
                                       key="map_n", label_visibility="collapsed",
                                       format_func=lambda n: f"Top {n}")
            st.plotly_chart(chart_map(df, summary, coords, npoints),
                            use_container_width=True, config=CHART_CONFIG)
            st.caption("2D MDS of TF-IDF keyword profiles; not the notebook's UMAP embedding. Bubble size = publications in filter.")
    with right:
        with st.container(border=True):
            hleft, hright = st.columns([1.0, .88], gap="small", vertical_alignment="center")
            with hleft:
                panel("Keywords per Cluster", "❀")
            with hright:
                names = summary.set_index("cluster")["nama"].to_dict()
                options = counts.index.astype(int).tolist()
                chosen = st.selectbox(
                    "Cluster", options, key="selected_cluster", label_visibility="collapsed",
                    format_func=lambda cid: f"Cluster {cid:02d}",
                )
            st.plotly_chart(chart_keywords(weights, chosen),
                            use_container_width=True, config=CHART_CONFIG)
            st.caption(f"Cluster {chosen:02d}: {names.get(chosen, '')}. Bars are relative c-TF-IDF importance (full dataset).")

    left, right = st.columns([1.12, 1.12], gap="small")
    with left:
        with st.container(border=True):
            hleft, hright = st.columns([1, .66], gap="small", vertical_alignment="center")
            with hleft:
                panel("Word Cloud", "☁")
            with hright:
                cloud_scope = st.selectbox("Scope", ["All Publications", "Selected Cluster"],
                                           key="cloud_scope", label_visibility="collapsed")
            subset = df if cloud_scope == "All Publications" else df[df.cluster == chosen]
            img = make_cloud(tuple(subset.Keyword.fillna("")))
            if img:
                st.image(img, use_container_width=True)
            else:
                st.info("No keyword data.")
            st.caption(f"Keyword frequencies · {fmt(len(subset))} publications in current scope")
    with right:
        with st.container(border=True):
            panel("Publication Trends by Cluster", "♧", "Five largest clusters in the selected period; selected cluster is included.")
            years = recent_years(df, period)
            st.plotly_chart(chart_cluster_trends(df, years, chosen),
                            use_container_width=True, config=CHART_CONFIG)
            st.caption("With All Years selected, the chart displays the latest 10 publication years." if period == "All Years" else "Publication counts in the selected five-year period.")

    with st.expander("Explore clusters and publications"):
        c1, c2 = st.columns([.58, 1], gap="large")
        with c1:
            detail = summary[summary.cluster == chosen].iloc[0]
            st.markdown(f"**Cluster {chosen:02d}**")
            st.write(detail["nama"])
            st.write(f"**Dominant field:** {detail['field_dominan']}")
            st.write(f"**Publications in selected period:** {fmt(counts.get(chosen, 0))}")
            st.write(f"**Field purity (full dataset):** {detail['purity_field']:.1%}")
            st.write(f"**Research category:** {detail['kategori']}")
        with c2:
            rows = (df[df.cluster == chosen]
                    .sort_values("Citation count", ascending=False)
                    [["Title", "Year", "Citation count", "Field", "DOI"]])
            st.dataframe(rows.head(70), hide_index=True, use_container_width=True)
            st.download_button("Download this cluster (CSV)", rows.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"ipb_cluster_{chosen:02d}.csv", mime="text/csv")


def app():
    style()
    if not (DATA_DIR / "publications.csv.gz").exists():
        st.error("Data not found. Check the 'data/' directory or follow README.md.")
        st.stop()
    df, summary, weights, coords = get_data()

    with st.sidebar:
        logo_path = ROOT / "assets" / "ipb_logo.png"
        if logo_path.exists():
            st.image(str(logo_path), width=136)
        st.markdown('<div class="brand-name">IPB University</div>'
                    '<div class="brand-sub">Bogor Indonesia</div>', unsafe_allow_html=True)
        st.markdown('<div class="side-title">IPB Publication<br>Analytics</div>'
                    '<div class="side-description">Explore scientific publications and research clusters from OpenAlex.<br>'
                    '<b>Data snapshot: 4 Nov 2026</b></div>',
                    unsafe_allow_html=True)
        page = st.radio("Pages", ["1. Overview", "2. Publication Clusters"],
                        label_visibility="collapsed", key="nav_page")

    period_options = five_year_periods(df)
    # Period selection is shared by both pages.
    is_overview = page == "1. Overview"
    if is_overview:
        show_header("1. Overview", "General overview of IPB scientific publications", "▥", period_options)
    else:
        show_header("2. Publication Clusters", "Exploring research topics from UMAP + HDBSCAN and c-TF-IDF", "✤", period_options)

    selected_period = st.session_state.period_select
    if selected_period == "All Years":
        filtered = df
    else:
        first, last = map(int, selected_period.split("–"))
        filtered = df[df.Year.between(first, last)]

    if filtered.empty:
        st.info("No publications match the selected period.")
        return
    if is_overview:
        overview(filtered, summary, selected_period)
    else:
        clusters_page(filtered, summary, weights, coords, selected_period)


if __name__ == "__main__":
    app()
