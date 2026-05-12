"""High-contrast theme constants for app charts and CSS overrides."""

import matplotlib as mpl
import streamlit as st

AIRLINE_COLORS = {
    "LATAM": "#C8102E",
    "JetSMART": "#5C2D91",
    "Sky Airline": "#1B5FB4",
    "Avianca": "#E2231A",
    "Boliviana de Aviación": "#1E8449",
    "New LCC": "#0F766E",
    "LAN Peru": "#C8102E",
    "TACA Peru": "#0F766E",
    "Star Peru": "#5C2D91",
    "Peruvian Airlines": "#1B5FB4",
}

PRIMARY = "#1E3A8A"
ACCENT = "#C8102E"
TEXT = "#0F172A"
MUTED = "#475569"
SOFT_BG = "#F1F5F9"


def apply_matplotlib_theme():
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": TEXT,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#94A3B8",
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.frameon": False,
        "legend.fontsize": 11,
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "figure.dpi": 110,
    })


def airline_color(name: str, default: str = MUTED) -> str:
    return AIRLINE_COLORS.get(name, default)


def inject_css() -> None:
    """Tighten Streamlit defaults: bigger headings, calmer sidebar, high-contrast text."""
    st.markdown(
        """
        <style>
            html, body, [class*="css"] { font-family: 'Inter', 'DejaVu Sans', sans-serif; }
            h1 { letter-spacing: -0.02em; color: #0F172A; }
            h2, h3 { color: #0F172A; }
            .stMetric label { color: #475569 !important; font-weight: 600; }
            .stMetric [data-testid="stMetricValue"] { color: #0F172A !important; }
            section[data-testid="stSidebar"] { background-color: #F1F5F9; border-right: 1px solid #E2E8F0; }
            section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3 { color: #0F172A; }
            div[data-testid="stMarkdownContainer"] p { color: #0F172A; }
            div[data-testid="stMarkdownContainer"] li { color: #0F172A; }
            div[data-baseweb="tab-list"] button { font-weight: 600; }
            div[data-baseweb="tab-list"] button[aria-selected="true"] {
                color: #1E3A8A !important; border-bottom-color: #1E3A8A !important;
            }
            .small-note { color: #475569; font-size: 0.86rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
