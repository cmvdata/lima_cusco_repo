"""Theme & color palette — high-contrast, brand-faithful."""

import matplotlib as mpl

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

PALETTE_QUALITATIVE = [
    "#1E3A8A",
    "#C8102E",
    "#5C2D91",
    "#1B5FB4",
    "#1E8449",
    "#B45309",
    "#0F766E",
    "#0F172A",
]


def apply_matplotlib_theme():
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#0F172A",
        "axes.labelcolor": "#0F172A",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#94A3B8",
        "xtick.color": "#0F172A",
        "ytick.color": "#0F172A",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.frameon": False,
        "legend.fontsize": 11,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def airline_color(name: str, default: str = "#475569") -> str:
    return AIRLINE_COLORS.get(name, default)
