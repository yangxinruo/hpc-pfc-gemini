"""Shared matplotlib style of the analysis figures (v3.x direction 1): one fixed color per network group (categorical
slots in a fixed order), recessive axes, thin marks."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
GROUPS = ("main", "alone128", "alone256", "alone512")
GROUP_COLOR = dict(zip(GROUPS, SERIES))
GROUP_NAME = {"main": "main (PFC + HPC)", "alone128": "PFC alone 128", "alone256": "PFC alone 256",
              "alone512": "PFC alone 512"}
FEAT_NAME = {"z": "trained z", "x": "input x (same step)", "untrained": "untrained z (same inputs)"}
FEAT_STYLE = {"z": dict(ls="-", marker="o", mfc=None), "x": dict(ls=":", marker="s", mfc="none"),
              "untrained": dict(ls="--", marker="^", mfc="none")}
PHASE_COLOR = {"study": SERIES[6], "delay": INK2, "query": SERIES[7]}


def group_of(label: str) -> str:
    return label.split("_")[0]


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6,
        "lines.markersize": 5, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 130, "savefig.dpi": 150,
        "savefig.bbox": "tight"})
    return plt
