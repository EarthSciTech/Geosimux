"""Static figures for material-point studies (matplotlib, optional dependency ``[plot]``).

Visual rules (validated palette, docs/02 §6):

* Model identity is encoded by colour, in a fixed slot order that never changes between
  figures: L1 = slot 1 (blue), L2a = slot 2 (orange), L2a + recovery = slot 3 (aqua). These
  three slots pass the colour-vision-deficiency checks for all pairs.
* Identity is never colour alone: every figure with ≥ 2 series has a legend, and line style
  is a second channel (continuous = solid, cyclic = dashed). Slot 3 sits below 3:1 contrast
  on white, which is why the legend, line style and CSV tables are mandatory.
* 2 px lines, hairline recessive grid, one y-axis per panel (no dual axes). Comparisons of
  quantities with different units use separate panels.
* Text is never drawn in series colours.

Functions take plain arrays and return the figure, so they do not depend on the experiment
layer. :func:`save` writes PNG (and optionally SVG) at 200 dpi.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.core.tensors import FloatArray

SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
"""Categorical slots 1–3 of the validated reference palette (light surface)."""

TEXT_PRIMARY, TEXT_SECONDARY, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


@dataclass(frozen=True)
class Series:
    """One plotted line: ``x``, ``y``, a legend ``label``, a palette ``slot`` and a line style."""

    x: FloatArray
    y: FloatArray
    label: str
    slot: int = 0
    dashed: bool = False
    marker: bool = False


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
            "lines.solid_capstyle": "round",
            "font.family": "DejaVu Sans",
        }
    )
    return plt


def figure(
    n_panels: int, ncols: int | None = None, width: float = 11.0, height: float = 3.4
) -> tuple[Any, Any]:
    """A row (or grid) of panels; returns ``(fig, flat list of axes)``."""
    plt = _pyplot()
    ncols = ncols or n_panels
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height * nrows), squeeze=False)
    flat = list(axes.ravel())
    for ax in flat[n_panels:]:
        ax.set_visible(False)
    return fig, flat[:n_panels]


def draw(
    ax: Any,
    series: Sequence[Series],
    *,
    logy: bool = False,
    legend: bool = True,
    legend_loc: str = "best",
) -> None:
    """Draw lines in palette order; adds a legend when there are ≥ 2 series."""
    for s in series:
        ax.plot(
            s.x,
            s.y,
            color=SERIES[s.slot % len(SERIES)],
            linestyle=(0, (5, 2)) if s.dashed else "-",
            marker="o" if s.marker else None,
            markersize=4,
            markeredgecolor=SURFACE,
            markeredgewidth=1.0,
            label=s.label,
        )
    if logy:
        ax.set_yscale("log")
    if legend and len(series) >= 2:
        ax.legend(loc=legend_loc)


def plain_log_axis(ax: Any, axis: str = "x") -> None:
    """Log scale with plain ``%g`` labels at 1–2–5 decades and no minor labels (no collisions)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    target = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    target.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    target.set_minor_formatter(NullFormatter())


def label(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def caption(fig: Any, text: str) -> None:
    """Small footnote under the panels (used for the 'synthetic parameters' disclaimer)."""
    fig.text(0.01, 0.005, text, fontsize=7, color=TEXT_SECONDARY, ha="left", va="bottom")


def save(fig: Any, path: str | Path, svg: bool = False) -> list[Path]:
    plt = _pyplot()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = [path.with_suffix(".png")]
    fig.savefig(out[0], dpi=200)
    if svg:
        out.append(path.with_suffix(".svg"))
        fig.savefig(out[1])
    plt.close(fig)
    return out


def bar_groups(
    ax: Any,
    categories: Sequence[str],
    groups: Mapping[str, Sequence[float]],
    slots: Mapping[str, int],
) -> None:
    """Grouped columns (≤ 24 px-equivalent width), one colour per group, legend always shown."""
    n = len(groups)
    width = min(0.8 / max(n, 1), 0.28)
    x = np.arange(len(categories))
    for i, (name, values) in enumerate(groups.items()):
        ax.bar(
            x + (i - (n - 1) / 2) * width,
            values,
            width=width * 0.92,
            color=SERIES[slots[name] % len(SERIES)],
            label=name,
        )
    ax.set_xticks(x, categories)
    ax.legend(loc="best")
