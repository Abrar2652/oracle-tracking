"""House style for every paper figure, following the scientific-figure-making skill (figures4papers).

Implements the skill's API (references/api.md): PALETTE, DEFAULT_COLORS, FigureStyle, apply_publication_style,
finalize_figure, make_grouped_bar, annotate_bars, plus legend_panel for the dedicated legend axis.
Rules kept here so every figure shares them: sans-serif (Arial/Helvetica, DejaVu Sans fallback), top/right spines
off, frameless legends placed in their own panel (never over data), black bar edges, values printed on bars,
tightened y-limits, tight_layout(pad=2), PNG + PDF at 300 dpi.
"""
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
    "gray_dark": "#4D4D4D",
}
DEFAULT_COLORS = [PALETTE[k] for k in ("blue_main", "green_3", "red_strong", "teal", "violet", "neutral")]
EDGE = dict(edgecolor="black", linewidth=2.0)


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 24
    axes_linewidth: float = 3.0
    use_tex: bool = False
    font_family: tuple = ("Arial", "Helvetica", "DejaVu Sans", "sans-serif")


def apply_publication_style(style=None):
    s = style or FigureStyle()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": list(s.font_family), "font.size": s.font_size,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": s.axes_linewidth,
        "xtick.major.width": s.axes_linewidth * 0.8, "ytick.major.width": s.axes_linewidth * 0.8,
        "xtick.major.size": 7, "ytick.major.size": 7,
        "legend.frameon": False, "text.usetex": s.use_tex,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.titleweight": "bold", "axes.titlepad": 14,
    })


def finalize_figure(fig, out_path, formats=("png", "pdf"), dpi=300, pad=2.0, close=True, tight=True):
    out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout(pad=pad)
    saved = []
    for ext in formats:
        p = out.with_suffix(f".{ext}"); fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.05, facecolor="white"); saved.append(p)
    if close:
        plt.close(fig)
    return saved


def annotate_bars(ax, bars, fmt="{:.1f}", fontsize=None, padding=3, values=None):
    vals = values if values is not None else [b.get_height() for b in bars]
    for b, v in zip(bars, vals):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_y() + b.get_height()), xytext=(0, padding),
                    textcoords="offset points", ha="center", va="bottom", fontsize=fontsize or plt.rcParams["font.size"] * 0.8)


def make_grouped_bar(ax, categories, series, labels, ylabel="Value", colors=None, hatches=None, annotate=False, fmt="{:.1f}", width=0.8):
    series = [np.asarray(s, float) for s in series]
    for s in series:
        assert s.ndim == 1 and len(s) == len(categories), "each series must align with categories"
    colors = colors or DEFAULT_COLORS; k = len(series); w = width / k; x = np.arange(len(categories))
    last = None
    for i, (s, lab) in enumerate(zip(series, labels)):
        last = ax.bar(x - width / 2 + w * (i + 0.5), s, w, label=lab, color=colors[i % len(colors)],
                      hatch=(hatches[i] if hatches else None), **EDGE)
        if annotate:
            annotate_bars(ax, last, fmt)
    ax.set_xticks(x); ax.set_xticklabels(categories); ax.set_ylabel(ylabel)
    return last


def legend_panel(ax, handles, labels, ncol=1, loc="center", fontsize=None, title=None):
    """Dedicated legend axis (skill pattern): the legend never covers data."""
    ax.set_axis_off()
    ax.legend(handles, labels, loc=loc, ncol=ncol, fontsize=fontsize, title=title, handlelength=1.6, borderaxespad=0)


def patch(color, hatch=None):
    return plt.Rectangle((0, 0), 1, 1, facecolor=color, hatch=hatch, **EDGE)
