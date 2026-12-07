"""House style for every paper figure, taken from the figures4papers demo scripts (github.com/ChenLiu-1996/figures4papers).

Conventions copied from figure_MACL/plot_exp_sub.py and figure_ImmunoStruct/plot_bars.py:
- rcParams: Helvetica/Arial (Liberation Sans is the metric clone installed here), top/right spines off, frameless legends;
  large canvas with 24-32 pt text, spines 3 pt, ticks length 8 width 2.
- Bars: width 0.7, edgecolor 'none'; pastel fills for comparison items, one saturated blue for the item the figure is about;
  error bars black with capsize 5.
- Values printed in one row at a fixed height above the tallest bar (annotate_row); regular-weight panel titles.
- Reference lines: black dashed (0, (8, 4)); firebrick and burnt orange for secondary references.
- One legend row below the panels, spanning the width (legend_panel); PNG + PDF at 300 dpi.
"""
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = {
    # saturated: the item a figure is about (MACL '#0F4D92', '#6F94BE'; ImmunoStruct '#3775BA')
    "blue_main": "#0F4D92", "blue_mid": "#6F94BE", "blue_secondary": "#3775BA",
    # pastel comparison fills (MACL METHOD_STYLES, ImmunoStruct colors)
    "gray": "#DADADA", "green": "#C4E8BD", "pink": "#F3CEC7", "lilac": "#DFC2E0", "cyan": "#B5DFE2", "light_blue": "#B7CAE2",
    "yellow": "#F4EEAC", "tan": "#DAA87C", "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "neutral": "#CFCECE",
    # saturated accents from the repo's skill palette (scientific-figure-making/references/api.md), for marks drawn on photographs
    "teal": "#42949E", "violet": "#9A4D8E", "red_strong": "#B64342", "red_2": "#E9A6A1",
    # references (MACL REFERENCE_STYLES)
    "firebrick": "#B22222", "orange": "#C65D00", "black": "#000000",
    "gray_dark": "#4D4D4D",
}
DASH = (0, (8, 4))
EDGE = dict(edgecolor="none", linewidth=0)
ERR = dict(fmt="none", ecolor="k", capsize=5, elinewidth=2, capthick=2)
BAR_W = 0.7


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 24
    axes_linewidth: float = 3.0
    title_size: int = 30
    use_tex: bool = False
    font_family: tuple = ("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans", "sans-serif")


def _register_sans_fonts():
    """Helvetica/Arial or their metric clone Liberation Sans, if installed in a standard font folder; matplotlib's cache
    misses per-user folders, so the files are added explicitly. Falls back to DejaVu Sans when none is present."""
    from matplotlib import font_manager as fm
    dirs = [Path.home() / ".local/share/fonts", Path.home() / ".fonts", Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
            Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
    for f in fm.findSystemFonts(fontpaths=[str(d) for d in dirs if d.exists()]):
        if any(k in Path(f).name.lower() for k in ("helvetica", "arial", "liberationsans-")):
            try:
                fm.fontManager.addfont(f)
            except Exception:
                pass


def apply_publication_style(style=None):
    s = style or FigureStyle()
    _register_sans_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": list(s.font_family), "font.size": s.font_size,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": s.axes_linewidth,
        "xtick.major.width": 2, "ytick.major.width": 2, "xtick.major.size": 8, "ytick.major.size": 8,
        "legend.frameon": False, "text.usetex": s.use_tex,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.titleweight": "normal", "axes.titlesize": s.title_size, "axes.titlepad": 18,
        "axes.labelpad": 12,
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


def annotate_row(ax, bars, values, fmt="{:.1f}", label_y=None, fontsize=None, gap_frac=0.08):
    """MACL convention: every value printed in one row at a fixed height above the tallest bar. Returns the row height."""
    tops = [b.get_y() + b.get_height() for b in bars]
    lo = ax.get_ylim()[0]
    if label_y is None:
        label_y = max(tops) + gap_frac * (max(tops) - lo)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, label_y, fmt.format(v), ha="center", va="bottom",
                fontsize=fontsize or plt.rcParams["font.size"] * 0.9, zorder=4)
    return label_y


def legend_panel(ax, handles, labels, ncol=1, loc="center", fontsize=None, title=None):
    """Dedicated legend axis below the panels: the legend never covers data (MACL fig.legend at lower center)."""
    ax.set_axis_off()
    ax.legend(handles, labels, loc=loc, ncol=ncol, fontsize=fontsize, title=title, handlelength=1.5, columnspacing=1.2,
              borderaxespad=0)


def patch(color, hatch=None):
    return plt.Rectangle((0, 0), 1, 1, facecolor=color, hatch=hatch, **EDGE)
