"""All paper figures, built from scratch from stored results with the scientific-figure-making (figures4papers) style.

Style lives in scripts/figstyle.py. One panel per benchmark, legend in its own panel below the data panels.
  fig_oracle_ceilings   HOTA gain of each oracle over Base: at Base's thresholds and re-tuned per oracle (tuning splits)
  fig_retrieval         same-object retrieval of each embedding, against all candidates and against the 5 nearest neighbors
  fig_identity_changes  kinds of identity change, first-study control vs Base, with and without the position oracle
  fig_solver            Base with the cardinality-maximizing vs the cost-limited assignment (tuning splits)
  fig_blocked           what holds the earlier id when an identity change cannot be undone (Base, tuning splits)
  fig_reported          pre-registered paired differences with 95% sequence-bootstrap intervals (reported splits)
A figure whose inputs are not on disk yet is skipped with a message.
Usage: python scripts/paper_figures.py [names...]   -> results/figures/paper/
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import PALETTE, EDGE, FigureStyle, apply_publication_style, annotate_bars, finalize_figure, legend_panel, patch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"; P2 = R / "phase2"; OUT = R / "figures" / "paper"
DS = ["visdrone", "mot17", "mot20", "uavdt"]
TITLE = {"visdrone": "VisDrone", "mot17": "MOT17", "mot20": "MOT20", "uavdt": "UAVDT"}
J = lambda p: json.loads(Path(p).read_text())
sg = lambda v: "0.0" if abs(v) < 0.05 else f"{v:+.1f}"


def panels(width, height, legend_h=0.22, ncols=4, nrows=1, sharey=False, wspace=0.28, hspace=0.45):
    """nrows x ncols data panels plus one legend row spanning the width."""
    fig = plt.figure(figsize=(width, height))
    gs = gridspec.GridSpec(nrows + 1, ncols, height_ratios=[1] * nrows + [legend_h], figure=fig, wspace=wspace, hspace=hspace)
    axes = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            axes[r, c] = fig.add_subplot(gs[r, c], sharey=(axes[r, 0] if sharey and c else None))
    return fig, axes, fig.add_subplot(gs[nrows, :])


def hota(exp, d, row):
    return J(P2 / exp / d / row / "metrics.json")["overall"]["HOTA"]


# --------------------------------------------------------------------------------------------------------------------
def fig_oracle_ceilings():
    rows = [("Camera motion (images)", "Cimg_inf", "Cimg", PALETTE["teal"]),
            ("Camera motion (GT boxes)", "Cgt_inf", "Cgt", PALETTE["teal"]),
            ("Position, lost tracks", "B_inf", "B", PALETTE["blue_secondary"]),
            ("Position, lost tracks, on camera", None, "B_on_C", PALETTE["blue_secondary"]),
            ("Position, all tracks", "Ball_inf", "Ball", PALETTE["blue_main"]),
            ("Identities (Base admission)", "A_ids", "A_ids", PALETTE["violet"]),
            ("Identities + admission", "A", "A", PALETTE["red_strong"])]
    tuned_p = P2 / "base_oracles_tuned" / "summary.json"
    tuned = J(tuned_p) if tuned_p.exists() else None
    if tuned is None or any(k not in tuned.get(d, {}) for d in DS for *_, k, _ in rows):
        print("fig_oracle_ceilings: re-tuned oracles incomplete, drawing fixed-threshold bars only"); tuned = None
        rows = [r for r in rows if r[1]]
    fig, axes, lax = panels(32, 10.5, legend_h=0.12)
    y = np.arange(len(rows))[::-1]; h = 0.38 if tuned else 0.7
    for ax, d in zip(axes[0], DS):
        b_fix = hota("base_oracles", d, "base")
        fixed = [hota("base_oracles", d, f) - b_fix if f else np.nan for _, f, _, _ in rows]
        cols = [c for *_, c in rows]
        vals = list(fixed)
        if tuned:
            b_t = tuned[d]["base"]["HOTA"]; tv = [tuned[d][t]["HOTA"] - b_t for _, _, t, _ in rows]
            ax.barh(y + h / 2, np.nan_to_num(fixed), h, color=cols, alpha=0.35, hatch="//", **EDGE)
            ax.barh(y - h / 2, tv, h, color=cols, **EDGE)
            for yi, v in zip(y - h / 2, tv):
                ax.text(v + (0.2 if v >= 0 else -0.2), yi, sg(v), va="center", ha="left" if v >= 0 else "right", fontsize=19)
            for yi, v in zip(y + h / 2, fixed):
                if np.isnan(v):
                    ax.text(0.2, yi, "n/a", va="center", fontsize=16, color=PALETTE["gray_dark"])
                else:
                    ax.text(v + (0.2 if v >= 0 else -0.2), yi, sg(v), va="center", ha="left" if v >= 0 else "right", fontsize=16, color=PALETTE["gray_dark"])
            vals += tv
            ax.set_title(f"{TITLE[d]}  (Base {b_t:.1f})")
        else:
            ax.barh(y, fixed, h, color=cols, **EDGE)
            for yi, v in zip(y, fixed):
                ax.text(v + (0.2 if v >= 0 else -0.2), yi, sg(v), va="center", ha="left" if v >= 0 else "right", fontsize=19)
            ax.set_title(f"{TITLE[d]}  (Base {b_fix:.1f})")
        v = np.array(vals, float); v = v[~np.isnan(v)]
        ax.set_xlim(min(v.min() - 1.6, -1.2), v.max() + 2.2)
        ax.axvline(0, color="black", lw=2)
        ax.set_xlabel("HOTA gain over Base")
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows] if d == DS[0] else [])
    if tuned:
        legend_panel(lax, [patch("white", "//"), patch(PALETTE["gray_dark"])],
                     ["At Base's tuned thresholds", "Re-tuned for each oracle (36-point grid, Base re-tuned on the same grid)"], ncol=2)
    else:
        lax.set_axis_off()
    finalize_figure(fig, OUT / "fig_oracle_ceilings", tight=False)


# --------------------------------------------------------------------------------------------------------------------
def fig_retrieval():
    emb = [("raw detector feature", "Raw detector feature", PALETTE["blue_main"]),
           ("trained projection f (S)", "Learned projection, no graph", PALETTE["teal"]),
           ("GCN embedding (S)", "After GCN, identity-supervised", PALETTE["red_2"]),
           ("GCN embedding (P)", "After GCN, original losses", PALETTE["red_strong"])]
    srcs = [("All same-class candidates", R / "diagnostics" / "embedding_quality.json"),
            ("5 nearest same-class neighbors", R / "diagnostics" / "embedding_quality_hard.json")]
    srcs = [(t, p) for t, p in srcs if p.exists()]
    if len(srcs) < 2:
        print("fig_retrieval: hard-negative results missing, drawing the all-candidate row only")
    fig, axes, lax = panels(30, 7.5 * len(srcs) + 1.5, legend_h=0.16 / len(srcs), nrows=len(srcs), sharey=True)
    for r, (rt, p) in enumerate(srcs):
        q = J(p)
        for ax, d in zip(axes[r], DS):
            v = [q[d][f"{e} | gap 1"]["top1"] for e, *_ in emb]; ch = q[d][f"{emb[0][0]} | gap 1"]["chance"]
            x = np.arange(len(emb))
            bars = ax.bar(x, v, 0.72, color=[c for *_, c in emb], **EDGE)
            annotate_bars(ax, bars, "{:.0f}", fontsize=20)
            ax.axhline(ch, color="black", ls="--", lw=2.5)
            ax.set_xticks([]); ax.set_ylim(0, 112)
            ax.set_title(TITLE[d] if r == 0 else "")
            if d == DS[0]:
                ax.set_ylabel(f"{rt}\ntop-1 retrieval (%)")
    legend_panel(lax, [patch(c) for *_, c in emb] + [plt.Line2D([], [], color="black", ls="--", lw=2.5)],
                 [l for _, l, _ in emb] + ["Chance"], ncol=5)
    finalize_figure(fig, OUT / "fig_retrieval", tight=False)


# --------------------------------------------------------------------------------------------------------------------
def fig_identity_changes():
    cats = [("ret", "Return to an earlier track", PALETTE["red_strong"]), ("gap", "First change, across a gap", PALETTE["blue_secondary"]),
            ("contiguous", "First change, consecutive frames", PALETTE["neutral"])]
    cols = [("oracles", "base", "switch_types.json", "Control"), ("oracles", "B_inf", "switch_types.json", "Control\n+ B"),
            ("base_oracles", "base", "switch.json", "Base"), ("base_oracles", "B_inf", "switch.json", "Base\n+ B")]
    fig, axes, lax = panels(30, 9, legend_h=0.14)
    for ax, d in zip(axes[0], DS):
        x = np.arange(len(cols)); bottom = np.zeros(len(cols))
        for key, lab, c in cats:
            v = np.array([J(P2 / e / d / r / f)[key] for e, r, f, _ in cols], float)
            ax.bar(x, v, 0.7, bottom=bottom, color=c, label=lab, **EDGE); bottom += v
        for xi, t in zip(x, bottom):
            ax.text(xi, t * 1.015, f"{int(t):,}", ha="center", va="bottom", fontsize=19)
        ax.set_ylim(0, bottom.max() * 1.15)
        ax.set_xticks(x); ax.set_xticklabels([c[3] for c in cols], fontsize=20)
        ax.set_title(TITLE[d]); ax.set_ylabel("Identity changes" if d == DS[0] else "")
    legend_panel(lax, [patch(c) for *_, c in cats], [l for _, l, _ in cats], ncol=3)
    finalize_figure(fig, OUT / "fig_identity_changes", tight=False)


# --------------------------------------------------------------------------------------------------------------------
def fig_solver():
    s = J(P2 / "base" / "summary.json")
    lab = [("no_cost_limit", "Gated Hungarian (max. cardinality)", PALETTE["red_2"]), ("base", "Cost-limited assignment", PALETTE["blue_main"])]
    fig, axes, lax = panels(26, 7.5, legend_h=0.16, wspace=0.35)
    for ax, d in zip(axes[0], DS):
        v = [s[d][k]["HOTA"] for k, *_ in lab]
        bars = ax.bar([0, 1], v, 0.65, color=[c for *_, c in lab], **EDGE)
        annotate_bars(ax, bars, "{:.2f}", fontsize=20)
        ax.set_ylim(min(v) - 3, max(v) + 1.5); ax.set_xticks([])
        ax.set_title(TITLE[d]); ax.set_ylabel("Tuned HOTA" if d == DS[0] else "")
    legend_panel(lax, [patch(c) for *_, c in lab], [l for _, l, _ in lab], ncol=2)
    finalize_figure(fig, OUT / "fig_solver", tight=False)


# --------------------------------------------------------------------------------------------------------------------
def fig_blocked():
    p = P2 / "attribution" / "exchanges.json"
    if not p.exists():
        print("fig_blocked: results/phase2/attribution/exchanges.json missing"); return
    q = J(p)
    kinds = [("free", "Earlier id free (repairable)", PALETTE["green_2"]), ("exchange", "Exchange: the other object held the new id", PALETTE["red_strong"]),
             ("other_object", "Taken over by another object", PALETTE["red_2"]), ("unmatched", "Kept by a box on no object", PALETTE["neutral"])]
    fig, axes, lax = panels(30, 8, legend_h=0.18)
    for ax, d in zip(axes[0], DS):
        v = [q[d]["all"][k] for k, *_ in kinds]
        bars = ax.bar(np.arange(len(kinds)), v, 0.72, color=[c for *_, c in kinds], **EDGE)
        annotate_bars(ax, bars, "{:.0f}", fontsize=20)
        ax.set_ylim(0, max(v) * 1.18); ax.set_xticks([])
        ax.set_title(f"{TITLE[d]}  ({sum(v)} changes)"); ax.set_ylabel("Identity changes" if d == DS[0] else "")
    legend_panel(lax, [patch(c) for *_, c in kinds], [l for _, l, _ in kinds], ncol=2)
    finalize_figure(fig, OUT / "fig_blocked", tight=False)


# --------------------------------------------------------------------------------------------------------------------
def fig_reported():
    p = P2 / "reported" / "bootstrap.json"
    if not p.exists():
        print("fig_reported: results/phase2/reported/bootstrap.json missing"); return
    q = J(p)
    pairs = [("Base - bytetrack", "Base vs ByteTrack", PALETTE["blue_main"]), ("Base - ocsort", "Base vs OC-SORT", PALETTE["blue_main"]),
             ("Base - botsort_nocmc", "Base vs BoT-SORT (no CMC)", PALETTE["blue_main"]),
             ("Base_cam - Base", "Base + CMC vs Base", PALETTE["teal"]), ("Base_cam - bytetrack_cmc", "Base + CMC vs ByteTrack + CMC", PALETTE["teal"]),
             ("Base_cam - botsort", "Base + CMC vs BoT-SORT", PALETTE["teal"]),
             ("Base - raw", "Base vs first-study control", PALETTE["violet"]), ("raw - gcn_S_s0", "Control vs GCN tracker", PALETTE["red_strong"])]
    pairs = [x for x in pairs if all(x[0] in q[d] for d in DS)]
    fig, axes, lax = panels(32, 10, legend_h=0.1)
    y = np.arange(len(pairs))[::-1]
    for ax, d in zip(axes[0], DS):
        pt = np.array([q[d][k]["point"] for k, *_ in pairs]); lo = np.array([q[d][k]["lo"] for k, *_ in pairs]); hi = np.array([q[d][k]["hi"] for k, *_ in pairs])
        ax.axvline(0, color="black", lw=2)
        ax.plot([-0.5, -0.5], [y[1] - 0.45, y[0] + 0.45], color=PALETTE["gray_dark"], lw=2.2, ls=":")  # H1 margin: ByteTrack and OC-SORT rows only
        for yi, a, l, h_, (_, _, c) in zip(y, pt, lo, hi, pairs):
            ax.plot([l, h_], [yi, yi], color=c, lw=4, solid_capstyle="butt")
            ax.plot([a], [yi], "o", ms=13, mfc=c, mec="black", mew=2)
            ax.text(h_ + 0.25, yi, sg(a), va="center", fontsize=18, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        span = max(abs(lo.min()), abs(hi.max())) + 1.8
        ax.set_xlim(min(lo.min() - 0.8, -1.5), hi.max() + 1.8 if hi.max() > 0 else 1.5)
        ax.set_title(f"{TITLE[d]}  ({q[d][pairs[0][0]]['n_sequences']} seq.)"); ax.set_xlabel("HOTA difference")
        ax.set_yticks(y); ax.set_yticklabels([l for _, l, _ in pairs] if d == DS[0] else [])
    legend_panel(lax, [plt.Line2D([], [], color="black", lw=4, marker="o", ms=11, mfc="white", mec="black"),
                       plt.Line2D([], [], color=PALETTE["gray_dark"], ls=":", lw=1.8)],
                 ["Point difference and 95% paired bootstrap interval over sequences", "Pre-registered parity margin (H1, -0.5)"], ncol=2)
    finalize_figure(fig, OUT / "fig_reported", tight=False)


# --------------------------------------------------------------------------------------------------------------------
def fig_reported_ceilings():
    p = P2 / "reported_oracles" / "summary.json"
    if not p.exists():
        print("fig_reported_ceilings: results/phase2/reported_oracles/summary.json missing"); return
    q = J(p)
    rows = [("Camera motion (images)", "Cimg", PALETTE["teal"]), ("Position, lost tracks", "B", PALETTE["blue_secondary"]),
            ("Position, lost tracks, on camera", "B_on_C", PALETTE["blue_secondary"]), ("Position, all tracks", "Ball", PALETTE["blue_main"]),
            ("Identities (Base admission)", "A_ids", PALETTE["violet"]), ("Identities + admission", "A", PALETTE["red_strong"])]
    fig, axes, lax = panels(32, 9.5, legend_h=0.12)
    y = np.arange(len(rows))[::-1]; h = 0.38
    for ax, d in zip(axes[0], DS):
        tg = [q[d][k]["tuning_gain"] for _, k, _ in rows]; rg = [q[d][k]["gain"] for _, k, _ in rows]
        lo = [q[d][k]["lo"] for _, k, _ in rows]; hi = [q[d][k]["hi"] for _, k, _ in rows]; cols = [c for *_, c in rows]
        ax.barh(y + h / 2, tg, h, color=cols, alpha=0.35, hatch="//", **EDGE)
        ax.barh(y - h / 2, rg, h, color=cols, **EDGE)
        ax.errorbar(rg, y - h / 2, xerr=[np.array(rg) - np.array(lo), np.array(hi) - np.array(rg)], fmt="none", ecolor="black", elinewidth=2.2, capsize=6, capthick=2.2)
        for yi, v, u in zip(y - h / 2, rg, hi):
            ax.text(u + 0.3, yi, sg(v), va="center", fontsize=19)
        ax.axvline(0, color="black", lw=2)
        ax.set_xlim(min(-0.8, min(lo) - 0.5), max(hi) + 3.0)
        ax.set_title(f"{TITLE[d]}  (Base {q[d]['Base']['HOTA']:.1f})"); ax.set_xlabel("HOTA gain over Base")
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows] if d == DS[0] else [])
    legend_panel(lax, [patch("white", "//"), patch(PALETTE["gray_dark"]), plt.Line2D([], [], color="black", lw=2.2)],
                 ["Tuning split (re-tuned)", "Reported split, settings from the tuning split (pre-registered, run once)", "95% sequence-bootstrap interval"], ncol=3)
    finalize_figure(fig, OUT / "fig_reported_ceilings", tight=False)


def fig_general():
    p = P2 / "general_summary.json"
    if not p.exists():
        print("fig_general: results/phase2/general_summary.json missing"); return
    q = J(p)
    rows = [("Camera motion (images)", "Cimg", PALETTE["teal"]), ("Position, lost tracks", "B", PALETTE["blue_secondary"]),
            ("Position, lost tracks, on camera", "B_on_C", PALETTE["blue_secondary"]), ("Position, all tracks", "Ball", PALETTE["blue_main"]),
            ("Identities (Base admission)", "A_ids", PALETTE["violet"]), ("Identities + admission", "A", PALETTE["red_strong"])]
    keys = [("mot17/yolox_x_ablation", "MOT17, YOLOX-X detector"), ("dancetrack/yolox_x_dance", "DanceTrack, YOLOX-X detector")]
    fig, axes, lax = panels(24, 9.5, legend_h=0.12, ncols=2, wspace=0.12)
    y = np.arange(len(rows))[::-1]; h = 0.38
    for ax, (k, title) in zip(axes[0], keys):
        b = q[k]["base"]
        tg = [q[k][r]["tuning_HOTA"] - b["tuning_HOTA"] for _, r, _ in rows]; rg = [q[k][r]["diff_vs_base"] for _, r, _ in rows]
        lo = [q[k][r]["lo"] for _, r, _ in rows]; hi = [q[k][r]["hi"] for _, r, _ in rows]; cols = [c for *_, c in rows]
        ax.barh(y + h / 2, tg, h, color=cols, alpha=0.35, hatch="//", **EDGE)
        ax.barh(y - h / 2, rg, h, color=cols, **EDGE)
        ax.errorbar(rg, y - h / 2, xerr=[np.array(rg) - np.array(lo), np.array(hi) - np.array(rg)], fmt="none", ecolor="black", elinewidth=2.2, capsize=6, capthick=2.2)
        span = max(max(hi), max(tg))
        for yi, v, u in zip(y - h / 2, rg, hi):
            ax.text(u + 0.02 * span, yi, sg(v), va="center", fontsize=19)
        ax.axvline(0, color="black", lw=2)
        ax.set_xlim(min(-0.8, min(lo) - 0.5), span * 1.18)
        ax.set_title(f"{title}  (Base {b['HOTA']:.1f})"); ax.set_xlabel("HOTA gain over Base")
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows] if k == keys[0][0] else [])
    legend_panel(lax, [patch("white", "//"), patch(PALETTE["gray_dark"]), plt.Line2D([], [], color="black", lw=2.2)],
                 ["Tuning split (re-tuned)", "Reported split, run once (pre-registered)", "95% sequence-bootstrap interval"], ncol=3)
    finalize_figure(fig, OUT / "fig_general", tight=False)


FIGS = {f.__name__: f for f in (fig_reported_ceilings, fig_general, fig_oracle_ceilings, fig_retrieval, fig_identity_changes, fig_solver, fig_blocked, fig_reported)}

if __name__ == "__main__":
    apply_publication_style(FigureStyle(font_size=24, axes_linewidth=3))
    for n in (sys.argv[1:] or FIGS):
        FIGS[n](); print("done", n)
    print("figures in", OUT)
