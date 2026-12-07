"""Overview figure (Figure 1): the oracle protocol in five steps, drawn on real MOT17-09 tuning frames.

Every box in the image panels is real: YOLO11s detections from the cache, Base output (run here at Base's selected MOT17
setting), and annotations. Gains in step 4 are the stored re-tuned oracle gains on the tuning splits, one marker per
benchmark (never pooled). Style: scripts/figstyle.py (figures4papers).
Usage: python scripts/paper_overview.py  -> results/figures/paper/fig_overview.{png,pdf}
"""
import glob, json, sys
from dataclasses import fields
from pathlib import Path

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle  # noqa: E402
from figstyle import PALETTE, apply_publication_style, FigureStyle, finalize_figure  # noqa: E402
from oracletrack.data.convert import load_gt, load_meta, image_path  # noqa: E402
from oracletrack.detector.cache import load_cache  # noqa: E402
from oracletrack.tracker.base2 import BaseCfg  # noqa: E402
from oracletrack.tracker.run2 import track_split  # noqa: E402

DS, SPLIT, SEQ = "mot17", "tune", "MOT17-09"
OUT = ROOT / "results" / "figures" / "paper"
P2 = ROOT / "results" / "phase2"
BLUE, BLUE2 = PALETTE["blue_main"], PALETTE["blue_secondary"]
CRIMSON, AMBER, PLUM, TEAL, GREEN = PALETTE["red_strong"], "#E08A00", PALETTE["violet"], PALETTE["teal"], "#3E9A47"
INK = "#272727"
TRACK_COLORS = ["#0F4D92", "#B64342", "#E08A00", "#9A4D8E", "#42949E", "#3E9A47", "#C2185B", "#5D4037", "#3775BA", "#7CB342"]


def selected_cfg(row="base"):
    runs = [(json.loads(Path(p).read_text())["overall"]["HOTA"], p) for p in glob.glob(str(P2 / "base_oracles_tuned" / DS / f"{row}__g*" / "metrics.json"))]
    cfg = json.loads(Path(max(runs)[1]).with_name("config.json").read_text())["cfg"]
    return BaseCfg(**{k: v for k, v in cfg.items() if k in {f.name for f in fields(BaseCfg)}})


def base_output():
    out = OUT / "_overview_base"
    track_split(DS, SPLIT, "yolo11s", selected_cfg(), out, seqs=[SEQ])
    return np.loadtxt(out / f"{SEQ}.txt", delimiter=",")


def frame(f):
    return cv2.cvtColor(cv2.imread(image_path(load_meta(DS, SPLIT, SEQ), f)), cv2.COLOR_BGR2RGB)


def show(ax, img, box):
    x0, y0, x1, y1 = box
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(1.2); s.set_color(INK)


def rect(ax, x, y, w, h, color, ls="-", lw=2.2, label=None, fs=9.5, pos="in"):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=color, lw=lw, ls=ls))
    if label is not None:
        ty, va = (y + 5, "top") if pos == "in" else ((y + h - 5, "bottom") if pos == "inbottom" else (y - 5, "bottom"))
        ax.text(x + 4, ty, label, color="white", fontsize=fs, fontweight="bold", va=va, ha="left", clip_on=True,
                bbox=dict(boxstyle="round,pad=0.15", fc=color, ec="none"))


def badge(fig, x, y, n, color=BLUE):
    fig.text(x, y, str(n), ha="center", va="center", color="white", fontsize=12.5, fontweight="bold",
             bbox=dict(boxstyle="circle,pad=0.28", fc=color, ec="none"))


def step_title(fig, x, y, n, text, color=BLUE):
    badge(fig, x, y, n, color)
    fig.text(x + 0.016, y, text, ha="left", va="center", fontsize=14, fontweight="bold", color=INK)


def arrow(fig, x0, x1, y):
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18,
                                       lw=2.2, color=PALETTE["gray_dark"]))


def axes_for(fig, x, y, h, crop, fw=13.5, fh=5.3):
    w = h * fh * (crop[2] - crop[0]) / (crop[3] - crop[1]) / fw
    return fig.add_axes([x, y, w, h]), w


def gains():
    rows = [("C", "Cimg"), ("B", "B"), ("B$_{all}$", "Ball"), ("R", "R"), ("A$_{ids}$ in gate", "A_ids_gate"), ("A$_{ids}$", "A_ids"), ("A", "A")]
    g = {}
    for d in ["visdrone", "mot17", "mot20", "uavdt"]:
        best = lambda r: max(json.loads(Path(p).read_text())["overall"]["HOTA"] for p in glob.glob(str(P2 / "base_oracles_tuned" / d / f"{r}__g*" / "metrics.json")))
        b = best("base")
        g[d] = [best(r) - b for _, r in rows]
    return [n for n, _ in rows], g


def main():
    apply_publication_style(FigureStyle(font_size=11, axes_linewidth=1.3))
    o = base_output()
    gt = load_gt(DS, SPLIT, SEQ); gt = gt[gt[:, 6] == 1]
    c = load_cache(DS, SPLIT, SEQ)
    from oracletrack.tracker.oracle import SeqOracle
    orc = SeqOracle(DS, SPLIT, SEQ)
    fig = plt.figure(figsize=(13.5, 5.3))
    top, yb, hb = 0.94, 0.40, 0.44

    # 1 detections, frame 30
    f1 = 30; img = frame(f1); crop = (400, 290, 1210, 1060)
    ax, w = axes_for(fig, 0.008, yb, hb, crop); show(ax, img, crop)
    m = (c["frame"] == f1) & (c["conf"] >= 0.1)
    for (x0, y0, x1, y1), sc in zip(c["box"][m], c["conf"][m]):
        if x0 < crop[2] - 20 and x1 > crop[0] + 20:
            rect(ax, x0, y0, x1 - x0, y1 - y0, BLUE if sc >= 0.6 else AMBER, ls="-" if sc >= 0.6 else (0, (3, 2)), lw=2.2)
    step_title(fig, 0.018, top, 1, "Detect")
    cx = 0.008 + w / 2
    fig.text(cx, 0.365, "YOLO11s boxes, cached once,\nshared by every tracker", ha="center", va="top", fontsize=10.5, color=INK)
    fig.text(cx, 0.235, "solid: score ≥ θ (first pass)", ha="center", color=BLUE, fontsize=10, fontweight="bold")
    fig.text(cx, 0.185, "dashed: low score (second pass)", ha="center", color=AMBER, fontsize=10, fontweight="bold")
    x2 = 0.008 + w + 0.026
    arrow(fig, 0.008 + w + 0.004, x2 - 0.004, yb + hb / 2)

    # 2 Base tracks with 10-frame trails
    ax, w2 = axes_for(fig, x2, yb, hb, crop); show(ax, img, crop)
    for r in o[o[:, 0] == f1]:
        tid = int(r[1]); col = TRACK_COLORS[tid % len(TRACK_COLORS)]
        if not (r[2] < crop[2] - 20 and r[2] + r[4] > crop[0] + 20):
            continue
        tr = o[(o[:, 1] == tid) & (o[:, 0] <= f1) & (o[:, 0] >= f1 - 10)]; tr = tr[np.argsort(tr[:, 0])]
        ax.plot(tr[:, 2] + tr[:, 4] / 2, tr[:, 3] + tr[:, 5], "-", color=col, lw=2.6, solid_capstyle="round")
        rect(ax, r[2], r[3], r[4], r[5], col, lw=2.2, label=f"{tid}", fs=9)
    step_title(fig, x2 + 0.01, top, 2, "Track with Base")
    cx = x2 + w2 / 2
    fig.text(cx, 0.365, "Kalman prediction, three passes,\ncost-limited assignment,\nduplicate removal", ha="center", va="top", fontsize=10.5, color=INK)
    fig.text(cx, 0.185, "solver and duplicates: the two\nconfounds, ruled out first", ha="center", va="center", fontsize=10, color=CRIMSON, style="italic")
    x3 = x2 + w2 + 0.026
    arrow(fig, x2 + w2 + 0.004, x3 - 0.004, yb + hb / 2)

    # 3 oracle cards
    step_title(fig, x3 + 0.01, top, 3, "Replace one decision by ground truth", color=AMBER)
    ch, gap = 0.265, 0.016
    rows_y = [0.555, 0.165]
    im34, im7, im16 = frame(34), frame(7), frame(16)
    cards, cx3 = [], x3
    def card(i, im, cb):
        col, row = i % 3, i // 3
        a, wc = axes_for(fig, x3 + col * (cw + gap), rows_y[row], ch, cb); show(a, im, cb); cards.append(a); return a
    cw = ch * 5.3 / 13.5
    # C camera
    cb = (460, 340, 1160, 1040); a = card(0, im34, cb)
    a.add_patch(Rectangle((cb[0] + 70, cb[1] + 70), 500, 500, fill=False, ec="white", lw=2.2, ls=(0, (4, 3))))
    a.add_patch(Rectangle((cb[0] + 130, cb[1] + 120), 500, 500, fill=False, ec=AMBER, lw=2.6))
    a.add_patch(FancyArrowPatch((cb[0] + 75, cb[1] + 75), (cb[0] + 125, cb[1] + 115), arrowstyle="-|>", mutation_scale=16, color=AMBER, lw=2.4))
    a.text(cb[0] + 82, cb[1] + 555, "frame t−1", color="white", fontsize=8.5, fontweight="bold", va="bottom",
           bbox=dict(boxstyle="round,pad=0.12", fc=INK, ec="none", alpha=0.7))
    a.text(cb[0] + 622, cb[1] + 612, "frame t", color="white", fontsize=8.5, fontweight="bold", ha="right", va="bottom",
           bbox=dict(boxstyle="round,pad=0.12", fc=AMBER, ec="none"))
    # B lost-track position
    a = card(1, im34, (460, 285, 1160, 985))
    g = gt[(gt[:, 0] == 34) & (gt[:, 1] == 13)][0]; x, y, w_, h_ = g[2:6]
    rect(a, x + 95, y + 45, w_, h_, BLUE2, ls=(0, (4, 3)), lw=2.2, label="predicted", fs=8.5, pos="inbottom")
    rect(a, x, y, w_, h_, AMBER, lw=2.8, label="annotation", fs=8.5)
    a.add_patch(FancyArrowPatch((x + 95 + w_ / 2, y + 45 + h_ * 0.45), (x + w_ / 2, y + h_ * 0.45), arrowstyle="-|>", mutation_scale=16, color=AMBER, lw=2.4))
    # R real vs false, frame 7, oracle's own one-to-one matching
    rb = (1290, 400, 1710, 820); a = card(2, im7, rb)
    m7 = (c["frame"] == 7) & (c["conf"] >= 0.6)
    B7 = c["box"][m7].astype(np.float32); dg = orc.match(7, B7, np.ones(len(B7), int) * 0)
    for (x0, y0, x1, y1), d in zip(B7, dg):
        if x0 < rb[2] - 80 and x0 > rb[0] - 30 and y0 < rb[3]:
            rect(a, x0, y0, x1 - x0, y1 - y0, GREEN if d >= 0 else CRIMSON, lw=2.6, label="real" if d >= 0 else "false", fs=8.5)
    # A_ids identities, persons 12 and 13 walking together
    ib = (400, 330, 1100, 1030); a = card(3, frame(30), ib)
    for gid, col, lp in [(13, PLUM, "in"), (12, TEAL, "inbottom")]:
        r = gt[(gt[:, 0] == 30) & (gt[:, 1] == gid)][0]
        tr = gt[(gt[:, 1] == gid) & (gt[:, 0] <= 30) & (gt[:, 0] >= 16)]
        a.plot(tr[:, 2] + tr[:, 4] / 2, tr[:, 3] + tr[:, 5], "-", color=col, lw=2.8)
        rect(a, r[2], r[3], r[4], r[5], col, lw=2.8, label=f"id {gid}", fs=9, pos=lp)
    # A admission, frame 16 low-score detection
    k = np.nonzero((c["frame"] == 16) & (c["conf"] > 0.36) & (c["conf"] < 0.38))[0][0]
    x0, y0, x1, y1 = c["box"][k]; cxk, cyk = (x0 + x1) / 2, (y0 + y1) / 2; half = 1.15 * max(x1 - x0, y1 - y0) / 2
    ab = (int(cxk - half), int(max(0, cyk - half)), int(cxk + half), int(min(1080, cyk + half)))
    a = card(4, im16, ab)
    rect(a, x0, y0, x1 - x0, y1 - y0, AMBER, ls=(0, (4, 3)), lw=2.8, label=f"score {c['conf'][k]:.2f}", fs=8.5)
    # gate-restricted identities, frame 34
    a = card(5, im34, cb)
    g = gt[(gt[:, 0] == 34) & (gt[:, 1] == 12)][0]; x, y, w_, h_ = g[2:6]
    px, py = x - 55, y + 25
    a.add_patch(Rectangle((px - 0.42 * w_, py - 0.18 * h_), 1.84 * w_, 1.36 * h_, fc=AMBER, alpha=0.38, ec=AMBER, lw=2.4, ls=(0, (2, 2))))
    rect(a, px, py, w_, h_, BLUE2, ls=(0, (4, 3)), lw=2.4, label="gate", fs=8.5, pos="in")
    rect(a, x, y, w_, h_, GREEN, lw=2.6, label="inside", fs=8.5, pos="inbottom")
    G = gt[gt[:, 0] == 34]
    gx0, gx1 = px - 0.42 * w_, px + 1.42 * w_
    far = G[(G[:, 2] > gx1) & (G[:, 2] + G[:, 4] < cb[2]) & (G[:, 3] > cb[1] - 50)]
    if len(far):
        r = far[np.argmin(far[:, 2])]
        rect(a, r[2], r[3], r[4], r[5], CRIMSON, lw=2.6, label="outside", fs=8.5, pos="inbottom")
    labels = [("C  camera", "registered motion"), ("B  position", "lost track → annotation"), ("R  real / false", "boxes on objects"),
              ("A$_{ids}$  identities", "box joins its track"), ("A  admission", "low score may join"), ("A$_{ids}$ in gate", "only where Base could")]
    for a, (t1, t2) in zip(cards, labels):
        a.text(0.5, -0.03, t1, transform=a.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
        a.text(0.5, -0.135, t2, transform=a.transAxes, ha="center", va="top", fontsize=9.3, color=PALETTE["gray_dark"])
    x4 = x3 + 3 * cw + 2 * gap + 0.012
    arrow(fig, x4 - 0.008, x4 + 0.012, yb + hb / 2)

    # 4 re-tune and measure (one marker per benchmark, never pooled)
    step_title(fig, x4 + 0.022, top, 4, "Re-tune, measure gain")
    names, gg = gains()
    ax = fig.add_axes([x4 + 0.085, 0.43, 0.985 - x4 - 0.085, 0.42])
    mk = {"visdrone": ("o", BLUE, "VisDrone"), "mot17": ("s", CRIMSON, "MOT17"), "mot20": ("^", AMBER, "MOT20"), "uavdt": ("D", PLUM, "UAVDT")}
    yy = np.arange(len(names))[::-1]
    for t in yy:
        ax.axhline(t, color=PALETTE["neutral"], lw=0.8, zorder=1)
    for d, vals in gg.items():
        ax.scatter(vals, yy, marker=mk[d][0], s=40, color=mk[d][1], edgecolor="black", linewidth=0.7, zorder=3, label=mk[d][2])
    ax.axvline(0, color=INK, lw=1.1)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=10)
    ax.set_xlim(-0.8, 8.6); ax.set_xticks([0, 2, 4, 6, 8]); ax.tick_params(labelsize=9.5, length=3)
    ax.set_xlabel("HOTA gain over Base", fontsize=10)
    ax.text(0.98, 1.02, "same 36 settings per row,\nbest kept (tuning splits)", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=PALETTE["gray_dark"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=4, fontsize=8.6, handletextpad=0.1, columnspacing=0.5, frameon=False)

    # 5 reported splits, once, under pre-registration
    badge(fig, x4 + 0.022, 0.155, 5, CRIMSON)
    fig.text(x4 + 0.038, 0.155, "Reported splits run once", ha="left", va="center", fontsize=12.5, fontweight="bold", color=INK)
    hold = [True] * 16; hold[1] = False; hold[5] = False
    tw = (0.985 - x4 - 0.012) / 16
    for i, h in enumerate(hold):
        fig.patches.append(FancyBboxPatch((x4 + 0.012 + i * tw, 0.065), tw * 0.82, 0.04, boxstyle="round,pad=0.0015", transform=fig.transFigure,
                                          fc=PALETTE["green_3"] if h else PALETTE["red_2"], ec="black", lw=0.6))
    fig.text(x4 + 0.012, 0.035, "16 pre-registered predictions: 14 hold, 2 fail", ha="left", va="center", fontsize=9.3, color=INK)
    OUT.mkdir(parents=True, exist_ok=True)
    finalize_figure(fig, OUT / "fig_overview", tight=False)
    print("written", OUT / "fig_overview.png")


if __name__ == "__main__":
    main()
