"""Phase 2, Step 2: bring the tracker to parity, one component at a time, on tuning splits.

Every configuration gets the same tuning budget as every baseline of the first study: a 27-point grid over
detection threshold x match threshold x track buffer, selected by HOTA on the tuning split.

  full        every component on
  no_<x>      full with one component removed (each component is judged against its removal)
  cam_image   full plus image-registration camera-motion compensation

Usage: python scripts/phase2_base.py components|tune|oracles [--datasets ...] [--workers 34]
Output: results/phase2/base_components/<dataset>/<config>__gNN/, results/phase2/base_components/summary.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from pipeline import SPLITS  # noqa: E402
from oracletrack.tracker.run2 import P2, run_many  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

GRID = dict(det_high=[0.4, 0.5, 0.6], match=[0.7, 0.8, 0.9], buffer=[10, 30, 60])
FULL = dict(motion="kalman", second_pass=True, app="ema", fuse="sum", confirm=True, dedup=True, score_fuse=True)
CONFIGS = {
    "full": {},
    "no_kalman": dict(motion="cv"),
    "no_second_pass": dict(second_pass=False),
    "no_buffer(3)": dict(buffer=3),
    "no_ema(last)": dict(app="last"),
    "no_appearance": dict(app="none"),
    "appearance_min_fusion": dict(fuse="min"),
    "no_confirm": dict(confirm=False),
    "no_dedup": dict(dedup=False),
    "no_score_fuse": dict(score_fuse=False),
    "no_cost_limit": dict(solver="cardinality"),
    "kalman_xyah": dict(motion="kalman_xyah"),
    "appearance_min_last": dict(fuse="min", app="last"),
    "cam_image": dict(cam="image"),
}


# Base = the components that passed the keep rule in the component study (results/phase2/base/selected.json). The second study
# measures every kept component against its removal, and every rejected one against its addition, around Base.
BASE = dict(motion="kalman", second_pass=True, app="none", confirm=True, dedup=True, score_fuse=False, solver="limit")
BASE_CONFIGS = {
    "base": {},
    "no_kalman": dict(motion="cv"),
    "no_second_pass": dict(second_pass=False),
    "no_buffer(3)": dict(buffer=3),
    "no_confirm": dict(confirm=False),
    "no_dedup": dict(dedup=False),
    "no_cost_limit": dict(solver="cardinality"),
    "plus_appearance_ema_sum": dict(app="ema", fuse="sum"),
    "plus_appearance_ema_min": dict(app="ema", fuse="min"),
    "plus_score_fuse": dict(score_fuse=True),
    "plus_cam_image": dict(cam="image"),
}


def grid_points(over):
    g = {k: ([over[k]] if k in over else v) for k, v in GRID.items()}
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


def jobs_for(exp, dataset, name, base, over, tag, split=None, extras=(), keep_raw=False):
    out = []
    for i, p in enumerate(grid_points(over)):
        out.append(dict(exp=exp, name=f"{name}__g{i:02d}", dataset=dataset, split=split or SPLITS[dataset][1], tag=tag,
                        cfg=dict(base, **{**over, **p}), keep_raw=keep_raw, extras=list(extras), config=name, grid=p))
    return out


def summarize(exp, res, jobs):
    best = {}
    for j in jobs:
        o = res[(j["exp"], j["dataset"], j["name"])]["overall"]
        k = (j["dataset"], j["config"])
        if k not in best or o["HOTA"] > best[k]["HOTA"]:
            best[k] = dict(HOTA=o["HOTA"], AssA=o["AssA"], DetA=o["DetA"], IDF1=o["IDF1"], MOTA=o["MOTA"], IDSW=o["IDSW"], grid=j["grid"], cfg=j["cfg"], n_settings=0)
    for j in jobs:
        best[(j["dataset"], j["config"])]["n_settings"] += 1
    out = {}
    for (d, c), v in best.items():
        out.setdefault(d, {})[c] = v
    write_json(P2 / exp / "summary.json", out)
    return out


INF = 10 ** 9
BUF = {"3": 3, "10": 10, "30": 30, "inf": INF}


def oracle_rows():
    """Same rows as Step 1 (scripts/phase2_oracles.py), now on Base with its tuned thresholds."""
    r = {"base": dict()}
    for b in BUF:
        r[f"E_{b}"] = dict(buffer=BUF[b])
        r[f"Cgt_{b}"] = dict(buffer=BUF[b], cam="oracle_gt_median")
        r[f"Cimg_{b}"] = dict(buffer=BUF[b], cam="oracle_image")
        r[f"B_{b}"] = dict(buffer=BUF[b], pos="gt_lost")
    r["Ball_inf"] = dict(buffer=INF, pos="gt_all")
    r["A"] = dict(assoc="gt")
    r["A_ids"] = dict(assoc="gt_ids")
    return r


def base_cfg(dataset):
    return json.loads((P2 / "base" / "selected.json").read_text())[dataset]["cfg"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("--datasets", nargs="+", default=["visdrone", "mot17", "mot20", "uavdt"]); ap.add_argument("--tag", default="yolo11s")
    ap.add_argument("--workers", type=int, default=34); ap.add_argument("--configs", nargs="+")
    a = ap.parse_args()
    if a.stage == "components":
        jobs = [j for d in a.datasets for n, o in CONFIGS.items() if not a.configs or n in a.configs
                for j in jobs_for("base_components", d, n, FULL, o, a.tag)]
        res = run_many(jobs, a.workers, quiet=True)
        s = summarize("base_components", res, jobs)
        names = [n for n in CONFIGS if not a.configs or n in a.configs]
        print(f"{'config':24s}" + "".join(f"{d:>10s}" for d in a.datasets) + "      mean")
        for n in names:
            v = [s[d][n]["HOTA"] for d in a.datasets]
            print(f"{n:24s}" + "".join(f"{x:10.2f}" for x in v) + f"{sum(v) / len(v):10.2f}")
    if a.stage == "base":
        jobs = [j for d in a.datasets for n, o in BASE_CONFIGS.items() for j in jobs_for("base", d, n, BASE, o, a.tag)]
        res = run_many(jobs, a.workers, quiet=True)
        s = summarize("base", res, jobs)
        write_json(P2 / "base" / "selected.json", {d: dict(cfg=s[d]["base"]["cfg"], grid=s[d]["base"]["grid"], tuning=s[d]["base"]) for d in a.datasets})
        print(f"{'config':26s}" + "".join(f"{d:>10s}" for d in a.datasets) + "      mean")
        for n in BASE_CONFIGS:
            v = [s[d][n]["HOTA"] for d in a.datasets]
            print(f"{n:26s}" + "".join(f"{x:10.2f}" for x in v) + f"{sum(v) / len(v):10.2f}")
    if a.stage == "oracles":
        jobs = [dict(exp="base_oracles", name=n, dataset=d, split=SPLITS[d][1], tag=a.tag, cfg=dict(base_cfg(d), **o),
                     extras=["breakdown", "switch"], keep_raw=False) for d in a.datasets for n, o in oracle_rows().items()]
        run_many(jobs, a.workers)
    if a.stage == "oracles_tuned":
        # Review response: an oracle run at Base's thresholds is not a ceiling, because a perfect component inside a
        # tracker tuned for the imperfect one can lose. Here every oracle gets its own tuning on the tuning split, over
        # the same grid as Base with an unlimited buffer added (36 points), and Base gets the same 36-point grid.
        # "B_on_C" stacks the lost-track position oracle on the image camera oracle (local motion beyond camera).
        GRID = dict(GRID, buffer=[10, 30, 60, INF])
        rows = {"base": {}, "Cgt": dict(cam="oracle_gt_median"), "Cimg": dict(cam="oracle_image"), "B": dict(pos="gt_lost"),
                "Ball": dict(pos="gt_all"), "B_on_C": dict(cam="oracle_image", pos="gt_lost"),
                "Ball_on_C": dict(cam="oracle_image", pos="gt_all"), "cam_test": dict(cam="image"),
                "A_ids": dict(assoc="gt_ids"), "A": dict(assoc="gt")}
        rows = {k: v for k, v in rows.items() if not a.configs or k in a.configs}
        jobs = [j for d in a.datasets for n, o in rows.items() for j in jobs_for("base_oracles_tuned", d, n, BASE, o, a.tag)]
        res = run_many(jobs, a.workers, quiet=True)
        s = summarize("base_oracles_tuned", res, jobs)
        print(f"{'row':12s}" + "".join(f"{d:>10s}" for d in a.datasets))
        for n in rows:
            print(f"{n:12s}" + "".join(f"{s[d][n]['HOTA']:10.2f}" for d in a.datasets))
    if a.stage == "oracles_reported":
        # Pre-registration addendum 1: each oracle row once on the reported split, with the setting selected for that
        # row on the tuning split (results/phase2/base_oracles_tuned/bootstrap.json). Nothing is selected here.
        sel = json.loads((P2 / "base_oracles_tuned" / "bootstrap.json").read_text())
        rows = {"Cimg": dict(cam="oracle_image"), "Cgt": dict(cam="oracle_gt_median"), "B": dict(pos="gt_lost"),
                "B_on_C": dict(cam="oracle_image", pos="gt_lost"), "Ball": dict(pos="gt_all"),
                "Ball_on_C": dict(cam="oracle_image", pos="gt_all"), "A_ids": dict(assoc="gt_ids"), "A": dict(assoc="gt")}
        jobs = [dict(exp="reported_oracles", name=n, dataset=d, split=SPLITS[d][2], tag=a.tag, extras=["breakdown", "switch"], keep_raw=False,
                     cfg=dict(BASE, **o, **sel[d][n]["grid"])) for d in a.datasets for n, o in rows.items()]
        for _, m in run_many(jobs, a.workers).items():
            pass
        print("done", len(jobs), "runs")
