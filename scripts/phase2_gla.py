"""Phase 2 method: gated local appearance (GLA) on Base. Tuning splits only until pre-registration addendum 3.

Stages
  design    component sweep at each benchmark's Base setting (36-point re-tuned Base selection), tuning splits:
            each GLA part alone over a small parameter grid -> results/phase2/gla_design/, table printed and saved
            to results/phase2/gla_design/summary.json. Every configuration tried is counted.
  tune      the chosen GLA configuration on the same 27-point grid as Base and every baseline (tuning splits)
            -> results/tuning-style runs under results/phase2/gla_tune/
Usage: python scripts/phase2_gla.py design|tune [--workers 10]
"""
import argparse, itertools, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS  # noqa: E402
from oracletrack.tracker.run2 import run_many, P2  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

DS = ["visdrone", "mot17", "mot20", "uavdt"]
J = lambda p: json.loads(Path(p).read_text())


def base_sel(d):
    runs = [(J(p)["overall"]["HOTA"], p.parent) for p in (P2 / "base_oracles_tuned" / d).glob("base__g*/metrics.json")]
    assert len(runs) == 36
    h, p = max(runs, key=lambda t: t[0])
    return h, J(p / "config.json")["cfg"]


def design_grid():
    out = {}
    for lam, dl in itertools.product([0.25, 0.5, 1.0], [0.05, 0.1, 0.2]):
        out[f"amb_l{lam}_d{dl}"] = dict(gla_amb=True, gla_lambda=lam, gla_delta=dl)
    for tau, rad in itertools.product([0.6, 0.7, 0.8, 0.9], [0.5, 1.0, 2.0]):
        out[f"reid_t{tau}_r{rad}"] = dict(gla_reid=True, gla_tau=tau, gla_radius=rad)
    for tau, k in itertools.product([0.6, 0.7, 0.8, 0.9], [3, 10]):
        out[f"admit_t{tau}_k{k}"] = dict(gla_admit=True, gla_tau=tau, gla_k=k)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--configs", default=None, help="JSON dict name -> GLA overrides (design stage), replaces the default grid")
    a = ap.parse_args()
    if a.stage == "design":
        grid = json.loads(a.configs) if a.configs else design_grid()
        sel = {d: base_sel(d) for d in DS}
        jobs = [dict(exp="gla_design", name=n, dataset=d, split=SPLITS[d][1], tag="yolo11s", cfg=dict(sel[d][1], **o))
                for d in DS for n, o in grid.items()]
        res = run_many(jobs, a.workers, quiet=True)
        summ = J(P2 / "gla_design" / "summary.json") if (P2 / "gla_design" / "summary.json").exists() else {}
        for n in grid:
            g = {d: res[("gla_design", d, n)]["overall"]["HOTA"] - sel[d][0] for d in DS}
            summ[n] = dict(gain=g, mean=sum(g.values()) / 4, cfg=grid[n])
        write_json(P2 / "gla_design" / "summary.json", summ)
        print(f"{'config':22s}" + "".join(f"{d:>10s}" for d in DS) + f"{'mean':>8s}")
        for n in sorted(grid, key=lambda k: -summ[k]["mean"]):
            print(f"{n:22s}" + "".join(f"{summ[n]['gain'][d]:+10.2f}" for d in DS) + f"{summ[n]['mean']:+8.2f}")
        print("configurations tried so far:", len(summ))
