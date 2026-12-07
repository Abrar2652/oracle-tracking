"""Second review response (independent automated review, 2026-12-06).

Stages
  exact      tuning splits only: the position oracles with the Kalman state set to the annotation (measurement-noise
             standard deviation scaled by 1e-3 instead of 0.1), re-tuned on the same 36-point grid as every oracle row
             (results/phase2/base_oracles_tuned/<ds>/B_exact__gNN, Ball_exact__gNN). Answers "B passes the annotation
             through a finite-noise filter, so it is not the best position a lost track can have".
  contrasts  direct paired contrasts that were only implied before, from stored per-sequence HOTA counts (no new run):
             A_ids - B and A - B on tuning splits, YOLO11s reported splits, and the two addendum-2 settings; leave-one-
             sequence-out point values of A_ids - B; B_exact - B on tuning splits. 10,000 paired sequence resamples, seed 0.
             -> results/phase2/review2/contrasts.json, results/tables/phase2_review2_contrasts.csv
Usage: python scripts/phase2_review2.py exact|contrasts [--workers 10]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from phase2_reported import pooled_hota, pooled_hota_multi  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

P2 = ROOT / "results" / "phase2"; T = P2 / "base_oracles_tuned"; OUT = P2 / "review2"
DS = ["visdrone", "mot17", "mot20", "uavdt"]
EXACT = {"B_exact": dict(pos="gt_lost", virt_scale=1e-3), "Ball_exact": dict(pos="gt_all", virt_scale=1e-3)}
J = lambda p: json.loads(Path(p).read_text())


def best_tuned(d, row):
    runs = [(J(p)["overall"]["HOTA"], p.parent) for p in (T / d).glob(f"{row}__g*/metrics.json")]
    assert len(runs) == 36, (d, row, len(runs))
    return J(max(runs, key=lambda t: t[0])[1] / "metrics.json")


def contrast(M, pairs, n=10000):
    """M: name -> metrics with hota_parts over the same evaluated sequences. Returns {"a - b": {...}}."""
    first = next(iter(M.values()))
    es = list(first["hota_parts"]); seqs = sorted({e.split("__")[0] for e in es})
    by = {s: [e for e in es if e.split("__")[0] == s] for s in seqs}
    for k, m in M.items():
        assert set(m["hota_parts"]) == set(es), k
        assert abs(pooled_hota(m["hota_parts"], es) - m["overall"]["HOTA"]) < 1e-6, k
    rng = np.random.default_rng(0); draws = [rng.choice(len(seqs), len(seqs)) for _ in range(n)]
    boot = {k: np.array([pooled_hota_multi(m["hota_parts"], [by[seqs[i]] for i in dr]) for dr in draws]) for k, m in M.items()}
    out = {}
    for a, b in pairs:
        d = boot[a] - boot[b]
        keep = {s: [e for e in es if e.split("__")[0] != s] for s in seqs}  # MOT names carry no "__class" suffix
        loo = {s: pooled_hota(M[a]["hota_parts"], keep[s]) - pooled_hota(M[b]["hota_parts"], keep[s]) for s in seqs}
        out[f"{a} - {b}"] = dict(point=M[a]["overall"]["HOTA"] - M[b]["overall"]["HOTA"], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                                 share_positive=float((d > 0).mean()), loo_min=min(loo.values()), loo_max=max(loo.values()), loo=loo, n_sequences=len(seqs))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    if a.stage == "exact":
        import phase2_base as pb
        from oracletrack.tracker.run2 import run_many
        pb.GRID = dict(pb.GRID, buffer=[10, 30, 60, pb.INF])
        jobs = [j for d in DS for n, o in EXACT.items() for j in pb.jobs_for("base_oracles_tuned", d, n, pb.BASE, o, "yolo11s")]
        run_many(jobs, a.workers, quiet=True)
        for d in DS:
            print(d, {r: round(best_tuned(d, r)["overall"]["HOTA"], 2) for r in ["base", "B", "B_exact", "Ball", "Ball_exact"]}, flush=True)
    if a.stage == "contrasts":
        res, rows = {}, []
        have_exact = all(len(list((T / d).glob("B_exact__g*/metrics.json"))) == 36 for d in DS)
        for d in DS:
            names = ["base", "B", "Ball", "A_ids", "A"] + (["B_exact", "Ball_exact"] if have_exact else [])
            pairs = [("A_ids", "B"), ("A", "B"), ("A_ids", "Ball")] + ([("B_exact", "B"), ("Ball_exact", "Ball"), ("B_exact", "base")] if have_exact else [])
            res[f"tuning/{d}"] = contrast({r: best_tuned(d, r) for r in names}, pairs)
            M = {"Base": J(P2 / "reported" / d / "Base" / "metrics.json")}
            M.update({r: J(P2 / "reported_oracles" / d / r / "metrics.json") for r in ["B", "Ball", "A_ids", "A"]})
            res[f"reported/{d}"] = contrast(M, [("A_ids", "B"), ("A", "B"), ("A_ids", "Ball")])
        for ds, tag in [("mot17", "yolox_x_ablation"), ("dancetrack", "yolox_x_dance")]:
            M = {r: J(P2 / f"gen_{tag}_reported" / ds / r / "metrics.json") for r in ["base", "B", "Ball", "A_ids", "A"]}
            res[f"reported_{tag}/{ds}"] = contrast(M, [("A_ids", "B"), ("A", "B"), ("A_ids", "Ball")])
        for k, v in res.items():
            for p, x in v.items():
                rows.append([k, p, round(x["point"], 2), round(x["lo"], 2), round(x["hi"], 2), round(x["share_positive"], 4), round(x["loo_min"], 2), round(x["loo_max"], 2), x["n_sequences"]])
                print(*rows[-1], flush=True)
        write_json(OUT / "contrasts.json", res)
        with open(ROOT / "results" / "tables" / "phase2_review2_contrasts.csv", "w", newline="") as f:
            c = csv.writer(f); c.writerow(["setting", "contrast", "point", "ci_lo", "ci_hi", "share_resamples_positive", "leave_one_out_min", "leave_one_out_max", "n_sequences"]); c.writerows(rows)
