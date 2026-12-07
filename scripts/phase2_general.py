"""Pre-registration addendum 2: MOT17 with ByteTrack's public YOLOX-X ablation detector, and DanceTrack with OC-SORT's.

Stages
  tune      on the tuning split of each setting: SORT, ByteTrack, OC-SORT (27-point grids, results/tuning/<ds>/<method>__<tag>)
            and the oracle rows re-tuned on the 36-point grid (results/phase2/gen_<tag>_tuned/<ds>/...)
  reported  once on the reported split: Base and the baselines at their tuning selections, and each oracle row at its
            tuning selection (results/phase2/gen_<tag>_reported/<ds>/<row>, results/main/<ds>/<method>__<tag>)
  analyze   bootstrap (10,000 resamples, seed 0) and H8 to H11 -> results/phase2/general_summary.json, results/tables/phase2_general.csv
Usage: python scripts/phase2_general.py tune|reported|analyze [--workers 10]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS  # noqa: E402
import phase2_base as pb  # noqa: E402
from oracletrack.tracker.run2 import P2, run_many  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

SETTINGS = [("mot17", "yolox_x_ablation"), ("dancetrack", "yolox_x_dance")]
BASELINES = ["sort", "bytetrack", "ocsort"]
ROWS = {"base": {}, "Cimg": dict(cam="oracle_image"), "Cgt": dict(cam="oracle_gt_median"), "B": dict(pos="gt_lost"),
        "B_on_C": dict(cam="oracle_image", pos="gt_lost"), "Ball": dict(pos="gt_all"), "A_ids": dict(assoc="gt_ids"), "A": dict(assoc="gt")}
GRID36 = dict(pb.GRID, buffer=[10, 30, 60, pb.INF])
J = lambda p: json.loads(Path(p).read_text())


def tuned_jobs(ds, tag):
    pb.GRID = GRID36
    return [j for n, o in ROWS.items() for j in pb.jobs_for(f"gen_{tag}_tuned", ds, n, pb.BASE, o, tag, split=SPLITS[ds][1])]


def best_run(ds, tag, row):
    runs = [(J(p)["overall"]["HOTA"], p.parent) for p in (P2 / f"gen_{tag}_tuned" / ds).glob(f"{row}__g*/metrics.json")]
    assert len(runs) == 36, (ds, tag, row, len(runs))
    return max(runs, key=lambda t: t[0])[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    from oracletrack.eval import experiment
    if a.stage == "tune":
        for ds, tag in SETTINGS:
            for m in BASELINES:
                experiment.tune(m, ds, SPLITS[ds][1], tag, workers=a.workers, name=f"{m}__{tag}")
            run_many(tuned_jobs(ds, tag), a.workers, quiet=True)
            print(ds, tag, {r: round(J(best_run(ds, tag, r) / "metrics.json")["overall"]["HOTA"], 2) for r in ROWS},
                  {m: round(J(ROOT / "results" / "tuning" / ds / f"{m}__{tag}" / "best.json")["val"]["HOTA"], 2) for m in BASELINES}, flush=True)
    if a.stage == "reported":
        from concurrent.futures import ProcessPoolExecutor
        jobs = []
        for ds, tag in SETTINGS:
            for r in ROWS:
                cfg = J(best_run(ds, tag, r) / "config.json")["cfg"]
                jobs.append(dict(exp=f"gen_{tag}_reported", name=r, dataset=ds, split=SPLITS[ds][2], tag=tag, cfg=cfg, keep_raw=r == "base",
                                 extras=["breakdown", "switch"] if r == "base" else []))
        run_many(jobs, a.workers)
        specs = [dict(exp=f"main/{ds}", run_id=f"{m}__{tag}", method=m, dataset=ds, split=SPLITS[ds][2], tag=tag,
                      params=experiment.best_params(ds, f"{m}__{tag}"), keep_raw=True) for ds, tag in SETTINGS for m in BASELINES]
        with ProcessPoolExecutor(a.workers) as ex:
            for s, o in zip(specs, ex.map(experiment.run_one, specs)):
                print(s["dataset"], s["run_id"], "HOTA", round(o["overall"]["HOTA"], 2), flush=True)
    if a.stage == "analyze":
        from phase2_reported import pooled_hota, pooled_hota_multi
        from oracletrack.eval.mot_eval import evaluate
        out, rows = {}, []
        for ds, tag in SETTINGS:
            test = SPLITS[ds][2]
            M = {r: J(P2 / f"gen_{tag}_reported" / ds / r / "metrics.json") for r in ROWS}
            for m in BASELINES:
                pp = P2 / "general_parts" / ds / f"{m}__{tag}.json"
                if not pp.exists():
                    e = evaluate(ds, test, ROOT / "results" / "main" / ds / f"{m}__{tag}" / "raw", cores=1)
                    write_json(pp, dict(overall=e["overall"], hota_parts=e["hota_parts"]))
                M[m] = J(pp)
            es = list(M["base"]["hota_parts"]); seqs = sorted({e.split("__")[0] for e in es}); by = {s: [e for e in es if e.split("__")[0] == s] for s in seqs}
            for k, v in M.items():
                assert abs(pooled_hota(v["hota_parts"], es) - v["overall"]["HOTA"]) < 1e-6, (ds, k)
            rng = np.random.default_rng(0); draws = [rng.choice(len(seqs), len(seqs)) for _ in range(10000)]
            boot = {k: np.array([pooled_hota_multi(v["hota_parts"], [by[seqs[i]] for i in dr]) for dr in draws]) for k, v in M.items()}
            tun = {r: J(best_run(ds, tag, r) / "metrics.json")["overall"]["HOTA"] for r in ROWS}
            tunb = {m: J(ROOT / "results" / "tuning" / ds / f"{m}__{tag}" / "best.json")["val"]["HOTA"] for m in BASELINES}
            key = f"{ds}/{tag}"; out[key] = {"n_sequences": len(seqs)}
            for k, v in M.items():
                o = v["overall"]; d = boot[k] - boot["base"]
                out[key][k] = dict(HOTA=o["HOTA"], AssA=o["AssA"], DetA=o["DetA"], IDF1=o["IDF1"], MOTA=o["MOTA"], IDSW=o["IDSW"],
                                   diff_vs_base=o["HOTA"] - M["base"]["overall"]["HOTA"], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                                   tuning_HOTA=(tun.get(k) if k in tun else tunb[k]))
                rows.append([ds, tag, k, round(o["HOTA"], 2), round(out[key][k]["diff_vs_base"], 2), round(out[key][k]["lo"], 2), round(out[key][k]["hi"], 2),
                             round(o["AssA"], 2), round(o["DetA"], 2), round(o["IDF1"], 2), round(out[key][k]["tuning_HOTA"], 2)])
                print(*rows[-1], flush=True)
        g = lambda key, r: out[key][r]["diff_vs_base"]
        K = [f"{ds}/{tag}" for ds, tag in SETTINGS]
        hyp = {"H8": dict(values={k: -max(g(k, "bytetrack"), g(k, "ocsort")) for k in K}, holds=all(max(g(k, "bytetrack"), g(k, "ocsort")) <= 0.5 for k in K),
                          statement="Base within 0.5 HOTA of the better of ByteTrack and OC-SORT on both reported splits (value = Base minus better baseline)"),
               "H9": dict(values={k: [g(k, "A_ids"), g(k, "B")] for k in K}, holds=all(g(k, "A_ids") > g(k, "B") for k in K), statement="A_ids gains more than B on both"),
               "H10": dict(values={k: g(k, "B") for k in K}, holds=g(K[1], "B") > g(K[0], "B"), statement="B gains more on DanceTrack than on MOT17-YOLOX"),
               "H11": dict(values=g(K[1], "Cimg"), holds=g(K[1], "Cimg") < 1.0, statement="Cimg gains < 1.0 on DanceTrack")}
        out["hypotheses"] = hyp
        write_json(P2 / "general_summary.json", out)
        with open(ROOT / "results" / "tables" / "phase2_general.csv", "w", newline="") as f:
            c = csv.writer(f); c.writerow(["dataset", "detector", "run", "HOTA", "diff_vs_base", "ci_lo", "ci_hi", "AssA", "DetA", "IDF1", "tuning_HOTA"]); c.writerows(rows)
        print(json.dumps(hyp, indent=1))
