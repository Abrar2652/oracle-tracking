"""Third review response (independent automated review, 2026-12-07). Tuning splits only.

Stage run: three new rows, each re-tuned on the same 36-point grid as every oracle row (results/phase2/base_oracles_tuned/<ds>/<row>__gNN)
  A_ids_gate  identity oracle restricted to Base's geometric gate: a detection extends its identity's track only if 1 - IoU with the
              predicted box passes Base's threshold (match for high-score, match2 for low-score detections); otherwise the
              detection is handled by Base's ordinary passes and may start a new track. Answers "identity routing can recover
              pairs the gate excludes, so A_ids - B mixes confusion resolution with gate relaxation".
  base_nodedup Base with duplicate-track removal switched off, solver unchanged. Answers "toggle duplicate removal with the solver fixed".
  B_nodedup   the lost-track position oracle on that tracker (added after the first three rows were scored): does the oracle raise
              identity switches once duplicate removal is off but the cost-limited solver stays?
  gla_joint   the best pooled-appearance configuration of the design sweep (reid_t0.9_r2.0, causal centering on) re-tuned
              jointly on the grid instead of at Base's setting. Answers "the GLA search was not jointly re-tuned".
Stage iou: sensitivity of the oracle rows to the IoU a detection needs with an annotation to receive its identity (0.5 in every
  other run): A, A_ids, A_ids_gate and B at 0.3 and 0.7, each re-tuned on the 36-point grid (rows <row>_iou0.3, <row>_iou0.7)
  -> results/phase2/review3/iou_sensitivity.json, results/tables/phase2_review3_iou.csv
Stage contrasts: paired sequence bootstrap (10,000 resamples, seed 0) and leave-one-sequence-out ranges
  -> results/phase2/review3/contrasts.json, results/tables/phase2_review3_contrasts.csv
Stage reported (pre-registration addendum 3, H12-H16): A_ids_gate, base_nodedup, B_nodedup once on each reported split at the
  setting selected for that row on the tuning split -> results/phase2/reported_oracles/<ds>/<row>/. Nothing is selected here.
Stage reported_analyze: paired bootstrap and hypotheses -> results/phase2/reported_oracles/addendum3.json,
  results/tables/phase2_addendum3.csv
Usage: python scripts/phase2_review3.py run|iou|contrasts|reported|reported_analyze [--workers 10]
"""
import argparse, csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from phase2_review2 import best_tuned, contrast, T, DS  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

OUT = ROOT / "results" / "phase2" / "review3"
ROWS = {"A_ids_gate": dict(assoc="gt_ids", orc_gate=True),
        "base_nodedup": dict(dedup=False),
        "B_nodedup": dict(pos="gt_lost", dedup=False),
        "gla_joint": dict(gla_reid=True, gla_tau=0.9, gla_radius=2.0)}
IOU_ROWS = {"A": dict(assoc="gt"), "A_ids": dict(assoc="gt_ids"), "A_ids_gate": dict(assoc="gt_ids", orc_gate=True), "B": dict(pos="gt_lost")}
IOUS = [0.3, 0.7]
PAIRS = [("A_ids", "A_ids_gate"), ("A_ids_gate", "B"), ("A_ids_gate", "base"), ("base", "base_nodedup"), ("gla_joint", "base"),
         ("B_nodedup", "base_nodedup"), ("B", "B_nodedup")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    if a.stage == "run":
        import phase2_base as pb
        from oracletrack.tracker.run2 import run_many
        pb.GRID = dict(pb.GRID, buffer=[10, 30, 60, pb.INF])
        jobs = [j for d in DS for n, o in ROWS.items() for j in pb.jobs_for("base_oracles_tuned", d, n, pb.BASE, o, "yolo11s")]
        run_many(jobs, a.workers, quiet=True)
        for d in DS:
            print(d, {r: round(best_tuned(d, r)["overall"]["HOTA"], 2) for r in ["base", "B", "A_ids", "A_ids_gate", "base_nodedup", "gla_joint", "B_nodedup"]}, flush=True)
    if a.stage == "iou":
        import phase2_base as pb
        from oracletrack.tracker.run2 import run_many
        pb.GRID = dict(pb.GRID, buffer=[10, 30, 60, pb.INF])
        jobs = [j for d in DS for t in IOUS for n, o in IOU_ROWS.items()
                for j in pb.jobs_for("base_oracles_tuned", d, f"{n}_iou{t}", pb.BASE, dict(o, orc_iou=t), "yolo11s")]
        run_many(jobs, a.workers, quiet=True)
        res, rows = {}, []
        for d in DS:
            b = best_tuned(d, "base")["overall"]
            res[d] = {"base": {k: b[k] for k in ("HOTA", "AssA", "DetA")}}
            for t in [0.3, 0.5, 0.7]:
                for n in IOU_ROWS:
                    m = best_tuned(d, n if t == 0.5 else f"{n}_iou{t}")["overall"]
                    res[d][f"{n}@{t}"] = {k: m[k] for k in ("HOTA", "AssA", "DetA")}
                g = {n: res[d][f"{n}@{t}"]["HOTA"] - b["HOTA"] for n in IOU_ROWS}
                share = (g["A"] - g["A_ids"]) / g["A"] if g["A"] > 0 else float("nan")
                rows.append([d, t] + [round(g[n], 2) for n in IOU_ROWS] + [round(g["A_ids_gate"] - g["B"], 2), round(g["A_ids"] - g["A_ids_gate"], 2), round(100 * share, 1)])
                print(*rows[-1], flush=True)
        write_json(OUT / "iou_sensitivity.json", res)
        with open(ROOT / "results" / "tables" / "phase2_review3_iou.csv", "w", newline="") as f:
            c = csv.writer(f); c.writerow(["dataset", "orc_iou", "gain_A", "gain_A_ids", "gain_A_ids_gate", "gain_B", "gated_minus_B", "beyond_gate", "admission_share_pct"]); c.writerows(rows)
    if a.stage == "reported":
        from pipeline import SPLITS
        from oracletrack.tracker.run2 import run_many
        R3 = {k: ROWS[k] for k in ("A_ids_gate", "base_nodedup", "B_nodedup")}
        for d in DS:
            for n in R3:
                assert not (ROOT / "results" / "phase2" / "reported_oracles" / d / n).exists(), (d, n, "already run")
        jobs = [dict(exp="reported_oracles", name=n, dataset=d, split=SPLITS[d][2], tag="yolo11s", extras=["breakdown", "switch"], keep_raw=False,
                     cfg=json.loads((max(((json.loads(p.read_text())["overall"]["HOTA"], p.parent) for p in (T / d).glob(f"{n}__g*/metrics.json")))[1] / "config.json").read_text())["cfg"])
                for d in DS for n in R3]
        assert len(jobs) == 12
        run_many(jobs, a.workers)
        print("done", len(jobs), "runs")
    if a.stage == "reported_analyze":
        E = ROOT / "results" / "phase2" / "reported_oracles"
        res, rows, g = {}, [], {}
        for d in DS:
            M = {"base": json.loads((ROOT / "results" / "phase2" / "reported" / d / "Base" / "metrics.json").read_text())}
            M.update({r: json.loads((E / d / r / "metrics.json").read_text()) for r in ["B", "A_ids", "A_ids_gate", "base_nodedup", "B_nodedup"]})
            res[d] = contrast(M, [("A_ids_gate", "base"), ("B", "base"), ("A_ids_gate", "B"), ("A_ids", "A_ids_gate"), ("B_nodedup", "base_nodedup"), ("base", "base_nodedup")])
            res[d]["_rows"] = {r: {k: m["overall"][k] for k in ("HOTA", "AssA", "DetA", "IDF1", "IDSW")} for r, m in M.items()}
            h = {r: m["overall"]["HOTA"] for r, m in M.items()}; g[d] = h
            for p, x in res[d].items():
                if p != "_rows":
                    rows.append([d, p, round(x["point"], 2), round(x["lo"], 2), round(x["hi"], 2), round(x["loo_min"], 2), round(x["loo_max"], 2), x["n_sequences"]])
                    print(*rows[-1], flush=True)
        share = {d: (g[d]["A_ids"] - g[d]["A_ids_gate"]) / (g[d]["A_ids"] - g[d]["base"]) for d in DS}
        idsw = {d: [res[d]["_rows"]["base_nodedup"]["IDSW"], res[d]["_rows"]["B_nodedup"]["IDSW"]] for d in DS}
        hyp = {
            "H12": dict(statement="A_ids_gate - Base > B - Base on MOT17, MOT20, UAVDT", values={d: g[d]["A_ids_gate"] - g[d]["B"] for d in DS},
                        holds=all(g[d]["A_ids_gate"] > g[d]["B"] for d in ["mot17", "mot20", "uavdt"])),
            "H13": dict(statement="on VisDrone test-dev A_ids_gate gains no more than B", values=g["visdrone"]["A_ids_gate"] - g["visdrone"]["B"],
                        holds=g["visdrone"]["A_ids_gate"] <= g["visdrone"]["B"]),
            "H14": dict(statement="beyond-gate share largest on VisDrone", values=share, holds=max(share, key=share.get) == "visdrone"),
            "H15": dict(statement="on UAVDT B_nodedup < base_nodedup (HOTA)", values=g["uavdt"]["B_nodedup"] - g["uavdt"]["base_nodedup"],
                        holds=g["uavdt"]["B_nodedup"] < g["uavdt"]["base_nodedup"]),
            "H16": dict(statement="B_nodedup IDSW > base_nodedup IDSW on >= 3 of 4", values=idsw, holds=sum(b > a for a, b in idsw.values()) >= 3),
        }
        res["hypotheses"] = hyp
        write_json(E / "addendum3.json", res)
        with open(ROOT / "results" / "tables" / "phase2_addendum3.csv", "w", newline="") as f:
            c = csv.writer(f); c.writerow(["dataset", "contrast", "point", "ci_lo", "ci_hi", "leave_one_out_min", "leave_one_out_max", "n_sequences"]); c.writerows(rows)
        print(json.dumps(hyp, indent=1))
    if a.stage == "contrasts":
        res, rows = {}, []
        for d in DS:
            M = {r: best_tuned(d, r) for r in ["base", "B", "A_ids"] + list(ROWS)}
            res[f"tuning/{d}"] = contrast(M, PAIRS)
            for r, m in M.items():
                res[f"tuning/{d}"].setdefault("_rows", {})[r] = {k: m["overall"][k] for k in ("HOTA", "AssA", "DetA", "IDF1", "IDSW")}
        for k, v in res.items():
            for p, x in v.items():
                if p == "_rows":
                    continue
                rows.append([k, p, round(x["point"], 2), round(x["lo"], 2), round(x["hi"], 2), round(x["share_positive"], 4), round(x["loo_min"], 2), round(x["loo_max"], 2), x["n_sequences"]])
                print(*rows[-1], flush=True)
        write_json(OUT / "contrasts.json", res)
        with open(ROOT / "results" / "tables" / "phase2_review3_contrasts.csv", "w", newline="") as f:
            c = csv.writer(f); c.writerow(["setting", "contrast", "point", "ci_lo", "ci_hi", "share_resamples_positive", "leave_one_out_min", "leave_one_out_max", "n_sequences"]); c.writerows(rows)
