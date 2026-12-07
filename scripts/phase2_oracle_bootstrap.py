"""Phase 2 (review response): sequence-bootstrap intervals for the re-tuned oracle gains on the tuning splits.

For every row of results/phase2/base_oracles_tuned (each oracle re-tuned on the 36-point grid), the selected setting is
the one with the highest HOTA, as in phase2_base.summarize. The gain over Base (re-tuned on the same grid) is resampled
over sequences (10,000 paired resamples, seed 0), pooling HOTA counts exactly as TrackEval does (checked).
Caveat stated with the result: the setting was selected on the same split, so the interval describes sequence-to-sequence
variation at the selected setting, not selection uncertainty.
Usage: python scripts/phase2_oracle_bootstrap.py  -> results/phase2/base_oracles_tuned/bootstrap.json, results/tables/phase2_oracles_tuned.csv
"""
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from phase2_reported import pooled_hota, pooled_hota_multi  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

E = ROOT / "results" / "phase2" / "base_oracles_tuned"
DS = ["visdrone", "mot17", "mot20", "uavdt"]
ROWS = ["base", "cam_test", "Cimg", "Cgt", "B", "B_on_C", "Ball", "Ball_on_C", "A_ids", "A"]
J = lambda p: json.loads(Path(p).read_text())


def best(d, row):
    runs = [(J(p)["overall"]["HOTA"], p.parent) for p in (E / d).glob(f"{row}__g*/metrics.json")]
    assert len(runs) == 36, (d, row, len(runs))
    h, p = max(runs, key=lambda t: t[0])
    m = J(p / "metrics.json"); cfg = J(p / "config.json")
    return dict(HOTA=h, m=m, grid=cfg.get("grid"), run=p.name)


if __name__ == "__main__":
    res, rows = {}, []
    for d in DS:
        B = {r: best(d, r) for r in ROWS}
        es = list(B["base"]["m"]["hota_parts"]); seqs = sorted({e.split("__")[0] for e in es})
        by = {s: [e for e in es if e.split("__")[0] == s] for s in seqs}
        for r, v in B.items():
            assert abs(pooled_hota(v["m"]["hota_parts"], es) - v["HOTA"]) < 1e-6, (d, r)
        rng = np.random.default_rng(0); draws = [rng.choice(len(seqs), len(seqs)) for _ in range(10000)]
        boot = {r: np.array([pooled_hota_multi(B[r]["m"]["hota_parts"], [by[seqs[i]] for i in dr]) for dr in draws]) for r in ROWS}
        res[d] = {}
        for r in ROWS:
            diff = boot[r] - boot["base"]; o = B[r]["m"]["overall"]
            res[d][r] = dict(HOTA=round(B[r]["HOTA"], 3), gain=round(B[r]["HOTA"] - B["base"]["HOTA"], 3), lo=round(float(np.percentile(diff, 2.5)), 3),
                             hi=round(float(np.percentile(diff, 97.5)), 3), grid=B[r]["grid"], run=B[r]["run"], n_sequences=len(seqs),
                             AssA=round(o["AssA"], 2), DetA=round(o["DetA"], 2), IDF1=round(o["IDF1"], 2), Recall=round(o["Recall"], 2), Precision=round(o["Precision"], 2))
            g = B[r]["grid"]
            rows.append([d, r, res[d][r]["HOTA"], res[d][r]["gain"], res[d][r]["lo"], res[d][r]["hi"], g["det_high"], g["match"], g["buffer"],
                         res[d][r]["AssA"], res[d][r]["DetA"], res[d][r]["Recall"], res[d][r]["Precision"]])
            print(*rows[-1], flush=True)
    write_json(E / "bootstrap.json", res)
    with open(ROOT / "results" / "tables" / "phase2_oracles_tuned.csv", "w", newline="") as f:
        c = csv.writer(f); c.writerow(["dataset", "row", "HOTA", "gain", "ci_lo", "ci_hi", "det_high", "match", "buffer", "AssA", "DetA", "Recall", "Precision"]); c.writerows(rows)
