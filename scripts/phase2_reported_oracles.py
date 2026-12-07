"""Pre-registration addendum 1: oracle ceilings on the reported splits and hypotheses H4 to H7.

Reads the single oracle runs in results/phase2/reported_oracles/<dataset>/<row>/ and the Base run made under the
original pre-registration (results/phase2/reported/<dataset>/Base/). Paired sequence bootstrap of each row minus Base,
10,000 resamples, seed 0, judged on the point estimate (as pre-registered). Writes
results/phase2/reported_oracles/summary.json and results/tables/phase2_reported_oracles.csv.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from phase2_reported import pooled_hota, pooled_hota_multi  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

P2 = ROOT / "results" / "phase2"; E = P2 / "reported_oracles"
DS = ["visdrone", "mot17", "mot20", "uavdt"]
ROWS = ["Cimg", "Cgt", "B", "B_on_C", "Ball", "Ball_on_C", "A_ids", "A"]
J = lambda p: json.loads(Path(p).read_text())

if __name__ == "__main__":
    out, rows = {}, []
    tun = J(P2 / "base_oracles_tuned" / "bootstrap.json")
    for d in DS:
        M = {"Base": J(P2 / "reported" / d / "Base" / "metrics.json")}
        M.update({r: J(E / d / r / "metrics.json") for r in ROWS})
        es = list(M["Base"]["hota_parts"]); seqs = sorted({e.split("__")[0] for e in es})
        by = {s: [e for e in es if e.split("__")[0] == s] for s in seqs}
        for k, m in M.items():
            assert abs(pooled_hota(m["hota_parts"], es) - m["overall"]["HOTA"]) < 1e-6, (d, k)
        rng = np.random.default_rng(0); draws = [rng.choice(len(seqs), len(seqs)) for _ in range(10000)]
        boot = {k: np.array([pooled_hota_multi(m["hota_parts"], [by[seqs[i]] for i in dr]) for dr in draws]) for k, m in M.items()}
        b = M["Base"]["overall"]; out[d] = {"Base": dict(HOTA=b["HOTA"], AssA=b["AssA"], DetA=b["DetA"], Recall=b["Recall"], Precision=b["Precision"], n_sequences=len(seqs))}
        for r in ROWS:
            o = M[r]["overall"]; diff = boot[r] - boot["Base"]
            out[d][r] = dict(HOTA=o["HOTA"], gain=o["HOTA"] - b["HOTA"], lo=float(np.percentile(diff, 2.5)), hi=float(np.percentile(diff, 97.5)),
                             AssA=o["AssA"], DetA=o["DetA"], Recall=o["Recall"], Precision=o["Precision"], tuning_gain=tun[d][r]["gain"])
            rows.append([d, r, round(o["HOTA"], 2), round(out[d][r]["gain"], 2), round(out[d][r]["lo"], 2), round(out[d][r]["hi"], 2),
                         round(tun[d][r]["gain"], 2), round(o["AssA"], 2), round(o["DetA"], 2), round(o["Recall"], 2), round(o["Precision"], 2)])
            print(*rows[-1], flush=True)
    g = lambda d, r: out[d][r]["gain"]
    share = {d: (g(d, "A") - g(d, "A_ids")) / g(d, "A") for d in DS}
    hyp = {
        "H4": dict(statement="B gains < 3.0 HOTA on at least 3 of 4 reported splits", values={d: g(d, "B") for d in DS},
                   holds=sum(g(d, "B") < 3.0 for d in DS) >= 3),
        "H5": dict(statement="A_ids gains more than B on every reported split", values={d: [g(d, "A_ids"), g(d, "B")] for d in DS},
                   holds=all(g(d, "A_ids") > g(d, "B") for d in DS)),
        "H6": dict(statement="admission share (A - A_ids)/(A - Base) largest on VisDrone", values=share,
                   holds=max(share, key=share.get) == "visdrone"),
        "H7": dict(statement="Cimg gains >= 1.0 on VisDrone and < 1.0 on MOT20 and UAVDT", values={d: g(d, "Cimg") for d in DS},
                   holds=g("visdrone", "Cimg") >= 1.0 and g("mot20", "Cimg") < 1.0 and g("uavdt", "Cimg") < 1.0),
    }
    out["hypotheses"] = hyp
    write_json(E / "summary.json", out)
    with open(ROOT / "results" / "tables" / "phase2_reported_oracles.csv", "w", newline="") as f:
        c = csv.writer(f); c.writerow(["dataset", "row", "HOTA", "gain", "ci_lo", "ci_hi", "tuning_gain", "AssA", "DetA", "Recall", "Precision"]); c.writerows(rows)
    print(json.dumps(hyp, indent=1))
