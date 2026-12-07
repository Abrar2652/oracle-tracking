"""Phase 2 tables from stored runs (tuning splits). Writes results/tables/phase2_*.csv.

  phase2_oracles_first_tracker.csv   Step 1 oracle rows on the first-study no-GCN tracker
  phase2_oracles_base.csv            the same rows on Base
  phase2_components.csv              Base and each component removed or added (27 settings each)
  phase2_parity.csv                  Base against the baselines, camera-motion compensation on and off
  phase2_oracles_by_sequence.csv     per sequence: camera shift, and HOTA of buffer / camera / position oracles at buffer 30
  phase2_gates.json                  gate thresholds next to measured values
Usage: python scripts/phase2_tables.py
"""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS
from oracletrack.data.convert import list_seqs, proc_dir
R = ROOT / "results"; P2 = R / "phase2"; T = R / "tables"
DS = ["visdrone", "mot17", "mot20", "uavdt"]
J = lambda p: json.loads(Path(p).read_text())


def w(name, header, rows):
    with open(T / name, "w", newline="") as f:
        c = csv.writer(f); c.writerow(header); c.writerows(rows)
    print("wrote", name, len(rows))


def oracle_table(exp, name):
    rows = []
    for d in DS:
        for p in sorted((P2 / exp / d).iterdir()):
            if not (p / "metrics.json").exists():
                continue
            o = J(p / "metrics.json")["overall"]; rec = J(p / "breakdown.json")["recovery"]
            sw = J(p / "switch.json") if (p / "switch.json").exists() else (J(p / "switch_types.json") if (p / "switch_types.json").exists() else {})
            rows.append([d, p.name] + [round(o[k], 2) for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA")] + [o["IDSW"]] +
                        [rec[k]["rate"] for k in rec] + [rec[k]["gaps"] for k in rec] + [sw.get(k, "") for k in ("changes", "ret", "gap", "contiguous")])
    g = ["1", "2-3", "4-10", "11-30", ">30"]
    w(name, ["dataset", "row", "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW"] + [f"kept_gap_{k}_pct" for k in g] + [f"n_gap_{k}" for k in g] +
      ["id_changes", "returns", "across_gap", "contiguous"], rows)


def gates():
    out = {}
    for exp, key in (("oracles", "first_study_tracker"), ("base_oracles", "Base")):
        h = lambda d, r: J(P2 / exp / d / r / "metrics.json")["overall"]["HOTA"]
        cimg = "Cimg_inf"
        b = {d: round(h(d, "B_inf") - h(d, "base"), 2) for d in DS}
        bc = {d: round(h(d, "B_inf") - h(d, cimg), 2) for d in DS}
        out[f"gate1_{key}"] = dict(rule="B - base >= 3 HOTA on >= 2 benchmarks; B - C >= 1 HOTA on >= 1 benchmark",
                                   B_minus_base=b, B_minus_C_image=bc, A_minus_base={d: round(h(d, "A") - h(d, "base"), 2) for d in DS},
                                   part1_met=sum(v >= 3 for v in b.values()) >= 2, part2_met=any(v >= 1 for v in bc.values()))
    s = J(P2 / "base" / "summary.json")
    best = lambda d, m: J(R / "tuning" / d / m / "best.json")["val"]["HOTA"]
    g2 = {}
    for d in DS:
        base = s[d]["base"]["HOTA"]
        g2[d] = dict(Base=round(base, 2), bytetrack=round(best(d, "bytetrack"), 2), ocsort=round(best(d, "ocsort"), 2), botsort_cmc_off=round(best(d, "botsort_nocmc"), 2),
                     vs_best_of_bytetrack_ocsort=round(base - max(best(d, "bytetrack"), best(d, "ocsort")), 2), vs_botsort_cmc_off=round(base - best(d, "botsort_nocmc"), 2))
    out["gate2"] = dict(rule="Base within 0.5 HOTA of best of ByteTrack/OC-SORT on every tuning split, within 1.5 of BoT-SORT with CMC off", values=g2,
                        met=all(v["vs_best_of_bytetrack_ocsort"] >= -0.5 and v["vs_botsort_cmc_off"] >= -1.5 for v in g2.values()))
    (T / "phase2_gates.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def components():
    s = J(P2 / "base" / "summary.json")
    rows = [[c] + [round(s[d][c]["HOTA"], 2) for d in DS] + [round(sum(s[d][c]["HOTA"] for d in DS) / 4, 2)] + [json.dumps(s[d][c]["grid"]) for d in DS] for c in s[DS[0]]]
    w("phase2_components.csv", ["config"] + DS + ["mean"] + [f"selected_{d}" for d in DS], rows)
    rows = []
    for d in DS:
        rows.append([d, "Base", "off", round(s[d]["base"]["HOTA"], 2), round(s[d]["base"]["AssA"], 2), round(s[d]["base"]["IDF1"], 2), s[d]["base"]["IDSW"]])
        rows.append([d, "Base", "on (image)", round(s[d]["plus_cam_image"]["HOTA"], 2), round(s[d]["plus_cam_image"]["AssA"], 2), round(s[d]["plus_cam_image"]["IDF1"], 2), s[d]["plus_cam_image"]["IDSW"]])
        for m, base, on in (("bytetrack", "bytetrack", "off"), ("bytetrack_cmc", "bytetrack", "on"), ("ocsort", "ocsort", "off"), ("ocsort_cmc", "ocsort", "on"),
                            ("botsort_nocmc", "botsort", "off"), ("botsort", "botsort", "on"), ("deepocsort_nocmc", "deepocsort", "off"), ("deepocsort", "deepocsort", "on"),
                            ("strongsort_nocmc", "strongsort", "off"), ("strongsort", "strongsort", "on")):
            p = R / "tuning" / d / m / "best.json"
            if p.exists():
                v = J(p)["val"]; rows.append([d, base, on, round(v["HOTA"], 2), round(v["AssA"], 2), round(v["IDF1"], 2), v["IDSW"]])
    w("phase2_parity.csv", ["dataset", "tracker", "camera_motion_compensation", "HOTA", "AssA", "IDF1", "IDSW"], rows)


def by_sequence():
    rows = []
    for d in DS:
        split = SPLITS[d][1]
        m = {r: J(P2 / "base_oracles" / d / r / "metrics.json")["per_seq"] for r in ("E_30", "Cimg_30", "B_30", "A")}
        for seq in list_seqs(d, split):
            shift = J(proc_dir(d) / "cmc_oracle" / split / f"{seq}.json")["median_shift_px"]
            e = m["E_30"][seq]["HOTA"]
            rows.append([d, seq, round(shift, 2), round(e, 2)] + [round(m[r][seq]["HOTA"] - e, 2) for r in ("Cimg_30", "B_30", "A")])
    w("phase2_oracles_by_sequence.csv", ["dataset", "sequence", "median_camera_shift_px_per_frame", "HOTA_buffer30", "camera_oracle_gain", "position_oracle_gain", "association_oracle_gain"], rows)
    for r in rows: print(*r)


if __name__ == "__main__":
    oracle_table("oracles", "phase2_oracles_first_tracker.csv"); oracle_table("base_oracles", "phase2_oracles_base.csv")
    components(); by_sequence(); gates()
