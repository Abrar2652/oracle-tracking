"""Phase 2: the pre-registered evaluation on the reported splits (PREREGISTRATION.md). Each run once.

  run        Base and Base + image camera-motion compensation; baselines with compensation switched the other way
  bootstrap  paired bootstrap over sequences (10,000 resamples, seed 0) of HOTA differences, from stored outputs
Output: results/phase2/reported/<dataset>/<run>/, results/main/<dataset>/<tracker>_cmc|_nocmc/,
        results/phase2/reported/bootstrap.json, results/tables/phase2_reported.csv
"""
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS
from oracletrack.eval.experiment import RESULTS, best_params
from oracletrack.eval import experiment
from oracletrack.tracker import run2
from oracletrack.utils import write_json

P2 = RESULTS / "phase2"; DS = ["visdrone", "mot17", "mot20", "uavdt"]; TAG = "yolo11s"  # pinned: SPLITS also holds dancetrack (addendum 2)
VARIANTS = ["bytetrack_cmc", "ocsort_cmc", "botsort_nocmc", "deepocsort_nocmc", "strongsort_nocmc"]
J = lambda p: json.loads(Path(p).read_text())


def _job(j):
    if j["kind"] == "base":
        _, m = run2.run_one(j["job"]); return j["label"], m["overall"]
    return j["label"], experiment.run_one(j["job"])["overall"]


def stage_run(workers):
    s = {d: J(P2 / "base" / "summary.json")[d] for d in DS}
    jobs = []
    for d in DS:
        test = SPLITS[d][2]
        for name, row in (("Base", "base"), ("Base_cam", "plus_cam_image")):
            jobs.append(dict(kind="base", label=f"{d}/{name}", job=dict(exp="reported", name=name, dataset=d, split=test, tag=TAG, cfg=s[d][row]["cfg"],
                                                                      keep_raw=True, extras=["breakdown", "switch"])))
        for v in VARIANTS:
            jobs.append(dict(kind="baseline", label=f"{d}/{v}", job=dict(exp=f"main/{d}", run_id=v, method=v, dataset=d, split=test, tag=TAG,
                                                                         params=best_params(d, v), keep_raw=True)))
    with ProcessPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(_job, j) for j in jobs]):
            l, o = fu.result(); print(f"{l:28s} HOTA {o['HOTA']:.2f} AssA {o['AssA']:.2f} IDF1 {o['IDF1']:.2f} MOTA {o['MOTA']:.2f} IDSW {o['IDSW']}", flush=True)


def run_dirs(d):
    out = {"Base": P2 / "reported" / d / "Base", "Base_cam": P2 / "reported" / d / "Base_cam"}
    for r in ["raw", "gcn_S_s0", "gcn_S_s1", "gcn_S_s2", "bytetrack", "ocsort", "botsort", "strongsort", "deepocsort", "sort"] + VARIANTS:
        if (RESULTS / "main" / d / r / "raw").exists():
            out[r] = RESULTS / "main" / d / r
    return out


def _parts(a):
    from oracletrack.eval.mot_eval import evaluate
    d, name, path = a
    out = P2 / "reported" / "parts" / d / f"{name}.json"
    if not out.exists():
        m = evaluate(d, SPLITS[d][2], Path(path) / "raw", cores=1)
        write_json(out, dict(overall=m["overall"], hota_parts=m["hota_parts"]))
    return d, name


def pooled_hota(parts, names):
    tp = sum(np.array(parts[n]["HOTA_TP"]) for n in names); fn = sum(np.array(parts[n]["HOTA_FN"]) for n in names); fp = sum(np.array(parts[n]["HOTA_FP"]) for n in names)
    ass = sum(np.array(parts[n]["AssA"]) * np.array(parts[n]["HOTA_TP"]) for n in names) / np.maximum(tp, 1e-10)
    det = tp / np.maximum(tp + fn + fp, 1e-10)
    return 100 * float(np.mean(np.sqrt(det * ass)))


def stage_bootstrap(workers, n=10000):
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_parts, [(d, k, str(v)) for d in DS for k, v in run_dirs(d).items()]))
    pairs = [("Base", "bytetrack"), ("Base", "ocsort"), ("Base", "botsort_nocmc"), ("Base", "raw"), ("raw", "gcn_S_s0"), ("Base", "gcn_S_s0"),
             ("Base_cam", "Base"), ("Base_cam", "botsort"), ("Base_cam", "bytetrack_cmc")]
    res, rows = {}, []
    for d in DS:
        P = {k: J(P2 / "reported" / "parts" / d / f"{k}.json") for k in run_dirs(d)}
        es_all = list(P["Base"]["hota_parts"]); seqs = sorted({e.split("__")[0] for e in es_all})
        by_seq = {s: [e for e in es_all if e.split("__")[0] == s] for s in seqs}
        for k, v in P.items():
            chk = pooled_hota(v["hota_parts"], es_all)
            assert abs(chk - v["overall"]["HOTA"]) < 1e-6, (d, k, chk, v["overall"]["HOTA"])
            rows.append([d, k, round(v["overall"]["HOTA"], 2), round(v["overall"]["AssA"], 2), round(v["overall"]["DetA"], 2), round(v["overall"]["IDF1"], 2),
                         round(v["overall"]["MOTA"], 2), v["overall"]["IDSW"]])
        rng = np.random.default_rng(0)
        draws = [rng.choice(len(seqs), len(seqs)) for _ in range(n)]
        cache = {}
        def boot(k):
            if k not in cache:
                cache[k] = np.array([pooled_hota_multi(P[k]["hota_parts"], [by_seq[seqs[i]] for i in dr]) for dr in draws])
            return cache[k]
        for a, b in pairs:
            if a in P and b in P:
                diff = boot(a) - boot(b)
                res.setdefault(d, {})[f"{a} - {b}"] = dict(point=round(P[a]["overall"]["HOTA"] - P[b]["overall"]["HOTA"], 3), lo=round(float(np.percentile(diff, 2.5)), 3),
                                                           hi=round(float(np.percentile(diff, 97.5)), 3), n_sequences=len(seqs))
    write_json(P2 / "reported" / "bootstrap.json", res)
    with open(RESULTS / "tables" / "phase2_reported.csv", "w", newline="") as f:
        c = csv.writer(f); c.writerow(["dataset", "run", "HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW"]); c.writerows(rows)
    print(json.dumps(res, indent=1))


def pooled_hota_multi(parts, groups):
    """groups: list (with repetition) of lists of evaluated-sequence names."""
    tp = fn = fp = num = 0
    for g in groups:
        for e in g:
            t = np.array(parts[e]["HOTA_TP"]); tp = tp + t; fn = fn + np.array(parts[e]["HOTA_FN"]); fp = fp + np.array(parts[e]["HOTA_FP"])
            num = num + np.array(parts[e]["AssA"]) * t
    return 100 * float(np.mean(np.sqrt(tp / np.maximum(tp + fn + fp, 1e-10) * num / np.maximum(tp, 1e-10))))


if __name__ == "__main__":
    st = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 28
    if st == "run":
        stage_run(w)
    if st == "bootstrap":
        stage_bootstrap(w)
