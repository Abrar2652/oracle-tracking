"""Phase 3-5 pipeline for one dataset. Stages (run in order, each is resumable):

  train   stage-2 training of GCN variants P and S, three seeds      -> results/models/<dataset>/<variant>_s<seed>/
  tune    27-point grid per method on the validation split            -> results/tuning/<dataset>/<method>/
  main    every method on the reported split with its tuned settings  -> results/main/<dataset>/<run>/
  breakdown  size / occlusion / recovery analysis of the main runs    -> results/main/<dataset>/<run>/breakdown.json

Usage: python scripts/pipeline.py <dataset> --stages train tune main breakdown [--device cuda:0]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oracletrack.eval.experiment import RESULTS, best_params, run_many, tune  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

SPLITS = {"visdrone": ("train", "val", "test-dev"), "mot17": ("train_a", "tune", "val_half"), "mot20": ("train_a", "tune", "val_half"), "uavdt": ("train", "val", "test"),
          "dancetrack": (None, "val_tune", "val_report")}   # no training split: released detector, val set only
BASELINES = ["sort", "bytetrack", "ocsort", "botsort", "strongsort", "deepocsort"]
SEEDS = [0, 1, 2]
VARIANTS = ["P", "S"]


def model_path(dataset, variant, seed, name=None):
    return str(RESULTS / "models" / dataset / (name or f"{variant}_s{seed}") / "gcn.pt")


def _train(job):
    from oracletrack.train.stage2 import TrainCfg, train
    out = Path(job.pop("out"))
    if (out / "gcn.pt").exists():
        return str(out)
    train(TrainCfg(**job), out)
    return str(out)


def stage_train(dataset, tag, device, epochs):
    tr = SPLITS[dataset][0]
    jobs = [dict(out=str(Path(model_path(dataset, v, s)).parent), dataset=dataset, split=tr, tag=tag, variant=v, seed=s,
                 device=device, epochs=epochs) for v in VARIANTS for s in SEEDS]
    with ProcessPoolExecutor(3) as ex:
        for o in ex.map(_train, jobs):
            print("trained", o, flush=True)


def stage_tune(dataset, tag, workers, baselines=BASELINES):
    val = SPLITS[dataset][1]
    for v in VARIANTS:
        tune("gcn", dataset, val, tag, model=model_path(dataset, v, 0), name=f"gcn_{v}", workers=workers)
        # second row: track buffer chosen on validation (the published value 3 stays the default row)
        p = best_params(dataset, f"gcn_{v}")
        tune("gcn", dataset, val, tag, model=model_path(dataset, v, 0), name=f"gcn_{v}_buffer", workers=workers,
             grid=dict(buffer=[3, 10, 30]), fixed=p)
    tune("raw", dataset, val, tag, model=model_path(dataset, "S", 0), name="raw", workers=workers)
    tune("proj", dataset, val, tag, model=model_path(dataset, "S", 0), name="proj_S", workers=workers)
    for b in baselines:
        tune(b, dataset, val, tag, name=b, workers=workers)


def main_specs(dataset, tag, baselines=BASELINES):
    test = SPLITS[dataset][2]
    common = dict(dataset=dataset, split=test, tag=tag, keep_raw=True)
    specs = []
    for v in VARIANTS:
        for s in SEEDS:
            specs.append(dict(common, exp=f"main/{dataset}", run_id=f"gcn_{v}_s{s}", method="gcn", model=model_path(dataset, v, s),
                              params=best_params(dataset, f"gcn_{v}"), seed=s))
            specs.append(dict(common, exp=f"main/{dataset}", run_id=f"gcn_{v}_buffer_s{s}", method="gcn", model=model_path(dataset, v, s),
                              params=best_params(dataset, f"gcn_{v}_buffer"), seed=s))
            if v == "S":
                specs.append(dict(common, exp=f"main/{dataset}", run_id=f"proj_S_s{s}", method="proj", model=model_path(dataset, v, s),
                                  params=best_params(dataset, "proj_S"), seed=s))
    specs.append(dict(common, exp=f"main/{dataset}", run_id="raw", method="raw", model=model_path(dataset, "S", 0), params=best_params(dataset, "raw")))
    for b in baselines:
        specs.append(dict(common, exp=f"main/{dataset}", run_id=b, method=b, params=best_params(dataset, b)))
    return specs


def _breakdown(args):
    dataset, split, run = args
    from oracletrack.eval.breakdown import breakdown
    out = run / "breakdown.json"
    if not out.exists():
        write_json(out, breakdown(dataset, split, run / "raw"))
    return str(out)


def stage_breakdown(dataset, workers):
    runs = sorted(p.parent for p in (RESULTS / "main" / dataset).glob("*/metrics.json"))
    with ProcessPoolExecutor(workers) as ex:
        for o in ex.map(_breakdown, [(dataset, SPLITS[dataset][2], r) for r in runs]):
            print("breakdown", o, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("--stages", nargs="+", default=["train", "tune", "main", "breakdown"])
    ap.add_argument("--tag", default="yolo11s"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--baselines", nargs="+", default=BASELINES)
    a = ap.parse_args()
    if "train" in a.stages:
        stage_train(a.dataset, a.tag, a.device, a.epochs)
    if "tune" in a.stages:
        stage_tune(a.dataset, a.tag, a.workers, a.baselines)
    if "main" in a.stages:
        run_many(main_specs(a.dataset, a.tag, a.baselines), a.workers, label=f"main {a.dataset}")
    if "breakdown" in a.stages:
        stage_breakdown(a.dataset, a.workers)
