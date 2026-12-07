"""Choose the number of stage-2 epochs on the validation split (default tracker settings, seed 0).
Usage: python scripts/select_epochs.py <dataset> --epochs 5 20 60 --device cuda:0
Output: results/epoch_selection/<dataset>/<variant>_e<epochs>/metrics.json and summary.json"""
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS, _train  # noqa: E402
from oracletrack.eval.experiment import RESULTS, run_many  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("--epochs", nargs="+", type=int, default=[5, 20, 60]); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="yolo11s"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tr, val, _ = SPLITS[a.dataset]
    mdir = lambda v, e: RESULTS / "models" / a.dataset / "epochs" / f"{v}_e{e}"
    jobs = [dict(out=str(mdir(v, e)), dataset=a.dataset, split=tr, tag=a.tag, variant=v, seed=0, device=a.device, epochs=e) for v in "SP" for e in a.epochs]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(_train, jobs))
    specs = [dict(exp=f"epoch_selection/{a.dataset}", run_id=f"{v}_e{e}", method="gcn", dataset=a.dataset, split=val, tag=a.tag,
                  model=str(mdir(v, e) / "gcn.pt"), params={}, keep_raw=False) for v in "SP" for e in a.epochs]
    specs.append(dict(exp=f"epoch_selection/{a.dataset}", run_id="raw", method="raw", dataset=a.dataset, split=val, tag=a.tag,
                      model=str(mdir("S", a.epochs[0]) / "gcn.pt"), params={}, keep_raw=False))
    r = run_many(specs, a.workers + 1, label="epochs")
    summ = {k: {m: r[k]["overall"][m] for m in ["HOTA", "AssA", "DetA", "IDF1", "IDSW"]} for k in sorted(r)}
    write_json(RESULTS / "epoch_selection" / a.dataset / "summary.json", summ)
    for k, v in summ.items():
        print(k, {m: round(x, 2) for m, x in v.items()})
