"""Stage 1: fine-tune YOLO11 with the Ultralytics default recipe.
Usage: python -m oracletrack.detector.train <dataset> --device 0 [--epochs 100] [--model yolo11s.pt] [--seed 0]"""
import argparse, json, time
from pathlib import Path
from ultralytics import YOLO
from oracletrack.data.convert import proc_dir
from oracletrack.utils import run_info

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("--device", default="0"); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--model", default="yolo11s.pt"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default=None); ap.add_argument("--data", default=None); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    name = a.name or f"{Path(a.model).stem}_s{a.seed}"
    out = ROOT / "results" / "detector" / a.dataset
    data = a.data or str(proc_dir(a.dataset) / "yolo" / "data.yaml")
    t0 = time.time()
    model = YOLO(a.model)
    model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, seed=a.seed,
                project=str(out), name=name, exist_ok=True, workers=a.workers, plots=True, verbose=False)
    info = run_info(vars(a)); info["train_seconds"] = time.time() - t0
    (out / name / "run_info.json").write_text(json.dumps(info, indent=1))
