import pathlib, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]

def test_imports():
    import torch, torchvision, ultralytics, scipy, lap, motmetrics, pycocotools, pytorch_grad_cam, quantus, trackeval, boxmot  # noqa

def test_gpu_visible():
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 1

def test_trackeval_example():
    te = ROOT / "third_party" / "TrackEval"
    out = subprocess.run([sys.executable, str(te / "scripts" / "run_mot_challenge.py"), "--BENCHMARK", "MOT17",
                          "--SPLIT_TO_EVAL", "train", "--TRACKERS_TO_EVAL", "MPNTrack", "--METRICS", "HOTA", "CLEAR",
                          "Identity", "--USE_PARALLEL", "True", "--NUM_PARALLEL_CORES", "8", "--PRINT_CONFIG", "False",
                          "--PLOT_CURVES", "False", "--OUTPUT_SUMMARY", "False", "--OUTPUT_DETAILED", "False"],
                         capture_output=True, text=True, cwd=te)
    assert out.returncode == 0, out.stderr[-2000:]
    line = [l for l in out.stdout.splitlines() if l.startswith("COMBINED")][0]
    hota = float(line.split()[1])   # runs end to end on the bundled MPNTrack example; exactness is checked
    assert 0 < hota < 100, line     # separately by the ground-truth-as-tracker test on every dataset
