"""Run bookkeeping shared by all scripts."""
import json, platform, socket, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_commit():
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def hardware():
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return dict(host_class="shared 8x RTX A5000 node", gpu=gpu, cpu=platform.processor() or platform.machine(),
                torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version())


def run_info(config: dict, seed=None):
    return dict(config=config, seed=seed if seed is not None else config.get("seed"), git_commit=git_commit(),
                hardware=hardware(), time=time.strftime("%Y-%m-%d %H:%M:%S"))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))
