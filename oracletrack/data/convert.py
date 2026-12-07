"""Dataset converters.

Every dataset is converted to one internal layout,
  <processed>/<dataset>/<split>/<seq>/gt.txt       frame,id,x,y,w,h,flag,cls,vis,occ   (frames start at 1)
  <processed>/<dataset>/<split>/<seq>/ignore.txt   frame,x,y,w,h                       (ignore regions)
  <processed>/<dataset>/<split>/<seq>/meta.json    image location, size, fps, length
from which the TrackEval (MOTChallenge) layout and the Ultralytics YOLO layout are both generated.
See oracletrack/data/README.md for what was confirmed against each official toolkit.

Usage: python -m oracletrack.data.convert <dataset> [--root DATA_ROOT]
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

DATA_ROOT = Path(os.environ.get("OT_DATA", Path(__file__).resolve().parents[2] / "data"))

# cls ids in gt.txt are the dataset's native ids; `track_classes` are the evaluated ones (native id -> name),
# `det_classes` are the classes the detector is trained on (native id -> name), in YOLO index order.
SPECS = {
    "visdrone": dict(
        splits=["train", "val", "test-dev"],
        det_classes={1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van", 6: "truck", 7: "tricycle",
                     8: "awning-tricycle", 9: "bus", 10: "motor"},
        track_classes={1: "pedestrian", 4: "car", 5: "van", 6: "truck", 9: "bus"},
        ignore_classes=[0, 11], preproc=False, benchmark="VisDrone"),
    "mot17": dict(
        splits=["train_a", "tune", "val_half"],
        det_classes={1: "pedestrian"}, track_classes={1: "pedestrian"},
        ignore_classes=[], preproc=True, benchmark="MOT17"),
    "mot20": dict(
        splits=["train_a", "tune", "val_half"],
        det_classes={1: "pedestrian"}, track_classes={1: "pedestrian"},
        ignore_classes=[], preproc=True, benchmark="MOT20"),
    "uavdt": dict(
        splits=["train", "val", "test"],
        det_classes={1: "vehicle"}, track_classes={1: "vehicle"},
        ignore_classes=[], preproc=False, benchmark="UAVDT", ignore_rule="contained"),
    # DanceTrack validation set only (public ground truth), split into val_tune / val_report by
    # oracletrack/data/dancetrack_splits.json. preproc=True = TrackEval's MotChallenge2DBox default, which the
    # official DanceTrack evaluation command uses (it does not pass --DO_PREPROC); all gt rows are flag 1,
    # class 1, visibility 1, so it removes nothing.
    "dancetrack": dict(
        splits=["val_tune", "val_report"],
        det_classes={1: "pedestrian"}, track_classes={1: "pedestrian"},
        ignore_classes=[], preproc=True, benchmark="DanceTrack"),
}


def proc_dir(dataset, split=None, root=None) -> Path:
    p = Path(root or DATA_ROOT) / "processed" / dataset
    return p / split if split else p


def list_seqs(dataset, split, root=None):
    return sorted(p.name for p in proc_dir(dataset, split, root).iterdir() if (p / "meta.json").exists())


def load_meta(dataset, split, seq, root=None):
    return json.loads((proc_dir(dataset, split, root) / seq / "meta.json").read_text())


def load_gt(dataset, split, seq, root=None) -> np.ndarray:
    p = proc_dir(dataset, split, root) / seq / "gt.txt"
    a = np.loadtxt(p, delimiter=",", ndmin=2) if p.stat().st_size else np.zeros((0, 10))
    return a


def load_ignore(dataset, split, seq, root=None) -> np.ndarray:
    p = proc_dir(dataset, split, root) / seq / "ignore.txt"
    return np.loadtxt(p, delimiter=",", ndmin=2) if p.exists() and p.stat().st_size else np.zeros((0, 5))


def image_path(meta, frame: int) -> str:
    return os.path.join(meta["img_dir"], meta["img_fmt"].format(frame + meta["frame_offset"]))


def _write(out: Path, gt: np.ndarray, ign: np.ndarray, meta: dict):
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "gt.txt", gt, fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.5f", "%d"], delimiter=",")
    np.savetxt(out / "ignore.txt", ign, fmt=["%d", "%.2f", "%.2f", "%.2f", "%.2f"], delimiter=",")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


# ----------------------------------------------------------------------------- VisDrone2019-MOT
def convert_visdrone(root: Path):
    """Annotation columns (official toolkit README):
    frame,target_id,left,top,width,height,score,category,truncation,occlusion.
    category 0 = ignored region, 11 = others; both act as ignore regions in the toolkit (eval/dropObjects.m)."""
    raw = root / "VisDrone2019-MOT"
    for split in SPECS["visdrone"]["splits"]:
        base = raw / f"VisDrone2019-MOT-{split}"
        if not base.exists():
            print("visdrone", split, "not downloaded yet, skipped"); continue
        for ann in sorted((base / "annotations").glob("*.txt")):
            seq = ann.stem
            a = np.loadtxt(ann, delimiter=",", ndmin=2)
            img_dir = base / "sequences" / seq
            imgs = sorted(img_dir.glob("*.jpg"))
            W, H = Image.open(imgs[0]).size
            is_ign = np.isin(a[:, 7], SPECS["visdrone"]["ignore_classes"])
            o = a[~is_ign]
            gt = np.column_stack([o[:, 0], o[:, 1], o[:, 2:6], o[:, 6], o[:, 7], 1 - o[:, 9] / 2.0, o[:, 9]])
            ign = a[is_ign][:, [0, 2, 3, 4, 5]]
            meta = dict(dataset="visdrone", split=split, seq=seq, img_dir=str(img_dir), img_fmt="{:07d}.jpg", frame_offset=0,
                        width=W, height=H, fps=30, n_frames=len(imgs), first_image=int(imgs[0].stem))
            assert int(imgs[0].stem) == 1 and int(imgs[-1].stem) == len(imgs), (seq, imgs[0], imgs[-1], len(imgs))
            _write(proc_dir("visdrone", split, root) / seq, gt, ign, meta)
        print("visdrone", split, len(list_seqs("visdrone", split, root)), "sequences")


# ----------------------------------------------------------------------------- MOT17 half split
def convert_mot17(root: Path, dataset: str = "mot17"):
    """Half split as in the ByteTrack code base (tools/convert_mot17_to_coco.py): for a training sequence with N
    images, train_half = images [0, N//2], val_half = images [N//2+1, N-1] (0-based). FRCNN copies only
    (the three detector copies of a sequence share images and ground truth). Native gt columns are kept:
    frame,id,x,y,w,h,flag,class,visibility. Frames of each split are renumbered from 1.
    val_half is the reported split and is never used for tuning, so train_half is divided again:
    train_a = its first 80% of frames (detector and GCN training), tune = its last 20% (hyperparameter tuning)."""
    name = dataset.upper()
    raw = root / name / name / "train"
    for seqdir in sorted(raw.glob("MOT17-*-FRCNN" if dataset == "mot17" else "MOT20-*")):
        cp = configparser.ConfigParser(); cp.read(seqdir / "seqinfo.ini")
        s = cp["Sequence"]; N = int(s["seqLength"])
        a = np.loadtxt(seqdir / "gt" / "gt.txt", delimiter=",", ndmin=2)
        nh = N // 2 + 1; na = int(0.8 * nh)
        halves = {"train_a": (1, na), "tune": (na + 1, nh), "val_half": (nh + 1, N)}   # 1-based inclusive frame ranges
        for split, (lo, hi) in halves.items():
            o = a[(a[:, 0] >= lo) & (a[:, 0] <= hi)].copy()
            o[:, 0] -= lo - 1
            gt = np.column_stack([o[:, :9], np.full(len(o), -1)])
            seq = seqdir.name.replace("-FRCNN", "")
            meta = dict(dataset=dataset, split=split, seq=seq, img_dir=str(seqdir / "img1"), img_fmt="{:06d}.jpg",
                        frame_offset=lo - 1, width=int(s["imWidth"]), height=int(s["imHeight"]), fps=int(s["frameRate"]),
                        n_frames=hi - lo + 1)
            _write(proc_dir(dataset, split, root) / seq, gt, np.zeros((0, 5)), meta)
    for split in SPECS[dataset]["splits"]:
        print(dataset, split, len(list_seqs(dataset, split, root)), "sequences")


# ----------------------------------------------------------------------------- DanceTrack (validation set)
DANCETRACK_SPLITS = Path(__file__).with_name("dancetrack_splits.json")


def dancetrack_splits(root: Path) -> dict:
    """Deterministic split of the 25 validation sequences: sorted names, indices 0, 2, 4, ... -> val_tune (13),
    1, 3, 5, ... -> val_report (12). Written once to dancetrack_splits.json and read from there afterwards."""
    if DANCETRACK_SPLITS.exists():
        return json.loads(DANCETRACK_SPLITS.read_text())
    seqs = sorted(p.name for p in (root / "DanceTrack" / "val").iterdir() if (p / "seqinfo.ini").exists())
    assert len(seqs) == 25, len(seqs)
    d = dict(source="DanceTrack val (HuggingFace noahcao/dancetrack val.zip), 25 sequences sorted by name",
             rule="val_tune = sorted[0::2], val_report = sorted[1::2]", val_tune=seqs[0::2], val_report=seqs[1::2])
    DANCETRACK_SPLITS.write_text(json.dumps(d, indent=1) + "\n")
    return d


def convert_dancetrack(root: Path):
    """DanceTrack gt.txt is MOTChallenge format: frame,id,x,y,w,h,1,1,1 (frames from 1, images img1/%08d.jpg).
    Rows are kept as they are; a tenth column (-1) is added as for MOT17."""
    sp = dancetrack_splits(root)
    raw = root / "DanceTrack" / "val"
    for split in SPECS["dancetrack"]["splits"]:
        for seq in sp[split]:
            seqdir = raw / seq
            cp = configparser.ConfigParser(); cp.read(seqdir / "seqinfo.ini")
            s = cp["Sequence"]; N = int(s["seqLength"])
            imgs = sorted((seqdir / "img1").glob("*.jpg"))
            assert len(imgs) == N and int(imgs[0].stem) == 1 and int(imgs[-1].stem) == N, (seq, len(imgs), N)
            a = np.loadtxt(seqdir / "gt" / "gt.txt", delimiter=",", ndmin=2)
            assert a[:, 0].min() >= 1 and a[:, 0].max() <= N
            gt = np.column_stack([a[:, :9], np.full(len(a), -1)])
            meta = dict(dataset="dancetrack", split=split, seq=seq, img_dir=str(seqdir / "img1"), img_fmt="{:08d}.jpg",
                        frame_offset=0, width=int(s["imWidth"]), height=int(s["imHeight"]), fps=int(s["frameRate"]), n_frames=N)
            _write(proc_dir("dancetrack", split, root) / seq, gt, np.zeros((0, 5)), meta)
        print("dancetrack", split, len(list_seqs("dancetrack", split, root)), "sequences")


# ----------------------------------------------------------------------------- YOLO layout
def export_yolo(dataset: str, root: Path, stride: dict | None = None):
    """Ultralytics layout: <processed>/<dataset>/yolo/{images,labels}/<split>/<seq>__<frame>.{jpg->symlink,txt}
    plus <split>.txt image lists and data.yaml. `stride` subsamples frames per split (video frames are redundant)."""
    spec = SPECS[dataset]
    out = proc_dir(dataset, None, root) / "yolo"
    cls_index = {c: i for i, c in enumerate(spec["det_classes"])}
    stride = stride or {}
    for split in spec["splits"]:
        if not proc_dir(dataset, split, root).exists():
            continue
        (out / "images" / split).mkdir(parents=True, exist_ok=True); (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        listing = []
        for seq in list_seqs(dataset, split, root):
            meta = load_meta(dataset, split, seq, root); gt = load_gt(dataset, split, seq, root)
            W, H = meta["width"], meta["height"]
            if spec["preproc"]:         # MOT17/MOT20 positives: pedestrians (class 1) flagged for evaluation
                gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1)]
            else:
                gt = gt[gt[:, 6] != 0]
            gt = gt[np.isin(gt[:, 7], list(cls_index))]
            by_frame = {}
            for row in gt:
                by_frame.setdefault(int(row[0]), []).append(row)
            for f in range(1, meta["n_frames"] + 1):
                stem = f"{seq}__{f:06d}"
                link = out / "images" / split / f"{stem}.jpg"
                if not link.exists():
                    link.symlink_to(image_path(meta, f))
                lines = []
                for r in by_frame.get(f, []):
                    x1, y1 = max(r[2], 0), max(r[3], 0); x2, y2 = min(r[2] + r[4], W), min(r[3] + r[5], H)
                    if x2 - x1 < 1 or y2 - y1 < 1:
                        continue
                    lines.append(f"{cls_index[int(r[7])]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                if (f - 1) % stride.get(split, 1) == 0:
                    listing.append(str(link))
        (out / f"{split}.txt").write_text("\n".join(listing) + "\n")
        print(dataset, split, "yolo images listed:", len(listing))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(spec["det_classes"].values()))
    sp = spec["splits"]
    (out / "data.yaml").write_text(f"path: {out}\ntrain: {sp[0]}.txt\nval: {sp[1]}.txt\nnames:\n{names}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("--root", default=str(DATA_ROOT))
    ap.add_argument("--train-stride", type=int, default=1); ap.add_argument("--val-stride", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root)
    if a.dataset == "visdrone":
        convert_visdrone(root)
    elif a.dataset in ("mot17", "mot20"):
        convert_mot17(root, a.dataset)
    elif a.dataset == "dancetrack":
        convert_dancetrack(root)       # no detector training on DanceTrack here, so no YOLO layout
        raise SystemExit(0)
    else:
        __import__("oracletrack.data.uavdt", fromlist=["convert_uavdt"]).convert_uavdt(root)
    sp = SPECS[a.dataset]["splits"]
    export_yolo(a.dataset, root, {sp[0]: a.train_stride, sp[1]: a.val_stride})
