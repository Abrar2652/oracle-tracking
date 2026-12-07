"""UAVDT (UAV-benchmark-M) converter. Confirmed against the official toolkit UAV-benchmark-MOTD_v1.0:
- *_gt.txt (MOT ground truth): frame,id,left,top,width,height,score,in-view,occlusion; single class (all vehicles);
  score 0 = ignored box (evaluateTracking.m: `gtdata(gtdata(:,7)==0,:) = []`).
- *_gt_whole.txt: same boxes with out-of-view, occlusion, category (1 car, 2 truck, 3 bus).
- *_gt_ignore.txt: ignore regions. evaluateTracking.m removes a result box only when it lies strictly inside an
  ignore region of the same frame.
- Split: the toolkit's attribute lists M_attr/train (30 sequences) and M_attr/test (20 sequences).
Our use: test is the reported split; 6 of the 30 training sequences (every fifth in sorted order) are held out as
`val` for tuning, the other 24 train the detector and the GCN.
gt.txt columns here: frame,id,x,y,w,h,flag,cls(=1 vehicle),vis(unused),occ(gt_whole occlusion code, 1 = none)."""
from pathlib import Path

import numpy as np
from PIL import Image

from oracletrack.data.convert import _write, list_seqs, proc_dir


def convert_uavdt(root: Path):
    raw = root / "UAVDT"
    gtd = raw / "UAV-benchmark-MOTD_v1.0" / "GT"
    names = lambda s: sorted(p.name.split("_")[0].strip() for p in (raw / "M_attr" / s).glob("*_attr.txt"))
    train_all, test = names("train"), names("test")
    assert len(train_all) == 30 and len(test) == 20, (len(train_all), len(test))
    val = train_all[4::5]
    splits = {"train": [s for s in train_all if s not in val], "val": val, "test": test}
    n_flag0 = 0
    for split, seqs in splits.items():
        for seq in seqs:
            a = np.loadtxt(gtd / f"{seq}_gt.txt", delimiter=",", ndmin=2)
            w = np.loadtxt(gtd / f"{seq}_gt_whole.txt", delimiter=",", ndmin=2)
            occ = {(int(r[0]), int(r[1])): int(r[7]) for r in w}
            o = np.array([occ.get((int(r[0]), int(r[1])), -1) for r in a])
            n_flag0 += int((a[:, 6] == 0).sum())
            gt = np.column_stack([a[:, :6], a[:, 6], np.ones(len(a)), np.ones(len(a)), o])
            ip = gtd / f"{seq}_gt_ignore.txt"
            ig = np.loadtxt(ip, delimiter=",", ndmin=2) if ip.exists() and ip.stat().st_size else np.zeros((0, 9))
            img_dir = raw / "UAV-benchmark-M" / seq
            imgs = sorted(img_dir.glob("img*.jpg"))
            W, H = Image.open(imgs[0]).size
            assert int(imgs[-1].stem[3:]) == len(imgs), (seq, imgs[-1], len(imgs))
            meta = dict(dataset="uavdt", split=split, seq=seq, img_dir=str(img_dir), img_fmt="img{:06d}.jpg", frame_offset=0,
                        width=W, height=H, fps=30, n_frames=len(imgs))
            _write(proc_dir("uavdt", split, root) / seq, gt, ig[:, [0, 2, 3, 4, 5]] if len(ig) else np.zeros((0, 5)), meta)
        print("uavdt", split, len(list_seqs("uavdt", split, root)), "sequences")
    print("uavdt ground-truth boxes with score 0:", n_flag0)
