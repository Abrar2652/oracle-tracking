"""Cache detections of a published YOLOX detector (ByteTrack / OC-SORT release weights) in the same .npz format as
oracletrack.detector.cache, so that load_cache / iter_frames / the Phase 2 tracker read them unchanged.

The YOLOX code is the pinned copy of the repository that released the weights (third_party/ByteTrack or
third_party/OC_SORT, commits in third_party/*.commit); its model definition, exp file, preprocessing (`preproc`)
and `postprocess` are used as they are. Inference follows ByteTrack's tools/track.py / MOTEvaluator with
`--fp16 --fuse`: letterbox to exp.test_size (top-left placement, pad 114, BGR->RGB, ImageNet mean/std),
fp16 forward, postprocess(num_classes, exp.test_conf, exp.nmsthre) (class-agnostic per class id NMS on
obj*cls score, boxes with obj*cls >= test_conf kept), boxes divided by the letterbox ratio, not clipped
(BYTETracker.update does the same). Score = obj_conf * cls_conf.

No appearance feature is computed: `feat` is stored with width 0 (float16) so that the file has the same keys.

Usage: python -m oracletrack.detector.yolox_cache <dataset> <split...> --repo third_party/ByteTrack
         --exp third_party/ByteTrack/exps/example/mot/yolox_x_ablation.py --ckpt <weights.pth.tar> --tag yolox_x_ablation
Output: <processed>/<dataset>/cache/<tag>/<split>/<seq>.npz  (frame, box[xyxy], conf, cls[native id], feat[N,0])"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

from oracletrack.data.convert import SPECS, image_path, list_seqs, load_meta, proc_dir

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ValTransform arguments in the exp files


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class Frames(torch.utils.data.Dataset):
    def __init__(self, paths, size, preproc):
        self.paths, self.size, self.preproc = paths, size, preproc

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i])            # BGR, as MOTDataset.pull_item
        assert img is not None, self.paths[i]
        x, r = self.preproc(img, self.size, MEAN, STD)
        return torch.from_numpy(x), r, i


def build(repo, exp_file, ckpt, device, fp16=True, fuse=True):
    sys.path.insert(0, str(Path(repo).resolve()))
    from yolox.exp import get_exp
    from yolox.utils import fuse_model, postprocess
    from yolox.data.data_augment import preproc
    exp = get_exp(str(exp_file), None)
    model = exp.get_model()
    # weights_only=True: the release checkpoints hold only tensors and plain containers (model, optimizer, start_epoch)
    st = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(st["model"], strict=True)
    model = model.to(device).eval()
    if fuse:
        model = fuse_model(model)
    if fp16:
        model = model.half()
    return exp, model, postprocess, preproc


@torch.no_grad()
def cache_split(exp, model, postprocess, preproc, dataset, split, out_dir, device, fp16, batch, workers, seqs=None):
    native = np.array(list(SPECS[dataset]["det_classes"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = dict(frames=0, boxes=0, per_seq={}); t0 = time.time()
    for seq in (seqs or list_seqs(dataset, split)):
        meta = load_meta(dataset, split, seq)
        frames = np.arange(1, meta["n_frames"] + 1)
        ds = Frames([image_path(meta, int(f)) for f in frames], tuple(exp.test_size), preproc)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False)
        F, B, C, K = [], [], [], []
        for x, r, idx in dl:
            x = x.to(device)
            x = x.half() if fp16 else x.float()
            outs = postprocess(model(x), exp.num_classes, exp.test_conf, exp.nmsthre)
            for o, rr, i in zip(outs, r.numpy(), idx.numpy()):
                if o is None or len(o) == 0:
                    continue
                o = o.float().cpu().numpy()
                F.append(np.full(len(o), frames[i])); B.append(o[:, :4] / rr); C.append(o[:, 4] * o[:, 5])
                K.append(native[o[:, 6].astype(int)])
        cat = lambda L, d, s: np.concatenate(L).astype(d) if L else np.zeros(s, d)
        fr, bx, cf, kc = cat(F, np.int32, (0,)), cat(B, np.float32, (0, 4)), cat(C, np.float32, (0,)), cat(K, np.int16, (0,))
        np.savez(out_dir / f"{seq}.npz", frame=fr, box=bx, conf=cf, cls=kc, feat=np.zeros((len(fr), 0), np.float16),
                 n_frames=meta["n_frames"], width=meta["width"], height=meta["height"])
        stats["frames"] += len(frames); stats["boxes"] += len(fr)
        stats["per_seq"][seq] = dict(frames=int(len(frames)), boxes=int(len(fr)), boxes_ge_0_5=int((cf >= 0.5).sum()))
        print(dataset, split, seq, len(frames), "frames", len(fr), "boxes", flush=True)
    stats["seconds"] = time.time() - t0
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("splits", nargs="+")
    ap.add_argument("--repo", required=True); ap.add_argument("--exp", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-fp16", action="store_true"); ap.add_argument("--no-fuse", action="store_true")
    a = ap.parse_args()
    fp16, fuse = not a.no_fp16, not a.no_fuse
    exp, model, post, pre = build(a.repo, a.exp, a.ckpt, a.device, fp16, fuse)
    commit = subprocess.run(["git", "-C", a.repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ck_sha = sha256(a.ckpt)
    for split in a.splits:
        out = proc_dir(a.dataset) / "cache" / a.tag / split
        info = cache_split(exp, model, post, pre, a.dataset, split, out, a.device, fp16, a.batch, a.workers)
        info.update(ckpt=str(Path(a.ckpt).resolve()), ckpt_sha256=ck_sha, repo=str(Path(a.repo).resolve()), repo_commit=commit,
                    exp=str(Path(a.exp).resolve()), test_size=list(exp.test_size), test_conf=exp.test_conf, nmsthre=exp.nmsthre,
                    num_classes=exp.num_classes, depth=exp.depth, width_mult=exp.width, fp16=fp16, fuse=fuse, batch=a.batch,
                    mean=MEAN, std=STD, score="obj_conf*cls_conf", box_format="xyxy, divided by letterbox ratio, not clipped",
                    feat="none (width 0)", torch=torch.__version__)
        (out / "cache_info.json").write_text(json.dumps(info, indent=1))
        print(a.dataset, split, {k: info[k] for k in ("frames", "boxes", "seconds")}, flush=True)
