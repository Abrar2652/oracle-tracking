"""Run the fine-tuned detector over every frame of a split and cache boxes, scores, classes and appearance
features. Appearance feature: RoIAlign (4x4) on the neck's P3 output for each box, global average pooled.
For YOLO11s the P3 map has 128 channels; the original paper's 256-d feature f is the trainable linear projection
of this vector (oracletrack.graph.model.GCN.proj).

Usage: python -m oracletrack.detector.cache <dataset> <split> --weights best.pt --device 0
Output: <processed>/<dataset>/cache/<tag>/<split>/<seq>.npz  (frame, box[xyxy], conf, cls[native id], feat)"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torchvision.ops import roi_align
from ultralytics import YOLO
from oracletrack.data.convert import SPECS, image_path, list_seqs, load_meta, proc_dir


class FeatureDetector:
    def __init__(self, weights, device="0", imgsz=640, conf=0.05, iou=0.7, max_det=1000):
        self.model = YOLO(weights)
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, device=device, verbose=False)
        det = self.model.model.model[-1]
        self.p3_index = det.f[0]
        self.stride = float(det.stride[0])
        self._feat = None
        self.model.model.model[self.p3_index].register_forward_hook(lambda m, i, o: setattr(self, "_feat", o))

    @torch.no_grad()
    def __call__(self, images):
        """images: list of paths or BGR arrays of identical size. Returns per image (box xyxy, conf, cls index, feat)."""
        res = self.model.predict(images, **self.kw)
        fm = self._feat.float()
        Hin, Win = fm.shape[2] * self.stride, fm.shape[3] * self.stride
        out = []
        for b, r in enumerate(res):
            h0, w0 = r.orig_shape
            g = min(Hin / h0, Win / w0)
            px, py = (Win - round(w0 * g)) / 2, (Hin - round(h0 * g)) / 2
            box = r.boxes.xyxy.float()
            if len(box):
                bi = box * g + torch.tensor([px, py, px, py], device=box.device)
                f = roi_align(fm[b:b + 1], [bi], output_size=(4, 4), spatial_scale=1.0 / self.stride, sampling_ratio=2, aligned=True).mean((2, 3))
            else:
                f = torch.zeros((0, fm.shape[1]), device=fm.device)
            out.append((box.cpu().numpy(), r.boxes.conf.float().cpu().numpy(), r.boxes.cls.int().cpu().numpy(), f.cpu().numpy()))
        return out


def cache_split(det: FeatureDetector, dataset, split, out_dir: Path, batch=16, seqs=None):
    native = np.array(list(SPECS[dataset]["det_classes"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames = 0; t0 = time.time()
    for seq in (seqs or list_seqs(dataset, split)):
        meta = load_meta(dataset, split, seq)
        F, B, C, K, E = [], [], [], [], []
        frames = list(range(1, meta["n_frames"] + 1))
        for i in range(0, len(frames), batch):
            fr = frames[i:i + batch]
            for f, (box, conf, cls, feat) in zip(fr, det([image_path(meta, f) for f in fr])):
                F.append(np.full(len(box), f)); B.append(box); C.append(conf); K.append(native[cls]); E.append(feat.astype(np.float16))
        np.savez(out_dir / f"{seq}.npz", frame=np.concatenate(F).astype(np.int32), box=np.concatenate(B).astype(np.float32),
                 conf=np.concatenate(C).astype(np.float32), cls=np.concatenate(K).astype(np.int16), feat=np.concatenate(E),
                 n_frames=meta["n_frames"], width=meta["width"], height=meta["height"])
        n_frames += len(frames)
    return dict(frames=n_frames, seconds=time.time() - t0)


def load_cache(dataset, split, seq, tag="yolo11s"):
    z = np.load(proc_dir(dataset) / "cache" / tag / split / f"{seq}.npz")
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("splits", nargs="+"); ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="0"); ap.add_argument("--tag", default="yolo11s"); ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    det = FeatureDetector(a.weights, a.device, imgsz=a.imgsz, conf=a.conf)
    for split in a.splits:
        out = proc_dir(a.dataset) / "cache" / a.tag / split
        info = cache_split(det, a.dataset, split, out)
        info.update(weights=str(a.weights), conf=a.conf, imgsz=a.imgsz, p3_layer=int(det.p3_index))
        (out / "cache_info.json").write_text(json.dumps(info, indent=1))
        print(a.dataset, split, info)
