# Published YOLOX detections (Phase 2, 2026-12-06)

Two detection caches built from public, released YOLOX-X weights, so that the parity tracker and the oracle study can be run on detections that are not ours. Only caches and data integration were produced; no tracker, oracle or evaluation was run on a reported split (MOT17 val_half, DanceTrack val_report). Code: `oracletrack/detector/yolox_cache.py` (inference), `scripts/phase2_yolox_check.py` (counts, detection check, smoke runs), DanceTrack conversion in `oracletrack/data/convert.py`.

## Weights and data

| File | Source | sha256 |
|---|---|---|
| `bytetrack_ablation.pth.tar` (793 MB) | ByteTrack README, "Ablation model": https://drive.google.com/file/d/1iqhM-6V_r1FpOlOzrdP_Ejshgk0DxOob | `26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a` |
| `ocsort_dance_model.pth.tar` (793 MB) | OC-SORT docs/MODEL_ZOO.md, DanceTrack rows, folder https://drive.google.com/drive/folders/1LnhZVJlpufUnWuObZASIN1KwfhuvT_a8, file https://drive.google.com/file/d/1Lox1HIT_HOOsPk6nKXuIwg46cap_S27t | `b8d1afba08f801f3fe2cb122faf3fc9af6c7856405a0da94cf91cdd5eb9b3321` |
| DanceTrack `val.zip` (4.2 GB) | DanceTrack README, HuggingFace: https://huggingface.co/datasets/noahcao/dancetrack/resolve/main/val.zip | `90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c` (equals the HuggingFace LFS oid) |

Files are under `datasets/downloads/` (`weights_bytetrack_ablation/`, `weights_ocsort_dance/`, `dancetrack/`); the sums are appended to `datasets/downloads/SHA256SUMS`, the URLs are in `datasets/downloads/SOURCES_phase2_yolox.txt`. DanceTrack val is extracted to `datasets/DanceTrack/val` (25 sequences, 25,508 frames).

## YOLOX code

The YOLOX package of the repository that released each weight file, used as is: `third_party/ByteTrack` at `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99` for the ablation model, `third_party/OC_SORT` at `8462e7e729a93ccd3bd995c0a79a890336cb3a0b` for the DanceTrack model (its `yolox/models` is byte-identical to ByteTrack's; its `preproc` is identical; its `postprocess` only adds a squeeze and a debugger hook on error). Neither package is pip-installed; `yolox_cache.py` puts the repository on `sys.path` and loads the exp file with `yolox.exp.get_exp`. The C++ extension in ByteTrack's `setup.py` (COCO evaluation) is not built and not needed.

Patches to the YOLOX source: none were needed under torch 2.6 / Python 3.12 (only harmless warnings: `torch.meshgrid` without `indexing`, whose default is the old behavior, and a non-leaf `.grad` access in `fuse_model`). Environment change: `loguru==0.7.3` installed into `.venv` (imported by `yolox.utils`; `thop` was already present as `ultralytics-thop`). Checkpoints are loaded with `torch.load(..., weights_only=True)` (both files hold only tensors and plain containers).

## Inference settings

As ByteTrack's `tools/track.py` with `-b 1 -d 1 --fp16 --fuse` (MOTEvaluator), batch 4 here:

| | MOT17, tag `yolox_x_ablation` | DanceTrack, tag `yolox_x_dance` |
|---|---|---|
| exp file | ByteTrack `exps/example/mot/yolox_x_ablation.py` | OC-SORT `exps/example/mot/yolox_dancetrack_val.py` (identical to `yolox_dancetrack_test.py` except the test annotation file) |
| model | YOLOX-X (depth 1.33, width 1.25), 1 class | same |
| test size | 800 x 1440 | 800 x 1440 |
| test_conf | 0.1 (on obj x cls score) | 0.1 |
| NMS IoU | 0.7 | 0.7 |
| precision | fp16, Conv+BN fused | same |

Preprocessing: `yolox.data.data_augment.preproc` (letterbox with top-left placement and pad 114, BGR to RGB, ImageNet mean/std). Postprocessing: `yolox.utils.postprocess`. Stored score = obj_conf x cls_conf; boxes = xyxy divided by the letterbox ratio and not clipped to the image (as `BYTETracker.update`); class = 1 (pedestrian, the repo's native id). All boxes with score >= 0.1 are kept. `feat` has width 0 (float16): no appearance feature is computed, and Base does not use one (`app="none"`). Cache layout and keys are those of `oracletrack/detector/cache.py`; each split directory has a `cache_info.json` with the settings, checkpoint sha256 and repository commit.

## Splits

MOT17: the repo's existing `tune` and `val_half` (same sequences and frames as the `yolo11s` caches; `oracletrack/data/convert.py:convert_mot17`).

DanceTrack: validation set only, `SPECS["dancetrack"]` (single class, `preproc=True`, which is TrackEval's MotChallenge2DBox default used by the official DanceTrack evaluation command; every gt row has flag 1, class 1, visibility 1, so it removes nothing), `SPLITS["dancetrack"] = (None, "val_tune", "val_report")` in `scripts/pipeline.py`. Rule: sort the 25 sequence names, indices 0, 2, 4, ... form `val_tune` (13), the rest `val_report` (12). Lists in `oracletrack/data/dancetrack_splits.json`. Ground truth handed in as tracker output on `val_tune` scores HOTA = MOTA = IDF1 = 100 (132,916 boxes, 152 identities).

## Caution: MOT17 `tune` is training data of the ByteTrack ablation detector

The ablation model was trained on CrowdHuman plus MOT17 `train_half` (`tools/mix_data_ablation.py` reads `mot/annotations/train_half.json`; `tools/convert_mot17_to_coco.py` defines train_half as 0-based frames [0, N//2]). The repo's `train_a` + `tune` are exactly those frames (`convert_mot17` uses the same half split), so every `tune` frame was seen by this detector in training. Its detection and tracking numbers on `tune` below are therefore optimistic and are not comparable with `val_half`, and thresholds tuned on `tune` with this detector are tuned on training images. The only MOT17 frames held out from this detector are `val_half`, the reported split. The DanceTrack model was trained on the DanceTrack train set (OC-SORT `docs/GET_STARTED.md`, the exp file's `train.json` under `dancetrack/`); validation sequences are not in its stated training data.

## Box counts (cache contents, no ground truth read)

| dataset / split | tag | sequences | frames | boxes (score >= 0.1 at fp16 threshold) | boxes >= 0.5 |
|---|---|---|---|---|---|
| MOT17 tune | yolo11s (existing, conf >= 0.05) | 7 | 537 | 21,346 | 10,301 |
| MOT17 tune | yolox_x_ablation | 7 | 537 | 15,034 | 11,947 |
| MOT17 val_half | yolo11s (existing, conf >= 0.05) | 7 | 2,652 | 86,836 | 41,542 |
| MOT17 val_half | yolox_x_ablation | 7 | 2,652 | 61,417 | 48,288 |
| DanceTrack val_tune | yolox_x_dance | 13 | 14,554 | 143,279 | 128,258 |
| DanceTrack val_report | yolox_x_dance | 12 | 10,954 | 94,878 | 88,840 |

The threshold 0.1 is applied by `postprocess` to the fp16 score; recomputed in float32 a few stored scores fall just under 0.1 (11 boxes in MOT17 val_half, 6 in DanceTrack val_tune, 4 in val_report, 0 in MOT17 tune). The tracker's `det_low = 0.1` drops them.

## Detection check on tuning splits only

`scripts/phase2_yolox_check.py det`: IoU 0.5, greedy by score, against the repo's cleaned ground truth (`oracletrack.eval.det_eval.score`; MOT17: class 1 with flag 1, so boxes on distractor classes count as false positives). Files `results/phase2/smoke_yolox/det_mot17.json`, `det_dancetrack.json`.

| split | tag | score >= | precision | recall | AP50 |
|---|---|---|---|---|---|
| MOT17 tune | yolo11s | 0.1 | 58.02 | 84.11 | 79.05 |
| MOT17 tune | yolo11s | 0.5 | 86.93 | 71.20 | 69.28 |
| MOT17 tune | yolo11s | 0.6 | 91.61 | 66.96 | 65.49 |
| MOT17 tune | yolox_x_ablation (training frames) | 0.1 | 80.88 | 96.68 | 96.18 |
| MOT17 tune | yolox_x_ablation (training frames) | 0.5 | 97.12 | 92.26 | 92.10 |
| MOT17 tune | yolox_x_ablation (training frames) | 0.6 | 98.06 | 90.52 | 90.41 |
| DanceTrack val_tune | yolox_x_dance | 0.1 | 88.53 | 95.42 | 94.85 |
| DanceTrack val_tune | yolox_x_dance | 0.5 | 95.96 | 92.60 | 92.21 |
| DanceTrack val_tune | yolox_x_dance | 0.6 | 96.97 | 91.37 | 91.02 |

## Plumbing check: one Base run per tuning split

`scripts/phase2_yolox_check.py smoke`, `oracletrack.tracker.run2.run_one`, outputs in `results/phase2/smoke_yolox/<dataset>/base_<tag>/`. Configuration: Base's components (Kalman, second pass, `app="none"`, confirmation, duplicate removal, cost-limited solver) with the `BaseCfg` default thresholds (det_high 0.5, det_low 0.1, match 0.8, buffer 30), not tuned. Note that the `BaseCfg` dataclass itself defaults to `app="ema"`; Base as selected in Step 2 uses `app="none"`, which is what was run.

| split | tag | HOTA | DetA | AssA | IDF1 | MOTA | IDSW |
|---|---|---|---|---|---|---|---|
| MOT17 tune | yolox_x_ablation (training frames) | 80.17 | 78.46 | 82.66 | 92.14 | 89.69 | 55 |
| MOT17 tune | yolo11s, same configuration (stored run `results/phase2/base/mot17/base__g13`) | 61.90 | 55.37 | 70.98 | | | |
| DanceTrack val_tune | yolox_x_dance | 47.52 | 76.98 | 29.49 | 46.32 | 87.70 | 1,526 |
