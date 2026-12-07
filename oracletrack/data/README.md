# Data: what was confirmed, and where

All converters write one internal layout (`oracletrack/data/convert.py` docstring); the TrackEval (MOTChallenge) layout and the Ultralytics YOLO layout are generated from it.

## Sources actually used

| Dataset | Source | Note |
|---|---|---|
| MOT17, MOT20 | `https://motchallenge.net/data/MOT17.zip`, `MOT20.zip` (official) | CC BY-NC-SA 3.0 |
| VisDrone2019-MOT | Hugging Face mirror `vanthanh/VisDrone2019-MOT` (unofficial copy of the three official zips) | The official Google Drive links in the `VisDrone/VisDrone-Dataset` README returned "Too many users have viewed or downloaded this file recently" on 2026-11-22. Archive sizes match the README (7.53 / 1.48 / 2.14 GB). Academic use only |
| UAVDT (UAV-benchmark-M + MOTD toolkit v1.0) | Hugging Face mirror `vanthanh/UAVDT-Benchmark-M` (unofficial) | The Google Drive file ids tried for the official copy could not be retrieved. Academic use only |

SHA-256 of every archive is in `SHA256SUMS` next to this file (check a fresh download with `sha256sum -c`).

## MOT17

- Annotation columns (MOTChallenge): `frame, id, left, top, width, height, flag, class, visibility`. Confirmed against TrackEval's `MotChallenge2DBox` loader.
- Evaluated class: pedestrian (1). TrackEval preprocessing is on: tracker boxes matched to distractor classes (person on vehicle 2, static person 7, distractor 8, reflection 12) are removed, ground truth with flag 0 is removed.
- Half split: ByteTrack `tools/convert_mot17_to_coco.py`. For N images, train-half is images `[0, N//2]` and val-half is `[N//2+1, N-1]` (0-based); FRCNN copies only (the three detector copies share images and ground truth).
- Our use: val-half is the reported split. train-half is divided into `train_a` (first 80% of its frames: detector and GCN training) and `tune` (last 20%: hyperparameter tuning).
- Ground-truth-as-tracker check: HOTA = MOTA = IDF1 = 100 on `train_a` (45,830 boxes, 324 ids), `tune` (12,577 boxes, 191 ids), `val_half` (53,890 boxes, 339 ids).
- Detector labels: pedestrians (class 1) with flag 1.

## MOT20

- Source: `https://motchallenge.net/data/MOT20.zip` (official). Same annotation columns, preprocessing and half split as MOT17 (four training sequences; TrackEval benchmark `MOT20`).
- Splits: `train_a` 3,573 frames, `tune` 895, `val_half` 4,463 (reported).
- Ground-truth-as-tracker check: HOTA = MOTA = IDF1 = 100 on `train_a` (410,937 boxes, 1,029 ids), `tune` (108,540 boxes, 591 ids), `val_half` (615,137 boxes, 1,418 ids).
- The four sequences are long takes from fixed cameras, so the tuning and reported frames show largely the same people and scene as the training frames; detector scores on this split are high for that reason.

## VisDrone2019-MOT

Confirmed against the official toolkit (`VisDrone/VisDrone2018-MOT-toolkit`):

- Annotation columns (toolkit README): `frame, target_id, left, top, width, height, score, category, truncation, occlusion`. Occlusion: 0 none, 1 partial (1 to 50%), 2 heavy (50 to 100%).
- Categories: 0 ignored region, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van, 6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others.
- Evaluated classes (`evalMOT.m`, `evalClassSet`): car, bus, truck, pedestrian, van.
- Ignore regions (`eval/dropObjects.m`): categories 0 and 11 are ignore regions; any ground-truth or result box with at least 50% of its area inside ignore regions is dropped before matching.
- Class handling (`eval/classEval.m`, `evaluateTrackB.m`): each class is matched separately at IoU 0.5; a (sequence, class) pair is evaluated only when the ground truth has that class in the sequence; the overall score pools all pairs.
- Our evaluation: every (sequence, class) pair is given to TrackEval as one sequence, pooled with TrackEval's sequence combination (headline); the class-averaged score is reported as well.
- Detector labels: all ten object categories, so that "people", "motor" etc. are learned as separate classes and not confused with the five tracked ones. Tracking uses only the five evaluated classes.
- Splits: train (detector and GCN training), val (tuning and ablations), test-dev (reported).

## UAVDT

Confirmed against the official toolkit shipped in the archive (`UAV-benchmark-MOTD_v1.0`, its `README.md` and `evaluateTracking.m`):

- `GT/<seq>_gt.txt` columns: `frame, target_id, left, top, width, height, score, in-view, occlusion`. A box with score 0 is removed before evaluation (`gtdata(gtdata(:,7)==0,:) = []`); the archive contains none.
- `GT/<seq>_gt_whole.txt` columns: `frame, target_id, left, top, width, height, out-of-view, occlusion, category`. Occlusion codes: 1 no-occ, 2 large-occ, 3 medium-occ, 4 small-occ (715,470 / 9,296 / 10,025 / 64,004 boxes). Categories: 1 car, 2 truck, 3 bus.
- Tracking is evaluated as one class ("vehicle"); the three categories are merged, as the toolkit does.
- Ignore regions (`GT/<seq>_gt_ignore.txt`): the toolkit removes a result box only when it lies strictly inside an ignore region of the same frame. It does not remove ground-truth boxes inside ignore regions, so every tracker is charged a miss for them (0.16% of boxes; the ground truth scored against itself gave 99.9). Here the same rule is applied to the ground truth as well, after which the ground truth scores 100.
- Split: the toolkit's attribute lists, `M_attr/train` (30 sequences) and `M_attr/test` (20 sequences). test is the reported split. Six training sequences (every fifth in sorted order) are held out as `val` for tuning; the other 24 train the detector and the GCN.
- Sizes: train 24 sequences / 19,567 frames, val 6 / 4,576, test 20 / 16,592. The detector is trained on every third training frame (6,531 images).
- Occlusion bins of the breakdown: none = code 1, partial = codes 3 and 4, heavy = code 2.
- Ground-truth-as-tracker check: HOTA = MOTA = IDF1 = 100 on all three splits.


## DanceTrack (validation set only)

- Source: `val.zip` from the HuggingFace dataset `noahcao/dancetrack` linked in the official DanceTrack README (sha256 in `SHA256SUMS` next to this file), extracted to `datasets/DanceTrack/val`: 25 sequences, 25,508 frames (19 at 1920 x 1080, 5 at 1280 x 720, 1 at 1440 x 1080 per `seqinfo.ini`), images `img1/%08d.jpg` from 1.
- `gt/gt.txt` is MOTChallenge format `frame,id,x,y,w,h,1,1,1`; all 225,148 rows have flag 1, class 1, visibility 1. Identities start at 0. Rows are copied unchanged (plus a tenth column -1, as for MOT17).
- Evaluation: TrackEval MotChallenge2DBox with preprocessing on (its default, which the official DanceTrack command uses); with these flags it removes nothing.
- Splits: no training split (the released OC-SORT detector is used). Sorted sequence names, indices 0, 2, 4, ... = `val_tune` (13 sequences, 14,554 frames), the others = `val_report` (12 sequences, 10,954 frames), in `oracletrack/data/dancetrack_splits.json`. `val_report` is the reported split.
- Ground truth as tracker output on `val_tune`: HOTA = MOTA = IDF1 = 100.
- Detections: see `oracletrack/detector/YOLOX_CACHES.md`.
