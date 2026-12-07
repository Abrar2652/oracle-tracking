# Where Does an Online Tracker Lose Identity? Code and stored results

Anonymous release for double-blind review. It contains the parity tracker (Base), every oracle switch, the rebuilt feature-averaging graph tracker (GCN-Track) with its no-graph control, the baseline wrappers, the pre-registration with its three addenda, the reported-split access log, the trained weights, and the stored metrics behind every table and figure.

## Layout

- `oracletrack/tracker/base2.py`: Base and the oracle switches (`cam`, `pos`, `assoc`, `orc_gate`, `orc_memory`, `orc_nodup`, `orc_iou`, `dedup`, `solver`); `oracle.py`: annotation lookup and camera registration.
- `oracletrack/tracker/gcn_tracker.py`, `oracletrack/graph/`, `oracletrack/train/`: the rebuilt graph tracker and its training.
- `baselines/run.py`: SORT and the BoxMOT trackers on the shared cached detections.
- `scripts/phase2_*.py`: every experiment of the paper (tuning, oracles, reported-split runs, bootstrap, review analyses); each docstring lists its stages and outputs. `scripts/pipeline.py`: graph-tracker training, tuning and evaluation. `scripts/paper_figures.py`: all figures.
- `PREREGISTRATION.md` (original plus three addenda) and `TEST_ACCESS_LOG.md`: the hypotheses and every evaluation on a reported split.
- `results/`: stored metrics (`metrics.json`, `config.json` per run), summaries and tables (`results/tables/phase2_*.csv`), the four fine-tuned YOLO11s detectors (`results/detector/<dataset>/yolo11s_s0/weights/best.pt`) and every graph-tracker checkpoint (`results/models/**/gcn.pt`). Raw tracker outputs and detection caches are not included; the caches are rebuilt from the included detectors (below).

## Setup

```
scripts/setup_third_party.sh                                         # TrackEval (patched), SORT reference
uv venv .venv --python 3.12 && uv pip install -r environment.lock
scripts/download_data.sh data                                        # MOT17, MOT20, VisDrone2019-MOT, UAVDT
python -m oracletrack.data.convert <dataset>                         # internal layout; OT_DATA overrides ./data
```

Runs used one node with 8 × RTX A5000 and 40 CPU cores; detector and graph-tracker training used the GPUs, every Phase 2 run uses CPU only from cached detections. Splits and evaluation rules: `oracletrack/data/README.md`; published YOLOX detectors: `oracletrack/detector/YOLOX_CACHES.md`.

## Reproduce

- Figures from stored results: `python scripts/paper_figures.py` (writes `results/figures/paper/`).
- Contrasts and hypothesis outcomes from stored results: `python scripts/phase2_review2.py contrasts`, `python scripts/phase2_reported_oracles.py`, `python scripts/phase2_review3.py contrasts`.
- Detection caches from the included detectors (one GPU, about 20 s for the MOT17 tuning split; the rebuilt cache matched the original bit for bit in our check):
  ```
  for ds in mot17 mot20; do python -m oracletrack.detector.cache $ds train_a tune val_half --weights results/detector/$ds/yolo11s_s0/weights/best.pt; done
  python -m oracletrack.detector.cache uavdt train val test --weights results/detector/uavdt/yolo11s_s0/weights/best.pt
  python -m oracletrack.detector.cache visdrone train val test-dev --weights results/detector/visdrone/yolo11s_s0/weights/best.pt
  ```
  The YOLOX caches of the generality check use the published detectors listed in `oracletrack/detector/YOLOX_CACHES.md`. Retraining the detectors instead: `oracletrack/detector/train.py`.
- Full runs then, e.g., `python scripts/phase2_base.py oracles_tuned` re-tunes every oracle on the tuning splits (CPU only).
