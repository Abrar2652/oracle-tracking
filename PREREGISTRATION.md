# Pre-registration: Phase 2 evaluation on the reported splits

Written and committed on 2026-12-06, before any Phase 2 run on a reported split. Later changes are added as dated addenda below; nothing above an addendum is edited.

## What is evaluated

Reported splits: VisDrone test-dev, MOT17 val_half, MOT20 val_half, UAVDT test. Detections: the cached YOLO11s detections of the first study, unchanged. Each run below is executed once with the settings selected on the tuning split; no setting is chosen or changed after a reported-split number has been seen.

| Run | Settings come from |
|---|---|
| Base (`oracletrack/tracker/base2.py`, no graph, no appearance) | `results/phase2/base/selected.json` |
| Base with image-based camera-motion compensation | `results/phase2/base/summary.json`, row `plus_cam_image` |
| ByteTrack and OC-SORT with camera-motion compensation on; BoT-SORT, Deep OC-SORT and StrongSORT with it off | `results/tuning/<dataset>/<tracker>_cmc` or `_nocmc`, `best.json` |

Already evaluated in the first study and not run again: GCN-Track S and P (three seeds), the no-GCN tracker, SORT, ByteTrack, OC-SORT, BoT-SORT, StrongSORT, Deep OC-SORT. Their stored outputs are scored again only to obtain per-sequence counts for the bootstrap; the outputs do not change.

No oracle is run on a reported split. All oracle and attribution results stay on tuning splits.

## Hypotheses

- H1 (parity transfers). On every reported split, Base is within 0.5 HOTA of the better of ByteTrack and OC-SORT, both without camera-motion compensation.
- H2 (the control was weak, the graph was still harmful). On every reported split, Base is above the first-study no-GCN tracker, and the no-GCN tracker is above GCN-Track S (the second part is the first-study result and is restated, not tested again).
- H3 (camera-motion compensation). Image-based compensation raises Base by at least 1.0 HOTA on VisDrone and changes it by less than 1.0 HOTA on MOT20 and UAVDT, as on the tuning splits.

Primary metric: HOTA (pooled over classes for VisDrone, as in the first study). Secondary: AssA, IDF1, identity switches, share of 4-to-30-frame gaps that keep their identity.

## Statistical test

Paired bootstrap over sequences, 10,000 resamples, seed 0. For each resample the sequence-level counts are pooled as TrackEval pools them and the HOTA difference is computed; the 95% interval is the 2.5th to 97.5th percentile. A hypothesis stated as "within 0.5" is judged on the point estimate; the interval is reported next to it. MOT17 has 7 and MOT20 has 4 sequences, so their intervals are wide and are reported as such.

## What will be reported whatever the outcome

Every run in the table above on every benchmark; the outcome of H1 to H3 with the measured values; the count of reported-split evaluations in `TEST_ACCESS_LOG.md`.

## Addendum 1, 2026-12-06: oracles on the reported splits

Reason. A review of the draft pointed out that every oracle ceiling was measured on the tuning splits, which are easier than the reported splits. The authors decided on 2026-12-06 to run the oracles on the reported splits once, under this addendum, committed before any oracle run on a reported split. This replaces the sentence "No oracle is run on a reported split" above for the runs listed here only.

What was seen before writing this addendum. Base's reported-split HOTA, recall and precision (from the run under the original pre-registration), and the outputs of some baseline runs as they finished. No oracle result on any reported split has been computed or seen.

Runs. On each reported split, once: oracle rows Cimg, Cgt, B, B_on_C, Ball, Ball_on_C, A_ids, A (definitions in `scripts/phase2_base.py`, stage `oracles_tuned`). Each row uses the setting (detection threshold, match threshold, buffer) selected for that row on the tuning split by the 36-point re-tuning, as stored in `results/phase2/base_oracles_tuned/bootstrap.json` (key `grid`). Nothing is selected on a reported split. The reference is the Base run already made under the original pre-registration; its setting equals the re-tuned Base selection on every benchmark. The ground-truth-masked image registration needed by Cimg is computed on the reported splits for this purpose only.

Hypotheses (predictions from the tuning-split results).
- H4. The lost-track position oracle B gains less than 3.0 HOTA over Base on at least three of the four reported splits.
- H5. The identity oracle A_ids gains more than B on every reported split.
- H6. The admission share (A - A_ids) / (A - Base) is largest on VisDrone among the four reported splits.
- H7. The image camera oracle Cimg gains at least 1.0 HOTA over Base on VisDrone and less than 1.0 on MOT20 and UAVDT.
Exploratory, no prediction: how each ceiling on the reported split compares with the same ceiling on the tuning split.

Test. As above: paired sequence bootstrap of the difference to Base, 10,000 resamples, seed 0, judged on the point estimate with the 95% interval reported. Every row on every benchmark is reported whatever the outcome, and each run is logged in `TEST_ACCESS_LOG.md`.

## Addendum 2, 2026-12-06: a second detector (MOT17) and DanceTrack

Reason. The review asked whether the results hold with a stronger, published detector and on a benchmark with non-linear motion. The authors chose both on 2026-12-06. This addendum is committed before any tuning run on these two settings and before the outcomes of H4 to H7 were seen.

Settings. (a) MOT17 with ByteTrack's public YOLOX-X ablation detector (cache tag `yolox_x_ablation`, `oracletrack/detector/YOLOX_CACHES.md`): tuning split `tune`, reported split `val_half`, as for YOLO11s. The `tune` frames are training frames of this detector (as they are for YOLO11s), so tuning-split numbers are optimistic; this is stated wherever they appear. (b) DanceTrack with OC-SORT's public YOLOX-X DanceTrack detector (tag `yolox_x_dance`), trained on DanceTrack train only: the 25 validation sequences are split by sorted name into `val_tune` (indices 0, 2, 4, ..., 13 sequences) and `val_report` (12 sequences), `oracletrack/data/dancetrack_splits.json`.

Procedure. On each tuning split: Base, SORT, ByteTrack and OC-SORT tuned on their usual 27-point grids (BoT-SORT, StrongSORT and Deep OC-SORT are not run because these caches carry no appearance feature); oracle rows base, Cimg, Cgt, B, B_on_C, Ball, A_ids, A re-tuned on the 36-point grid as in `oracles_tuned`. On each reported split, once: Base and the three baselines at their tuning selections, and each oracle row at its tuning selection. The ground-truth-masked image registration is computed for DanceTrack for this purpose. Every reported-split run is logged in `TEST_ACCESS_LOG.md`.

Hypotheses.
- H8 (parity transfers to a stronger detector and to DanceTrack). On both reported splits, Base is within 0.5 HOTA of the better of ByteTrack and OC-SORT.
- H9 (identity decisions over position). On both reported splits, A_ids gains more HOTA over Base than B does.
- H10 (non-linear motion raises the position ceiling). B gains more HOTA over Base on DanceTrack val_report than on MOT17 val_half with the YOLOX detector.
- H11 (camera). Cimg gains less than 1.0 HOTA over Base on DanceTrack val_report.

Test, reporting. As in the original pre-registration and addendum 1: paired sequence bootstrap (10,000 resamples, seed 0), judged on the point estimate with the 95% interval reported; every run and every hypothesis outcome reported whatever it is.

## Addendum 3, 2026-12-07: gate-restricted identities and duplicate removal on the reported splits

Reason. An independent automated reviewer (rounds 3 and 4) noted that the unrestricted identity oracle can link a detection to its track across the geometric gate, and that the gate-restricted analysis exists only on tuning splits. The authors asked for this addendum on 2026-12-07. It is committed before any reported-split run of the rows below.

What is known when this is written. All reported-split outcomes of the original pre-registration and addenda 1 and 2 (H1 to H11). On the tuning splits (PHASE2_LOG.md, entry "Third review response", 2026-12-07; results/phase2/review3/contrasts.json): the gate-restricted identity oracle gains +1.84, +2.13, +3.19, +2.67 HOTA over Base (VisDrone, MOT17, MOT20, UAVDT); gated minus B is -0.93 [-2.23, +0.04], +1.67, +2.03, +1.12; the beyond-gate share (A_ids - A_ids_gate)/(A_ids - Base) is 65%, 27%, 4%, 22%; without duplicate removal, B minus Base-without-dedup is +1.74, +0.27, +0.64, -0.65 [-1.57, -0.02], and the identity switches at the selected settings go from 198, 69, 190, 300 to 170, 95, 337, 540. A sensitivity run of the oracle rows to the annotation-matching IoU (0.3, 0.5, 0.7) on the tuning splits was started before this addendum; it does not enter any hypothesis below.

Rows. A_ids_gate (`assoc="gt_ids", orc_gate=True`), base_nodedup (`dedup=False`), B_nodedup (`pos="gt_lost", dedup=False`), each on Base with the setting selected for that row on the 36-point tuning-split grid (results/phase2/base_oracles_tuned/<ds>/<row>__gNN, highest HOTA). Nothing is selected on a reported split. Each row is run once on VisDrone test-dev, MOT17 val_half, MOT20 val_half and UAVDT test (12 evaluations), with YOLO11s detections. Comparisons use the reported-split Base run of the original pre-registration and the reported-split A_ids and B runs of addendum 1. Every run is logged in TEST_ACCESS_LOG.md.

Hypotheses.
- H12 (identities inside the gate beat lost-track position where motion is mostly linear). A_ids_gate gains more HOTA over Base than B does on MOT17, MOT20 and UAVDT (all three).
- H13 (on drone video the identity headroom lies mostly beyond the gate). On VisDrone test-dev, A_ids_gate gains no more HOTA over Base than B does.
- H14. The beyond-gate share (A_ids - A_ids_gate)/(A_ids - Base) is largest on VisDrone test-dev among the four reported splits.
- H15 (duplicate handling alone can invert the position oracle). On UAVDT test, B_nodedup scores lower HOTA than base_nodedup.
- H16. B_nodedup has more identity switches (TrackEval IDSW) than base_nodedup on at least three of the four reported splits.

Test, reporting. As before: paired sequence bootstrap over sequences (10,000 resamples, seed 0) of each HOTA difference, judged on the point estimate with the 95% interval reported; leave-one-sequence-out values reported for H12 and H13. Every run and every hypothesis outcome is reported whatever it is. These are post hoc relative to the paper's first draft and are labeled so in the paper.
