# Phase 2 log: gates and decisions

Every entry is dated and is never edited afterwards; corrections are added as new entries. Numbers are read from stored runs under `results/phase2/`.

## 2026-12-03. Step 0 closed

The novelty check was reviewed by the authors. The decomposition (contribution 3) was not found in the papers read. Decision: continue.

## 2026-12-03. Step 1, Gate 1 on the first-study tracker: FAILED

Setup: tuning splits only (VisDrone val, MOT17 tune, MOT20 tune, UAVDT val), cached YOLO11s detections, base = no-GCN tracker with its tuned thresholds and buffer 3. Row definitions are in `scripts/phase2_oracles.py` and `oracletrack/tracker/oracle.py`, committed (522b91c) before the first oracle run. Thresholds were not retuned for any row.

| HOTA on tuning split | VisDrone | MOT17 | MOT20 | UAVDT |
|---|---|---|---|---|
| base (buffer 3) | 39.83 | 59.77 | 66.97 | 55.20 |
| E, buffer 30, same motion model | 39.41 | 59.50 | 66.64 | 56.09 |
| C, perfect camera motion from images, no buffer limit | 39.47 | 59.28 | 65.97 | 55.30 |
| C, median ground-truth displacement, no buffer limit | 39.06 | 59.52 | 65.68 | 55.55 |
| D, perfect position of lost tracks, gaps up to 10 | 41.34 | 60.53 | 67.91 | 57.31 |
| D, perfect position of lost tracks, gaps up to 30 | 40.60 | 60.72 | 68.34 | 58.12 |
| B, perfect position of lost tracks, no buffer limit | 40.40 | 60.61 | 68.52 | 58.33 |
| perfect position of every track, no buffer limit | 41.36 | 61.40 | 69.55 | 59.08 |
| A, perfect association | 46.11 | 63.64 | 74.10 | 66.56 |

Gate 1, part 1 (B gains at least 3 HOTA over base on at least two benchmarks): B minus base is +0.57, +0.83, +1.55, +3.13. One benchmark reaches 3. **Not met.**

Gate 1, part 2 (B exceeds C by at least 1 HOTA on at least one benchmark): B minus C (images) is +0.93, +1.33, +2.55, +3.03. **Met.** Camera motion alone gains nothing on this tracker at any buffer length (best case +0.37 HOTA over the same buffer, VisDrone, buffer 10).

What the other rows say. Perfect association gains 3.9 to 11.4 HOTA, so the detections allow much better identities. A longer buffer alone gains at most 1.2 HOTA and loses on three benchmarks beyond 10 frames.

Why B gains little: checked, not assumed. With perfect positions the share of gaps of 4 to 30 frames that keep their identity rises to 76 to 92% (from 2 to 52%), but identity switches go up, not down (VisDrone 541 to 1,640; UAVDT 1,192 to 1,653). `scripts/phase2_switch_types.py` classifies every identity change of a ground-truth object: under B, 76 to 90% of the changes are returns to a track id the object held before (VisDrone 1,891 of 2,100; MOT17 299 of 394; MOT20 1,193 of 1,565; UAVDT 1,795 of 2,054), against 24 to 33% in the base. Two tracks sit on the same object and alternate. The lost track is kept exactly on the object by the oracle, while a second track was born on the same object when the first one failed the matching rule. Changes across a gap fall as expected (VisDrone 214 to 67; UAVDT 735 to 48). So the oracle removes the gap losses and the matcher of the first-study tracker converts the surviving tracks into duplicates.

A second observation from the same classification: in the base, only 30 to 51% of identity changes happen across a gap. The rest happen between consecutive frames or are returns, which no motion model for lost tracks can fix.

Decision. Gate 1 is recorded as failed on the first-study tracker. The plan says to stop the positive track and ask the authors when B gains little. The authors' standing decision of 2026-12-03 is to continue toward a publishable result, and the measured reason for the small gain is a defect of the base matcher that Step 2 is meant to remove in any case. Step 2 (CPU only, tuning splits only) is therefore carried out, and the same oracle rows are measured once more on the parity tracker ("Base") with the same two thresholds. That second measurement decides the positive track. It is declared here before Step 2 starts, and it will be reported next to this failed gate, not in place of it. No reported split is touched by any of this.

## 2026-12-03. Step 2 started: component list and keep rule, written before the component results were read

The new tracker is `oracletrack/tracker/base2.py`. It has no graph network and no learned projection. First untuned runs on the tuning splits showed that the two-tracks-on-one-object pattern of Step 1 is still present, and a comparison with the ByteTrack implementation used as baseline showed three of its rules missing from the plan's list of five. They are added as switches and judged like the others: confirmation of new tracks (a track is reported from its second consecutive match), duplicate removal (a matched and a lost track that overlap with IoU above 0.85: the younger is dropped), and multiplying IoU by the detection score in the first pass.

Components tested, each against its removal: Kalman filter, second pass over low-score detections, tuned buffer, appearance (none, last feature, moving average; sum or minimum fusion), confirmation, duplicate removal, score fusion, image-based camera-motion compensation.

Budget: every configuration gets the 27-point grid that every baseline received in the first study (detection threshold 0.4, 0.5, 0.6; match threshold 0.7, 0.8, 0.9; buffer 10, 30, 60), selected by HOTA on the tuning split.

Keep rule: a component stays in Base if removing it lowers the tuned HOTA averaged over the four tuning splits. Camera-motion compensation is an optional switch in the plan and is not part of Base whatever it scores; it is reported as its own row.

## 2026-12-03. Step 2: first component study superseded by a solver fix

The first component study (kept in `results/phase2/base_components_cardinality_solver/`) left the tracker 0.5 HOTA below ByteTrack on UAVDT with minimum fusion and 1.1 below with sum fusion, so Gate 2 was not met and the plan's instruction applied: find out why. At ByteTrack's own tuned setting on UAVDT (detection 0.6, match 0.9, buffer 60) the tracker without appearance scored 62.35 against ByteTrack's 64.84. The Kalman parametrisation was tested and was not the cause (62.35 with the BoT-SORT state, 61.96 with the ByteTrack state). The cause was the assignment solver. The first-study tracker and the first version of the new tracker used a gated Hungarian matching, which maximises the number of matched pairs and therefore accepts two poor crossed pairs in place of one good pair. ByteTrack and BoT-SORT use a solver in which leaving a pair unmatched costs the match threshold. With that rule, at the same setting: UAVDT 62.35 to 65.02, MOT20 63.89 to 71.10, MOT17 60.75 to 61.86, VisDrone 37.76 to 37.78.

Consequence for the first study, stated because it matters for the paper: the no-GCN tracker and GCN-Track of the first study both used the gated Hungarian matching, so part of their distance to ByteTrack came from the solver and not from the graph. The first-study comparison between GCN-Track and its own no-GCN control is not affected, since both used the same solver.

The component study is repeated with the cost-limited solver as the default and the old solver as one more removal row (`no_cost_limit`). Two rows are added: the ByteTrack Kalman state, and minimum fusion with the last feature. The keep rule is unchanged.

## 2026-12-03. Step 2 closed: Base selected, Gate 2 MET

Second component study with the cost-limited solver (`results/phase2/base_components/`): removing the Kalman filter, the second pass, the tuned buffer, confirmation, duplicate removal or the cost-limited solver lowered the mean tuned HOTA (59.78 to 58.54, 58.59, 58.73, 59.00, 59.70, 59.35), so they are kept. Removing appearance raised it (59.96), removing the moving average left it unchanged (59.78), removing score fusion raised it (59.87), so they are not in Base. Base therefore uses no appearance feature. A third study around Base (`results/phase2/base/`, table `results/tables/phase2_components.csv`) confirms each kept component against its removal and each rejected one against its addition.

| Tuned HOTA, tuning split | VisDrone | MOT17 | MOT20 | UAVDT |
|---|---|---|---|---|
| Base | 40.88 | 62.29 | 71.51 | 65.12 |
| ByteTrack | 39.65 | 61.69 | 70.70 | 64.84 |
| OC-SORT | 37.83 | 60.46 | 70.20 | 62.60 |
| BoT-SORT, camera-motion compensation off | 40.09 | 62.63 | 68.83 | 64.37 |
| BoT-SORT, camera-motion compensation on | 42.72 | 63.13 | 68.66 | 64.35 |
| ByteTrack, camera-motion compensation on | 42.31 | 62.42 | 70.64 | 64.51 |
| Base, camera-motion compensation on | 43.04 | 62.77 | 71.57 | 64.79 |

Gate 2 (within 0.5 HOTA of the best of ByteTrack and OC-SORT on every tuning split; within 1.5 of BoT-SORT with compensation off): Base minus best of the two is +1.22, +0.60, +0.80, +0.28; Base minus BoT-SORT without compensation is +0.78, -0.34, +2.67, +0.75. **Met.** All trackers had 27 settings. Baselines with compensation switched the other way are in `results/tuning/<dataset>/<tracker>_cmc|_nocmc/` (StrongSORT and Deep OC-SORT variants were still running when this entry was written; see `results/tables/phase2_parity.csv`).

Correction to the Step 1 entry: on the first-study tracker camera motion gained nothing. On Base, image-based compensation gains +2.16 HOTA on VisDrone and at most +0.5 elsewhere. The Step 1 statement holds only for that tracker.

## 2026-12-03. Gate 1 measured again on Base, as declared: FAILED. The positive track ends here

Same rows, same thresholds, tuned Base settings, tuning splits (`results/phase2/base_oracles/`, table `results/tables/phase2_oracles_base.csv`, gate values `results/tables/phase2_gates.json`).

| HOTA gain over Base | VisDrone | MOT17 | MOT20 | UAVDT |
|---|---|---|---|---|
| B, perfect position of lost tracks, no buffer limit | +1.72 | +0.46 | +0.94 | +1.43 |
| C, perfect camera motion from images, no buffer limit | +1.98 | +0.53 | -0.25 | -0.90 |
| perfect position of every track, no buffer limit | +2.53 | +2.05 | +0.70 | +2.13 |
| A, perfect association | +7.81 | +3.72 | +4.09 | +4.59 |

Part 1 (B gains at least 3 HOTA on at least two benchmarks): the largest gain is 1.72. **Not met on any benchmark.** Part 2 (B exceeds C by 1 HOTA on at least one benchmark): met on MOT20 (+1.19) and UAVDT (+2.32), not on VisDrone (-0.26) or MOT17 (-0.07).

Reading. Neighbor-conditioned motion can only change where a lost track is predicted to be. An oracle that puts every lost track exactly on its object gains at most 1.7 HOTA over a tracker at parity with ByteTrack, and on the two benchmarks where it gains most on moving-camera sequences (VisDrone, MOT17-05, MOT17-10) a camera-motion oracle gains as much or more (`results/tables/phase2_oracles_by_sequence.csv`). What is left for local group motion beyond camera motion is about 1 to 2 HOTA at the oracle level on MOT20 and UAVDT and nothing measurable on VisDrone and MOT17. A learned mechanism will reach a fraction of an oracle. Gate 3 asks for +1.0 HOTA on three benchmarks; the oracle itself reaches +1.0 on two.

Where the headroom is. Perfect association gains 3.7 to 7.8 HOTA. On Base, 17 to 40% of identity changes happen across a gap (VisDrone is the exception at 68%); the others are changes between consecutive frames or returns to an earlier track, which a position prediction for lost tracks does not address.

Decision. By rule 2 of the plan and by the declaration made before Step 2, the neighbor-conditioned-motion mechanism (Steps 3 to 6 as written) is not built. No reported split was touched in Phase 2, so `PREREGISTRATION.md` and `TEST_ACCESS_LOG.md` were not needed and do not exist. The authors are asked how to proceed.

## 2026-12-06. Attribution of the association headroom on Base (tuning splits)

`scripts/phase2_attribution.py` relabels the stored Base output so that an object keeps its previous track id across every identity change of one category (returns, across a gap, between consecutive frames). Detections are unchanged. Table: `results/tables/phase2_attribution.csv`.

Repairing all three categories gains +1.59 (VisDrone), +1.17 (MOT17), +0.40 (MOT20) and +0.24 (UAVDT) HOTA, against +7.81, +3.72, +4.09 and +4.59 for the perfect-association oracle. Repairing only returns lowers the score on MOT20 and UAVDT. Between 22 and 51% of the segments could not be relabeled because the previous id was in use by another box in the same frames, which is the signature of two tracks having exchanged objects.

Reading, with its limit. A per-object, one-change-at-a-time repair recovers a small part of the association headroom. The rest needs decisions that involve several tracks at once (exchanges) or a different use of the detections (the association oracle also attaches low-score detections to lost tracks). This script does not separate those two; that measurement is not done yet.

## 2026-12-06. Association headroom split into identities and admission (tuning splits)

New oracle row `A_ids` (`assoc="gt_ids"` in `base2.py`): ground-truth identities, but a low-score detection may extend only a track that was matched in the previous frame (Base's own second-pass rule); other low-score detections are discarded. The full oracle `A` lets any kept detection extend its object's track. So `A_ids - Base` is what perfect identity decisions are worth on the detections Base admits, and `A - A_ids` is what admitting the right low-score detections adds.

| HOTA, tuning split | VisDrone | MOT17 | MOT20 | UAVDT |
|---|---|---|---|---|
| Base | 40.88 | 62.29 | 71.51 | 65.12 |
| A_ids, perfect identities, Base admission | 45.43 (+4.55) | 65.15 (+2.86) | 74.77 (+3.26) | 68.39 (+3.27) |
| A, perfect identities and admission | 48.69 (+7.81) | 66.01 (+3.72) | 75.59 (+4.09) | 69.71 (+4.59) |
| Share of the A gain from admission | 42% | 23% | 20% | 29% |
| Recall, Base / A_ids / A | 38.4 / 41.8 / 48.0 | 70.9 / 73.3 / 76.0 | 90.6 / 90.9 / 92.6 | 86.0 / 86.3 / 89.5 |

Admission matters most on VisDrone, the benchmark with the smallest objects.

## 2026-12-06. Correction to the entries of 2026-12-03 and 2026-12-06

Two shares were stated wrongly. Across-gap changes on Base are 20 to 36% of identity changes on MOT17, MOT20 and UAVDT (36/123, 164/455, 86/433) and 68% on VisDrone (147/215), not "17 to 40%". Blocked repairs are 22 to 62% of attempted repairs (47/212, 71/115, 205/405, 149/358), not "22 to 51%". The tables were right; only the summary sentences were wrong.

## 2026-12-06. Oracles on the reported splits (pre-registration addendum 1)

Run once, 32 runs, settings from the tuning-split re-tuning (results/phase2/reported_oracles, table results/tables/phase2_reported_oracles.csv, summary.json). Gain over Base on the reported split [95% sequence bootstrap]:
VisDrone (Base 37.17): Cimg +2.96 [+1.70, +4.42], B +5.38 [+4.14, +6.68], B_on_C +6.69, Ball +7.44, A_ids +8.93 [+6.74, +11.47], A +11.66.
MOT17 (48.82): Cimg +1.39, B +2.01 [+0.74, +4.90], B_on_C +1.31, Ball +2.21, A_ids +6.08 [+4.64, +9.92], A +7.80.
MOT20 (60.55): Cimg +0.18, B +2.56 [+1.76, +3.40], B_on_C +2.52, Ball +1.10, A_ids +9.40 [+5.59, +18.35], A +10.59.
UAVDT (48.80): Cimg +0.26, B +1.35 [+0.81, +1.97], B_on_C +1.40, Ball +2.17, A_ids +4.30 [+3.28, +5.73], A +6.66.
Hypotheses: H4 holds (B < 3.0 on MOT17, MOT20, UAVDT; VisDrone +5.38). H5 holds on every split. H6 fails: admission share is largest on UAVDT (35%), then VisDrone (23%), MOT17 (22%), MOT20 (11%). H7 holds (Cimg +2.96 VisDrone, +0.18 MOT20, +0.26 UAVDT).
Every ceiling is larger on the reported split than on the tuning split, where Base is weaker; the ordering identities > position holds everywhere. On VisDrone, B exceeds the 3-HOTA build threshold on the reported split (the threshold was declared for tuning splits, where B was +2.77).

## 2026-12-06. Second detector and DanceTrack (pre-registration addendum 2)

Tuning splits (27-point grids for trackers, 36-point re-tuning for oracle rows). MOT17 with the YOLOX-X ablation detector: Base 80.59, SORT 79.33, ByteTrack 80.04, OC-SORT 79.52 (tune frames are training frames of this detector). DanceTrack val_tune (13 sequences): Base 49.64, SORT 44.92, ByteTrack 42.74, OC-SORT 46.44; oracle rows Cimg 49.58, Cgt 50.11, B 53.17, B_on_C 52.58, Ball 59.39, A_ids 82.54, A 83.37.
Reported splits, run once 14:20 to 14:24 UTC, 22 runs (results/phase2/gen_*_reported, results/main/<ds>/<method>__<tag>, summary results/phase2/general_summary.json, table results/tables/phase2_general.csv). Gain over Base [95% sequence bootstrap]:
MOT17 YOLOX (Base 67.31, 7 seq.): SORT -1.07, ByteTrack +0.26 [-0.34, +1.09], OC-SORT -2.13; Cimg +1.21, Cgt +1.32, B +2.45 [+0.91, +5.86], B_on_C +2.37, Ball +2.94, A_ids +5.88 [+3.38, +10.69], A +6.96.
DanceTrack val_report (Base 59.76, 12 seq.): SORT -6.63, ByteTrack -7.36, OC-SORT -0.86 [-3.79, +2.06]; Cimg -0.19, Cgt +1.08, B +9.15 [+5.58, +13.65], B_on_C +8.52, Ball +13.75, A_ids +27.12 [+21.24, +32.19], A +27.68.
Hypotheses: H8 holds (Base minus better baseline -0.26 and +0.86; read as in Gate 2: not more than 0.5 below). H9 holds. H10 holds (B +9.15 DanceTrack vs +2.45 MOT17). H11 holds (Cimg -0.19).
Not predicted: on DanceTrack B exceeds the 3-HOTA build threshold by a wide margin (local motion beyond camera 8.71); admission share of A is 2% on DanceTrack and 16% on MOT17-YOLOX.

## 2026-12-06. Reported-split evaluation (original pre-registration, H1 to H3)

Run once, 28 evaluations (TEST_ACCESS_LOG.md). Table results/tables/phase2_reported.csv, pairs results/phase2/reported/bootstrap.json (paired sequence bootstrap, 10,000 resamples, seed 0). Re-scored first-study outputs reproduce Table 1 to the printed precision.
HOTA, reported split: Base 37.17 / 48.82 / 60.55 / 48.80 (VisDrone / MOT17 / MOT20 / UAVDT); Base + image CMC 40.18 / 49.88 / 60.51 / 49.11; ByteTrack (first study, CMC off) 36.70 / 48.38 / 60.26 / 48.51; OC-SORT 37.34 / 47.50 / 59.67 / 46.50; ByteTrack + CMC 42.58 / 48.42 / 60.17 / 48.75; OC-SORT + CMC 40.24 / 47.43 / 50.45 / 41.39; BoT-SORT (CMC off) 39.34 / 48.67 / 57.55 / 49.25; BoT-SORT + CMC 42.43 / 49.24 / 57.45 / 49.12; Deep OC-SORT (off) 37.29 / 47.85 / 59.74 / 46.33; StrongSORT (off) 37.99 / 45.82 / 58.46 / 46.59; no-graph control 38.03 / 43.91 / 52.80 / 43.86.
H1 holds: Base minus better of ByteTrack, OC-SORT -0.17 [-1.43, +1.08], +0.44 [-1.18, +1.01], +0.29 [-1.22, +1.42], +0.29 [-0.17, +0.71] ("within 0.5" read as not more than 0.5 below, as in Gate 2).
H2 fails on VisDrone: Base minus no-graph control -0.85 [-2.18, +0.36] VisDrone (control DetA 30.45 vs 28.36, AssA 48.16 vs 49.25, IDSW 1,887 vs 843); +4.91 [+1.61, +6.14], +7.75 [+4.69, +10.31], +4.94 [+3.49, +6.29] elsewhere. Restated part holds (control minus GCN seed 0: +1.76, +0.55, +1.84, +0.84).
H3 holds: Base_cam minus Base +3.01 [+1.72, +4.48] VisDrone, -0.04 [-0.20, +0.65] MOT20, +0.30 [-0.08, +0.80] UAVDT; MOT17 +1.06 [-0.01, +4.23].
Not predicted: VisDrone test-dev BoT-SORT (off) minus Base +2.17 [+1.53, +2.70] (tuning split: -0.78); BoT-SORT + CMC minus Base_cam +2.25 [+1.42, +3.10]; ByteTrack + CMC minus Base_cam +2.40 [+1.43, +3.37]. On MOT17, MOT20, UAVDT Base_cam is within 0.15 of or above every baseline.
Code fault found during the bootstrap: phase2_reported.py iterated over list(SPLITS), which now includes dancetrack, and scored two nonexistent run folders as empty predictions against DanceTrack val_report (HOTA 0, logged, deleted). Dataset lists pinned in five Phase 2 scripts; mot_eval.evaluate now raises on a missing output folder.

## 2026-12-06. Correction to the addendum 1 entry (found by a claim audit of the paper draft)

"Every ceiling is larger on the reported split than on the tuning split" is false. Lost-track position on UAVDT shrinks (B +1.35 vs +1.55; B_on_C +1.40 vs +1.49; Ball_on_C +2.14 vs +2.19), and the GT-median camera oracle on MOT17 goes from +0.28 to -0.86. What holds: the identity and association ceilings (A_ids, A) and the image camera oracle are larger on all four reported splits. On DanceTrack (addendum 2) the identity ceilings are smaller on the reported split (A_ids +27.12 vs +32.90) and the reported split is easier (Base 59.76 vs 49.64). The paper draft carried the false sentence in four places; all corrected. The same audit found shell-garbled LaTeX in the reported-split subsection (an unquoted heredoc expanded `$-` and backticks), also corrected.

## 2026-12-06. Second review response (independent automated reviewer)

Independent automated review of the anonymous draft (three reviews plus meta-review): Overall 5/10, Soundness 2/4, decision Reject. Points: B is not a bound on position methods (filter noise, matching through detections); C is a registration oracle; the admission share is procedure-relative; the design rule is too broad; parity is point-estimate only; no direct A_ids - B contrast.
Direct contrasts (scripts/phase2_review2.py contrasts, results/tables/phase2_review2_contrasts.csv; 10,000 paired sequence resamples, seed 0; leave-one-sequence-out). A_ids - B: tuning +2.51 [+1.78, +3.12], +2.47 [+1.53, +2.92], +2.16 [+0.98, +3.09], +1.88 [+1.34, +2.98] (VisDrone, MOT17, MOT20, UAVDT); reported +3.55 [+2.22, +5.24], +4.07 [+3.35, +5.67], +6.84 [+3.83, +14.95], +2.95 [+2.04, +4.29]; MOT17-YOLOX +3.43 [+2.31, +5.76]; DanceTrack +17.97 [+11.84, +22.81]. Every leave-one-out value positive (reported MOT20 +5.45 to +8.35). A_ids - Ball: +0.88 to +8.30 on the eight YOLO11s splits, all intervals above zero (lowest bound +0.36, tuning VisDrone); MOT17-YOLOX +2.94, DanceTrack +13.37.
Exact-state position oracles (tuning splits, 36-point re-tuning, virt_scale 1e-3 instead of 0.1; config checked, outputs differ from B at 23 to 36 of 36 grid points): B_exact - B -0.01, 0.00, -0.05, 0.00; Ball_exact - Ball +0.30, +0.35, +0.03, +0.01. Filter noise does not limit the position oracles.
Leave-one-out fault caught before use: MOT names have no "__class" suffix, so the first version excluded nothing (min = max); fixed.

## 2026-12-06. Method attempt: gated local appearance (GLA), tuning splits only

Goal (user, 2026-12-06: "do all to make it a strong accept"): recover part of the identity headroom with an online module, designed on tuning splits, then pre-register. Code: oracletrack/tracker/base2.py, BaseCfg fields gla_* and orc_* (all off by default; Base reproduces its stored tuning-split metrics exactly on all four benchmarks after every change). Script scripts/phase2_gla.py (design stage). Each configuration run at the benchmark's re-tuned Base setting; gain = HOTA minus Base (40.88, 62.29, 71.51, 65.12).
- Raw pooled features, 29 configurations (ambiguity-gated appearance 9, local re-identification of lost tracks 12, appearance-gated admission 8): best mean gain -0.00 (reid tau 0.9 radius 0.5); every admission configuration negative (mean -0.18 to -0.48). Cause: raw cosine similarity is 0.98-1.00 for the same object and 0.92-0.98 for the nearest other object (tuning splits, first four sequences each), so thresholds 0.6-0.9 pass everything.
- Causally centred features (running mean of all features seen so far): same object 10th percentile 0.84-0.95, nearest other object median 0.42-0.65. The same 29 configurations: best mean +0.07 (reid tau 0.9 radius 2.0: +0.19, +0.05, -0.00, +0.03); ambiguity gating -0.00 to -0.19; admission -0.04 to -0.22.
- Appearance veto (established track may not take a detection with centred similarity below v), 5 configurations: v = 0.0: +0.00; 0.2: -0.02; 0.4: -0.67; 0.5: -1.65; 0.6: -3.74.
Total 63 design configurations; none gains more than +0.07 on average. Not pre-registered and not run on any reported split.

Decomposition of the identity oracle (tuning splits, each variant re-tuned on the 36-point grid):
- Infinite memory off: A_ids -0.13, -0.08, -0.07, -0.20 (an unlimited buffer recovers it). Duplicate-birth ban off: 0.00 on all four.
- R (knows which detections lie on an object, not which one; association only): +0.06, +0.73, +1.00, +1.54 over Base. A_ids - R (who-is-who among real objects): +5.22, +2.20, +2.32, +1.89.
- A_ids vs Base: AssA +8.09, +5.15, +5.95, +6.86; DetA +3.47, +1.12, +0.78, +0.47 (VisDrone recall 38.45 to 46.87).
Reading: the headroom is association among real objects; the detector's own pooled feature, gated, centred, used for re-identification or as a veto, does not recover it in this tracker.

## 2026-12-07. Rounding correction to the GLA entry

A_ids - R computed from unrounded HOTA: +5.22, +2.21, +2.31, +1.90 (the entry above subtracted rounded values: +2.20, +2.32, +1.89). The 29 raw-feature design runs were deleted when superseded (their table is in the entry above); results/phase2/gla_design/summary.json holds the 34 later configurations.

## 2026-12-07. Third review response (automated reviewer, round 3), tuning splits only

Script scripts/phase2_review3.py; contrasts in results/phase2/review3/contrasts.json and results/tables/phase2_review3_contrasts.csv (10,000 paired sequence resamples, seed 0); identity switches at Base's selected setting in results/phase2/review3/fixed_setting_idsw.json. New BaseCfg switch orc_gate (identity oracle restricted to Base's gate; off by default). Regression before the runs: Base, A_ids and A at their selected settings reproduce stored metrics exactly on all four tuning splits. Every new row re-tuned on the 36-point oracle grid. No reported split touched. B_nodedup was added after the first three rows were scored.

A_ids inside Base's gate, gain over Base: +1.84 [+0.19, +3.75], +2.13 [+0.94, +3.40], +3.19 [+1.49, +3.91], +2.67 [+1.86, +3.61] (VisDrone, MOT17, MOT20, UAVDT). A_ids minus gated: +3.44 [+2.21, +5.05], +0.80 [+0.37, +1.98], +0.13 [-0.03, +0.48], +0.77 [+0.28, +1.83]. Gated minus B: -0.93 [-2.23, +0.04], +1.67 [+0.57, +2.19], +2.03 [+1.02, +2.61], +1.12 [+0.69, +1.56]. Reading: on VisDrone most of the identity headroom links detections outside the gate, which overlaps with position; inside the gate identities beat lost-track position on the other three.

Duplicate removal with the solver fixed: Base minus Base-without-dedup +0.01, -0.00, 0.00, +0.26 [+0.02, +0.48]. B without dedup minus Base without dedup: +1.74, +0.27, +0.64, -0.65 [-1.57, -0.02]. IDSW at Base's setting, Base-no-dedup to B-no-dedup: 176 to 171, 69 to 105, 186 to 334, 300 to 1,026 (with dedup, Base to B: 178 to 140, 68 to 64, 186 to 194, 280 to 334). Duplicate handling alone inverts the oracle on UAVDT.

Best detector-feature configuration (reid tau 0.9 radius 2.0) re-tuned jointly: +0.23 [-0.12, +0.74], +0.05 [-0.02, +0.24], -0.00, +0.03 [-0.00, +0.04]. Configurations tried in total: 63 at Base's setting plus this one re-tuned.

## 2026-12-07. Addendum 3 outcomes (H12 to H16), reported splits

12 runs, once each, settings from the tuning splits (TEST_ACCESS_LOG.md). Analysis `scripts/phase2_review3.py reported_analyze` -> results/phase2/reported_oracles/addendum3.json, results/tables/phase2_addendum3.csv (paired sequence bootstrap, 10,000 resamples, seed 0). Order VisDrone test-dev, MOT17, MOT20, UAVDT.

A_ids_gate - Base: +4.12 [+3.19, +5.02], +4.38 [+3.39, +6.99], +8.74 [+5.21, +17.42], +3.13 [+1.94, +4.69]. A_ids_gate - B: -1.27 [-2.16, -0.32], +2.38 [+0.89, +3.49], +6.17 [+3.45, +14.02], +1.78 [+0.50, +3.33]; every leave-one-out value has the same sign. Beyond-gate part A_ids - A_ids_gate: +4.82, +1.70, +0.66, +1.17 (share 54%, 28%, 7%, 27%). H12 holds, H13 holds (and the VisDrone interval excludes zero, unlike on the tuning split), H14 holds.

Without duplicate removal: B_nodedup - base_nodedup +1.58, -0.09, +1.16, -0.20 [-0.55, +0.35]; IDSW base_nodedup to B_nodedup 824 to 1,367, 305 to 423, 1,932 to 2,420, 911 to 1,304. Base - base_nodedup -0.28 [-0.51, -0.01], +0.09, -0.25 [-0.47, -0.10], +0.15 [+0.01, +0.28]: on the reported splits duplicate removal alone is not a gain for Base on VisDrone and MOT20. H15 holds (point estimate; interval includes zero), H16 holds (4 of 4).

## 2026-12-07. Annotation-matching IoU sensitivity (tuning splits only)

`scripts/phase2_review3.py iou` -> results/phase2/review3/iou_sensitivity.json, results/tables/phase2_review3_iou.csv. A, A_ids, A_ids_gate and B re-tuned on the 36-point grid with the detection-to-annotation IoU at 0.3 and 0.7 (0.5 everywhere else); 1,152 runs, started before addendum 3 was committed and not part of it. Gains over Base, order VisDrone, MOT17, MOT20, UAVDT:

- IoU 0.3: A_ids +6.64, +3.79, +3.16, +3.78; A_ids_gate +2.66, +2.20, +2.78, +2.74; B +2.91, +0.60, +1.06, +1.24; gated minus B -0.25, +1.61, +1.73, +1.50; admission share 25, 17, 15, 24%.
- IoU 0.5: as reported before (gated minus B -0.93, +1.67, +2.03, +1.12; admission share 34, 23, 20, 28%).
- IoU 0.7: A_ids -0.64, -1.60, -0.40, -0.71; A_ids_gate -3.34, -1.89, -0.51, -1.23; B +3.06, +0.41, +1.26, +1.56. AssA of A_ids falls below Base's on all four (VisDrone 56.0 vs 59.8). Reason from the rules: a detection overlapping its object at IoU 0.5 to 0.7 loses its identity, and a track holding an identity is withheld from the ordinary passes, so such detections can no longer extend their object's track. The 0.7 oracle removes information rather than adding stricter knowledge; admission shares at 0.7 are not meaningful.

Reading: the signs of every contrast used in the paper are the same at 0.3 and 0.5; on VisDrone the gated-minus-B gap narrows at 0.3 (-0.25), and the admission share falls with a looser match. B hardly depends on the threshold.
