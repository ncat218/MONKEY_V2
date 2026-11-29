# Frozen historical internal TextOCR TEST evaluation v1

Authorized 29 November 2026. Inference only. No training, scorer fitting, threshold search,
checkpoint selection or method selection from TEST. Keep all existing reports and protocol unchanged.

## Membership and prerequisite audit

The original internal TEST manifest no longer exists. Reconstruct its historical membership using
legacy commit `816c6d6aa0cd15de50a13c3ddfa621aed872b623`, seed42, grouped 70/15/15,
the pinned job8323 metadata and the original TextVQA/TextOCR inputs. This is not a new split.
Require exactly 21,747 eligible sources, byte-identical reconstructed TRAIN SHA
`ca1b91636cbe025823041ce336ffb59affa826a073f666dd7ba386bcab6c983d`,
and exact equality of all 3,262 validation rows before accepting the 3,263 TEST sources.
Check source IDs and clean SHA disjointness against TRAIN and all validation including S1/S2.
Decode every TEST image; verify its recorded SHA, dimensions, EXIF identity and GT geometry.
Stop on any failure before inference. Record reconstructed TEST SHA without claiming an unavailable
original TEST-file SHA was matched. Keep the historical common ROI and ignore annotations unchanged.

## Locked design

Evaluate Clean and native LR2, always paired by source. LR2 is RGB Pillow11.3.0 BICUBIC with
floor-halved dimensions. Predictions are mapped back by actual axis ratios. No LR4 or mixed-corruption
images in this final pass. Existing detector resize/pad remains unchanged.

Report B0 frozen `.30/.45` epsilon`.005`, B0 common `.40/.60` epsilon`.01`, B-Clean,
B1, matched Nearest continued-training control, ASF, B1+bicubic, B1+EDSR, ASF+bicubic,
ASF+EDSR, ASF+EDSR+RAW, ASF+EDSR+Q. All non-B0 F cells retain `.40/.60`, unclip1.5,
min width5, max candidates3000, quad. Q retains candidate raw pool>=.20 and cutoff
`.3315908613227198`; RAW retains `.5976406401908236`. All checkpoints and configs are SHA-pinned.
EDSR is frozen torchSR EDSR64 x2 (tile256 halo40), applied to Clean too; no oracle routing.

Prespecified primary comparison: ASF+EDSR+Q versus B1. Other cells are fixed ablations,
not candidates for test-driven selection. Negative results do not authorize retuning.

## Metrics and retained artifacts

Use unchanged `lowres/evaluate_shared.py`: micro P/R/Hmean, maximum-cardinality polygon IoU>=.5,
ROI and ignore handling. Persist every prediction, matched annotation ID, TP/GT/pred count and
four size-bin GT/TP counts. Size bins <4,4-<8,8-<16,>=16 use GT y-extent on native LR2,
held fixed for Clean and SR. Empty bins are N/A.

Use 2,000 source-paired bootstrap replicates, seed20261107, for absolute rates, all method differences
and LR2-minus-Clean. Retain count matrices and FP/FN differences. CIs do not cover seed or selection uncertainty.
Separate latency: 20 hash-selected sources, 3 warmups, 2 alternating deployed passes, batch1,
including restoration, detector and postprocessing; excluding PNG encoding, hashes, metrics and
diagnostic parity passes. Record actual CUDA GPU name/memory, node and Slurm job ID.

Outputs under `.runtime/textocr_test/v1`: `prepared/`, `data_audit.json`, `runtime.json`,
`preflight/`, `records/`, `latency/`, `results/textocr_test_report.md`,
`results/textocr_test_summary.json`, `results/source_counts.npz` and `results/complete.json`.

## Required disclosure

This internal TEST has historical exposure and was formed from official TextOCR TRAIN,
which is also in AS upstream pretraining sources. Do not describe it as an untouched or unseen-pretraining
holdout. It measures the locked pipelines on a fold disjoint from project fine-tuning TRAIN and development.
Continue reporting ICDAR2015 negative transfer; this evaluation does not replace it.

Launch: `python submit_textocr_test.py --plan-only` then `python submit_textocr_test.py`.
