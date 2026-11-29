# Demo handoff: laptop RTX 4060

UI preview and verified model assets, published 29 November 2026. The UI is an interactive
design reference only: there is no Gradio/Streamlit inference backend or notebook in this package.
The user will have a teammate implement the demo on a laptop with one RTX 4060 GPU.

![UI preview](ui-preview.png)

## Open the UI

Download or clone the repository, then open [ui-preview.html](ui-preview.html) in a browser.
GitHub's file viewer displays its source, not the running page. The editable fragment is
[ui-preview.fragment.html](ui-preview.fragment.html). Uploads only preview the image locally;
all prediction counts and timings stay blank. No image is uploaded to an inference service.

The UI has comparison mode (A/B), single-pipeline mode, and model information.
Comparison uses the same image, with Detection/P-map/input views. Ground truth is optional;
do not display P/R/Hmean for arbitrary uploads without valid annotations.

## Download the required assets

```bash
git lfs install
git clone https://github.com/ncat218/MONKEY_V2.git
cd MONKEY_V2
git lfs pull --include="docs/handoff/weights/b0-inference.pth,docs/handoff/weights/bclean-inference.pth,docs/handoff/weights/b1-inference.pth,docs/handoff/weights/asf-inference.pth,docs/handoff/weights/edsr64_x2-torchsr-v1.0.3.pt,docs/handoff/encoder/model.safetensors"
python tools/verify_demo_assets.py
```

Use [assets.json](assets.json) as the list of paths and SHA256 values. The verifier needs only
the Python standard library; it does not build a model, require a GPU, open datasets or submit jobs.
A tiny text file beginning with `version https://git-lfs` is a pointer; download the actual object.

## Seven pipelines for the UI

| Pipeline | Detector config | Detector checkpoint | Additional components |
|---|---|---|---|
| B0 | [b0.py](configs/b0.py) | [B0](../handoff/weights/b0-inference.pth) | None |
| B-Clean | [b1.py](configs/b1.py) | [B-Clean](../handoff/weights/bclean-inference.pth) | None |
| B1 | [b1.py](configs/b1.py) | [B1](../handoff/weights/b1-inference.pth) | None |
| B1 + ASF | [asf.py](configs/asf.py) | [ASF](../handoff/weights/asf-inference.pth) | None |
| B1 + EDSR | b1.py | B1 | [EDSR](../handoff/weights/edsr64_x2-torchsr-v1.0.3.pt) |
| B1 + ASF + EDSR | asf.py | ASF | EDSR |
| B1 + ASF + EDSR + Q | asf.py | ASF | EDSR + [Q model and fit metadata](../handoff/artifacts/tri_quality_frozen/) |

ASF is a trained detector checkpoint, not an untrained option to enable on ordinary B1 weights.
EDSR and Q are shared optional components, not additional full detectors. `-cal` changes postprocessing,
not the detector state_dict. Historical PRC and latent checkpoints remain available in the
[checkpoint index](../handoff/checkpoints.md), but are outside the main demo.

## Guidance for the implementer

- Install the official MonkeyOCRv2 detection/MMOCR fork, not just unrelated stock model code.
  Register its `MonkeyOCRv2ViTAEBackbone`. The portable configs inherit the inference model/test pipeline.
  Never start a Runner or inherited dataset loaders just to infer one uploaded image.
- Run from the repo root or resolve relative paths yourself. The encoder config, custom Python code and
  initialization weights are included under [encoder/](../handoff/encoder/), so no HPC paths are required.
  These are upstream AS initialization assets; load the selected detector state_dict strictly afterwards.
- The reference stack was Torch2.9.0+cu128, MMCV2.0.1, MMEngine0.10.7, MMOCR1.0.1, OpenCV4.10.0.84,
  Pillow11.3.0. Compatibility, VRAM use and speed on the RTX4060 laptop have not yet been verified.
  Windows MMCV installation may require a suitable build or a Linux/WSL environment.
- Detector exports are plain state_dicts, not Runner dictionaries. Load with `weights_only=True` and
  `strict=True`, then use FP32/eval/inference_mode. Preserve matmul TF32 off and cuDNN TF32 on if
  comparing against the frozen reference. The exports do not contain optimizer state.
- Baseline settings are B0 mask.30/score.45/epsilon.005; others mask.40/score.60/epsilon.01;
  unclip1.5, min width5, max candidates3000, quad. Keep resize(4068,1024) with aspect ratio, pad32,
  and the RGB/BGR policy unchanged. A model emits boxes, not recognized transcriptions.
- Use [rev4/edsr.py](../../rev4/edsr.py) with frozen EDSR, RGB uint8, tile256/halo40. EDSR runs on every
  input in the selected branch, including Clean; do not infer an oracle Clean/LR classification.
- Q requires [capture_with_features](../../mixab/boxquality_janek.py) and
  [load_model/full_scores](../../mixab/boxquality_devA_janek.py), the original 13 features and exact
  fit metadata. Keep raw candidate floor.20, quality cutoff.3315908613227198. Do not reapply raw.60
  after Q, replace the returned detector scores, move box coordinates or fit Q again.
- Reference postprocessing is in [rev4/icdar_transfer.py](../../rev4/icdar_transfer.py),
  but that module's ICDAR evaluator is not the TextOCR evaluator. For TextOCR-labelled demo images use
  [lowres/evaluate_shared.py](../../lowres/evaluate_shared.py) and the frozen policy, not the ICDAR matcher.
- On one laptop GPU, compare pipelines sequentially and reuse shared components where possible;
  do not keep all detector models resident at once. Surface load/inference errors to the user.
- The LR2 button must clearly label a synthetic transform: RGB Pillow11.3 BICUBIC to floor-halved
  dimensions. Only real model outputs may populate the prediction/P-map panels. Keep preview examples
  on development images, not a test-driven method-selection loop.
- Measure real demo latency on the laptop. Do not present the H200 benchmark's139/222ms as RTX4060 speed.

## Verification and provenance

[ASF export](provenance/asf-export.json): all384 tensor keys, shapes, dtypes and byte hashes match the
known completed ASF runner checkpoint. Optimizer/Runner state removed. Native MMOCR FPNC with ASF
loads its neck tensors strictly and produces exactly the same neck and DBHead outputs as the
research wrapper on deterministic CPU synthetic features. This is not a laptop performance test.

[EDSR export](provenance/edsr-export.json): byte-identical to the pinned torchSR v1.0.3 weights;
strict model load passed. [Encoder export](provenance/encoder-export.json): all copied file hashes recorded.
Older B0/B-Clean/B1 export provenance is linked in the [checkpoint index](../handoff/checkpoints.md).

Detector/AS licensing: [Apache2.0](../handoff/weights/LICENSE.txt), with upstream source attribution
retained in the encoder README. torchSR: [MIT notice](../handoff/weights/LICENSE-torchSR-MIT.txt).
Q's source repository, pinned commit and exact file hashes are in its existing provenance file.
Images and training datasets are not bundled with the demo assets.
