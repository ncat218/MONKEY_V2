# Portable inference-only config; run from repository root, never start a Runner.
_base_ = '../../handoff/configs/b0_expanded.py'
model = dict(backbone=dict(
    model_dir='docs/handoff/encoder',
    weights='docs/handoff/encoder/model.safetensors'))
