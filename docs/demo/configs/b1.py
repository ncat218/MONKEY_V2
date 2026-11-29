# Shared portable inference config for B1 and B-Clean; select the correct state_dict.
_base_ = '../../handoff/configs/b1_expanded.py'
model = dict(backbone=dict(
    model_dir='docs/handoff/encoder',
    weights='docs/handoff/encoder/model.safetensors'))
