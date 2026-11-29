# Native MMOCR FPNC matches StudyFPNC(mode='asf') exactly in the CPU parity check.
# This MUST use asf-inference.pth, not the ordinary B1 checkpoint.
_base_ = './b1.py'
model = dict(neck=dict(asf_cfg=dict(_delete_=True, attention_type='ScaleChannelSpatial')))
