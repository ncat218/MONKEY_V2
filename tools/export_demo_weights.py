#!/usr/bin/env python3
"""CPU-only export of pinned ASF/EDSR/encoder assets; never run a dataset."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

ASF_SHA = '9cae7ad418cc906edb56667c03c0d5f9e25f02b7ad929e4024ff03ebaec38059'
EDSR_SHA = '2e407341a088033b3110edb33a1040891368aabcec25f010378417c1f01dbaf1'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def tensor_reference(state):
    return {k:dict(shape=list(v.shape),dtype=str(v.dtype),
        sha256=hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(__import__('torch').uint8).numpy().tobytes()).hexdigest())
        for k,v in sorted(state.items())}


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();repo=Path.cwd().resolve();out=a.output_dir.resolve()
    assert out.is_relative_to(repo/'.runtime') and not out.exists(),'Use a new export directory inside .runtime'
    out.mkdir(parents=True)
    import torch
    torch.set_num_threads(2)
    from mmengine.config import Config
    from mmocr.models.textdet.necks import FPNC
    from mmocr.models.textdet.heads import DBHead
    from mmocr.utils import register_all_modules
    from rev4.fusion_plugins import StudyFPNC
    from rev4.edsr import EDSR
    register_all_modules(init_default_scope=True)
    source=repo/'.runtime/fusion_study/v1/arms/asf/weights/iter_20000.pth'
    assert sha(source)==ASF_SHA,'Unexpected ASF runner checkpoint'
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    state=checkpoint['state_dict'];reference=tensor_reference(state)
    assert state and all(isinstance(v,torch.Tensor) and v.device.type=='cpu' for v in state.values())
    dest=out/'weights/asf-inference.pth';dest.parent.mkdir(parents=True)
    torch.save(state,dest)
    restored=torch.load(dest,map_location='cpu',weights_only=True)
    assert tensor_reference(restored)==reference,'ASF export changed tensor values, shapes or dtypes'
    config=Config.fromfile(str(repo/'.runtime/fusion_study/recovery_v2/evaluation/asf/config.py'))
    # StudyFPNC(asf) delegates directly to FPNC.forward, so its inference state can use native FPNC.
    neck_cfg=dict(config.model.neck);neck_cfg.pop('type');neck_cfg.pop('mode')
    neck_state={k.removeprefix('neck.'):v for k,v in state.items() if k.startswith('neck.')}
    old=StudyFPNC(mode='asf',**copy.deepcopy(neck_cfg)).eval()
    new=FPNC(**copy.deepcopy(neck_cfg)).eval()
    old.load_state_dict(neck_state,strict=True);new.load_state_dict(neck_state,strict=True)
    torch.manual_seed(42)
    features=[torch.randn(1,c,32//2**i,48//2**i) for i,c in enumerate([64,128,256,512])]
    with torch.inference_mode():left=old(features);right=new(features)
    assert torch.equal(left,right),'Native FPNC ASF output differs from research wrapper'
    head_cfg=dict(config.model.det_head);head_cfg.pop('type')
    head=DBHead(**head_cfg).eval()
    head.load_state_dict({k.removeprefix('det_head.'):v for k,v in state.items() if k.startswith('det_head.')},strict=True)
    with torch.inference_mode():left_map=head(left);right_map=head(right)
    assert torch.equal(left_map,right_map),'DBHead outputs differ'
    write(out/'provenance/asf-export.json',dict(status='PASS',source_checkpoint_sha256=ASF_SHA,
        download_sha256=sha(dest),tensor_keys=len(reference),tensor_values_shapes_dtypes_verified=True,
        optimizer_runner_state_removed=True,source_training_microiterations=20000,source_optimizer_updates=10000,
        initialization='completed B1; backbone frozen; FPNC + ASF + DBHead trained',
        native_FPNC_strict_state_load=True,neck_output_exact_equal=True,dbhead_output_exact_equal=True,
        cpu_synthetic_features_only=True,no_dataset_inference=True,tensors=reference))
    edsr=repo/'.runtime/lr2_restoration/weights/edsr64_x2-torchsr-v1.0.3.pt'
    assert sha(edsr)==EDSR_SHA,'Unexpected EDSR weights'
    EDSR().load_state_dict(torch.load(edsr,map_location='cpu',weights_only=True),strict=True)
    shutil.copyfile(edsr,out/'weights'/edsr.name)
    write(out/'provenance/edsr-export.json',dict(status='PASS',sha256=EDSR_SHA,strict_state_load=True,
        source_url='https://github.com/Coloquinte/torchSR/releases/download/v1.0.3/edsr64_x2.pt',
        model='EDSR64 x2, 16 residual blocks, 64 channels',copied_byte_identical=True))
    encoder=Path(config.model.backbone.model_dir)
    for name in ['config.json','configuration_monkeyocrv2_vitae.py','modeling_monkeyocrv2_vitae_vision.py',
                 'preprocessor_config.json','model.safetensors','README.md']:
        dest=out/'encoder'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(encoder/name,dest)
        assert sha(dest)==sha(encoder/name),'Encoder copy changed'
    write(out/'provenance/encoder-export.json',dict(status='PASS',
        source_repository='https://huggingface.co/zenosai/MonkeyOCRv2-AS',
        role='Encoder config/code/initialization assets required by upstream backbone constructor; '
             'the selected detector state_dict is loaded strictly afterwards',
        files={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted((out/'encoder').iterdir())}))
    write(out/'inventory.json',dict(files={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
        for p in sorted(out.rglob('*')) if p.is_file()},no_training=True,no_dataset_inference=True))
    print(json.dumps(dict(output=str(out),asf_export_sha256=sha(out/'weights/asf-inference.pth'),
        asf_tensor_keys=len(reference),cpu_neck_and_head_parity='PASS',files=len(list(out.rglob('*')))),indent=2))


if __name__=='__main__':main()
