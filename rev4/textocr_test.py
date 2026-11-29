"""Locked final historical internal TextOCR TEST: inference only, no selection."""
from contextlib import contextmanager
import copy
import gc
import hashlib
import os
from pathlib import Path
import subprocess
import time

from lowres.common import identity, read_json, sha256
from rev4 import require
from rev4.durable_io import save_json, write_bytes, write_text

GROUPS = {
    'B0': {'native':['B0/frozen','B0/common']},
    'B-Clean': {'native':['B-Clean/native/F']},
    'B1': {b:[f'B1/{b}/F'] for b in ('native','bicubic_x2','edsr_x2')},
    'Nearest': {'native':['Nearest/native/F']},
    'ASF': {'native':['ASF/native/F'], 'bicubic_x2':['ASF/bicubic_x2/F'],
            'edsr_x2':['ASF/edsr_x2/F','ASF/edsr_x2/RAW','ASF/edsr_x2/Q']},
}
CELLS = [c for bs in GROUPS.values() for cs in bs.values() for c in cs]
RECIPE = dict(stage='historical internal TextOCR TEST Clean/native LR2 v1', sources=3263,
    conditions=['clean','lr2'], cells=CELLS, no_training=True, no_test_tuning=True,
    no_checkpoint_selection=True, no_method_selection=True,
    primary_comparison=['ASF/edsr_x2/Q','B1/native/F'],
    native_lr2='Pillow11.3.0 RGB BICUBIC floor(W/2),floor(H/2); no stored upsample',
    evaluator='unchanged lowres/evaluate_shared.py; ROI/ignore; maximum-cardinality polygon IoU>=.5',
    common=dict(mask=.4,score=.6,epsilon=.01,unclip=1.5,min_width=5,max_candidates=3000,text_repr_type='quad'),
    B0_frozen=dict(mask=.3,score=.45,epsilon=.005),
    Q=dict(raw_pool=.2,cutoff=.3315908613227198,refit=False), RAW=dict(score=.5976406401908236),
    height_bins=['<4','4-<8','8-<16','>=16'], height_reference='GT y-extent mapped to native LR2; fixed for Clean and SR',
    bootstrap_repetitions=2000, bootstrap_seed=20261107,
    precision='FP32; matmul TF32 off; cuDNN TF32 on',
    restoration='frozen EDSR64 x2 always on for every input including Clean; tile256 halo40',
    latency='20 deterministic TEST sources; 3 warmup sources; 2 alternating deployed passes; includes SR; shared GPU',
    disclosure='Historical TEST exposure; not a fresh holdout. Internal fold from official TextOCR TRAIN, '
        'which is in upstream AS pretraining sources. No unseen-pretraining-data claim. '
        'Original TEST file absent: membership reconstructed using historical code and metadata after exact TRAIN/VAL checks.')


def postprocess(native, probability, sample, restore, cell, scorer, parity=True):
    from rev4.icdar_transfer import postprocess as frozen_postprocess
    if not cell.endswith('/RAW'):
        return frozen_postprocess(native, probability, sample, restore, cell, scorer, parity=parity)
    from lowres.inference import unpack
    pp = copy.copy(native)
    pp.mask_thr, pp.min_text_score, pp.epsilon_ratio = .4, RECIPE['RAW']['score'], .01
    return unpack(pp(probability,[copy.deepcopy(sample)])[0],restore)


def evaluate(prediction, row, policy, official=False):
    from rev4.decision_core import CandidateMatcher
    matcher = CandidateMatcher(prediction, [1.]*len(prediction['polygons']), row, policy)
    return matcher.assert_official(0.) if official else matcher.score(0.)


@contextmanager
def materialize(a, row, condition):
    import numpy as np
    from PIL import Image
    from rev4.local_scratch import local_directory
    from rev4.stage_a import make_task, open_native_lr, safe_path
    from rev4.training_data import native_lr2
    source = row['source_image_id']
    path = safe_path(a.clean_root, row['clean_relpath'])
    require(sha256(path) == row['clean_sha256'], 'TEST source bytes changed after audit')
    if condition == 'clean':
        yield make_task(source,condition,path,row['clean_size'],row['clean_sha256'])
        return
    require(condition == 'lr2', 'Only registered TEST conditions allowed')
    with open_native_lr(path)[0] as image:
        with native_lr2(image) as lr:
            pixels = np.asarray(lr).copy()
    with local_directory('monkey-test-lr2-') as folder:
        target = folder/'lr2.png'
        with Image.fromarray(pixels) as image:
            image.save(target,format='PNG')
        yield make_task(source,condition,target,[pixels.shape[1],pixels.shape[0]],sha256(target))


def target(a, cell, condition, sid):
    return a.output/'records'/cell/condition/(sid+'.json')


def validate_record(record, a, cell, condition, row):
    require(record['identity_sha256'] == a.digest and record['cell'] == cell
        and record['condition'] == condition and record['source_image_id'] == row['source_image_id']
        and record['clean_sha256'] == row['clean_sha256'], 'TEST record identity changed')
    result = record['result']
    tp, gt, pred = result['counts']
    require(0 <= tp <= min(gt,pred) and gt == len(row['gt_clean']['valid'])
        and len(set(result['matched_ann_ids'])) == tp
        and sum(b[0] for b in result['bins']) == gt
        and sum(b[1] for b in result['bins']) == tp, 'Invalid TEST counts/bins/matching')


def preflight(a,rows,sr,scorer,policy):
    """Exercise every locked path before any full-model pass; never select by score."""
    import torch
    from rev4.icdar_transfer import load_detector
    from rev4.quality_combo import probability_forward
    from rev4.sr_recheck import resized
    checks=[];row=sorted(rows,key=lambda r:r['source_image_id'])[0]
    for name,branches in GROUPS.items():
        detector,native=load_detector(a,name)
        for condition in RECIPE['conditions']:
            for branch,cells in branches.items():
                with materialize(a,row,condition) as original:
                    with resized(a,original,branch,sr,torch.device('cuda:0')) as (task,_):
                        probability,sample,restore=probability_forward(detector,task,row)
                        for cell in cells:
                            pred=postprocess(native,probability,sample,restore,cell,scorer)
                            result=evaluate(pred,row,policy,official=True)
                            checks.append(dict(cell=cell,condition=condition,source_image_id=row['source_image_id'],
                                counts=result['counts'],indexed_matches_unchanged_evaluator=True))
        del detector;gc.collect();torch.cuda.empty_cache()
    require(len(checks)==len(CELLS)*2,'Missing TEST smoke paths')
    save_json(a.output/'preflight/all_paths.json',dict(status='PASS',checks=checks,identity_sha256=a.digest))
    print('PASS all 12 frozen TEST configurations x Clean/LR2 before full inference',flush=True)


def evaluate_group(a, name, rows, sr, scorer, policy):
    import torch
    from rev4.icdar_transfer import load_detector
    from rev4.quality_combo import probability_forward
    from rev4.sr_recheck import resized
    detector, native = load_detector(a,name)
    smoke = []
    for condition in RECIPE['conditions']:
        for branch, cells in GROUPS[name].items():
            for index, row in enumerate(rows,1):
                sid = row['source_image_id']
                paths = [target(a,c,condition,sid) for c in cells]
                if all(p.exists() for p in paths):
                    for c,p in zip(cells,paths): validate_record(read_json(p),a,c,condition,row)
                    continue
                with materialize(a,row,condition) as original:
                    with resized(a,original,branch,sr,torch.device('cuda:0')) as (task,sr_ms):
                        probability,sample,restore = probability_forward(detector,task,row)
                        for cell,path in zip(cells,paths):
                            pred = postprocess(native,probability,sample,restore,cell,scorer)
                            result = evaluate(pred,row,policy,official=index==1)
                            record = dict(identity_sha256=a.digest,cell=cell,condition=condition,
                                source_image_id=sid,clean_sha256=row['clean_sha256'],
                                input_size=task['size'],input_sha256=task['image_sha256'],
                                result=result,prediction=pred,diagnostic_sr_ms=sr_ms)
                            validate_record(record,a,cell,condition,row)
                            save_json(path,record)
                if index == 1:
                    smoke.extend(dict(cell=c,condition=condition,source_image_id=sid,
                        indexed_matches_unchanged_evaluator=True) for c in cells)
                    save_json(a.output/'preflight'/(name+'.json'),dict(status='PASS',checks=smoke))
                    print('PASS TEST GPU/evaluator smoke',name,condition,branch,flush=True)
                if index % 50 == 0 or index == len(rows):
                    save_json(a.output/'progress.json',dict(model=name,condition=condition,branch=branch,
                        sources_completed=index,sources_total=len(rows),identity_sha256=a.digest))
                    print('TEST',name,condition,branch,index,'/',len(rows),flush=True)
    measure_latency(a,name,rows,detector,native,sr,scorer)
    del detector
    gc.collect();torch.cuda.empty_cache()


def measure_latency(a,name,rows,detector,native,sr,scorer):
    import numpy as np
    import torch
    from rev4.quality_combo import probability_forward
    from rev4.sr_recheck import resized
    dest = a.output/'latency'/(name+'.json')
    if dest.exists():
        require(read_json(dest)['identity_sha256'] == a.digest,'TEST timing cache changed');return
    ordered = sorted(rows,key=lambda r:hashlib.sha256(('20261129:test-latency:'+r['source_image_id']).encode()).digest())[:23]
    values = {condition:{} for condition in RECIPE['conditions']}
    for condition in RECIPE['conditions']:
        for branch,cells in GROUPS[name].items():
            for n,row in enumerate(ordered):
                with materialize(a,row,condition) as original:
                    with resized(a,original,branch,sr,torch.device('cuda:0')) as (task,sr_ms):
                        for repeat in range(1 if n < 3 else 2):
                            for cell in (cells if repeat == 0 else cells[::-1]):
                                torch.cuda.synchronize();start=time.perf_counter()
                                probability,sample,restore=probability_forward(detector,task,row)
                                pred=postprocess(native,probability,sample,restore,cell,scorer,parity=False)
                                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000+sr_ms
                                ref=read_json(target(a,cell,condition,row['source_image_id']))
                                require(pred == ref['prediction'],'TEST deployed timing predictions differ')
                                if n >= 3:values[condition].setdefault(cell,[]).append(elapsed)
    save_json(dest,dict(identity_sha256=a.digest,values=values,scope=RECIPE['latency'],
        summary={cond:{c:dict(median_ms=float(np.median(v)),mean_ms=float(np.mean(v)),
            p95_ms=float(np.quantile(v,.95)),sources=20,passes=2) for c,v in cells.items()}
            for cond,cells in values.items()}))


def bootstrap_metrics(matrix, draws):
    import numpy as np
    v=matrix[draws].sum(axis=1).astype(float)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.column_stack([2*v[:,0]/(v[:,1]+v[:,2]),v[:,0]/v[:,2],v[:,0]/v[:,1],
            *[v[:,i+1]/v[:,i] for i in (3,5,7,9)],v[:,2]-v[:,0],v[:,1]-v[:,0]])


def summarize(a,rows):
    import io
    import numpy as np
    from rev4.icdar_transfer import rates,vector
    matrices={};scores={};intervals={};comparisons={};timings={}
    keys=['hmean_pp','precision_pp','recall_pp','recall_lt4_pp','recall_4to8_pp',
          'recall_8to16_pp','recall_ge16_pp','fp_count','fn_count']
    draws=np.random.default_rng(RECIPE['bootstrap_seed']).integers(len(rows),size=(2000,len(rows)))
    def ci(v,absolute=False):
        result={}
        for i,key in enumerate(keys):
            values=v[:,i][np.isfinite(v[:,i])]*(100 if i < 7 else 1)
            result[key]=dict(ci95=np.quantile(values,[.025,.975]).tolist() if len(values) else None,
                valid_replicates=len(values),absolute=absolute)
        return result
    for name in GROUPS:
        for cond,cells in read_json(a.output/'latency'/(name+'.json'))['summary'].items():
            timings.setdefault(cond,{}).update(cells)
    for condition in RECIPE['conditions']:
        scores[condition]={};intervals[condition]={};comparisons[condition]={};boots={}
        for cell in CELLS:
            records=[read_json(target(a,cell,condition,r['source_image_id'])) for r in rows]
            for r,record in zip(rows,records):validate_record(record,a,cell,condition,r)
            matrix=np.asarray([vector(r['result']) for r in records],dtype=np.int64)
            require(matrix.shape == (3263,11),'Incomplete TEST source coverage')
            matrices[condition+'__'+cell.replace('/','__')]=matrix
            scores[condition][cell]=rates(matrix.sum(axis=0))
            boots[cell]=bootstrap_metrics(matrix,draws)
            intervals[condition][cell]=ci(boots[cell],absolute=True)
        for baseline in CELLS:
            comparisons[condition][baseline]={cell:ci(boots[cell]-boots[baseline]) for cell in CELLS}
    paired={cell:ci(bootstrap_metrics(matrices['lr2__'+cell.replace('/','__')],draws)-
                   bootstrap_metrics(matrices['clean__'+cell.replace('/','__')],draws)) for cell in CELLS}
    result=dict(recipe=RECIPE,identity_sha256=a.digest,scores=scores,absolute_ci=intervals,
        comparisons=comparisons,lr2_minus_clean=paired,latency=timings,
        split_recovery=read_json(a.output/'prepared/split_recovery.json'),
        no_training=True,no_test_tuning=True,no_unseen_holdout_claim=True)
    save_json(a.output/'results/textocr_test_summary.json',result)
    buffer=io.BytesIO();np.savez_compressed(buffer,source_ids=np.asarray([r['source_image_id'] for r in rows]),**matrices)
    write_bytes(a.output/'results/source_counts.npz',buffer.getvalue())
    lines=['# Historical internal TextOCR TEST: frozen Clean/LR2 evaluation','',RECIPE['disclosure'],'',
        'No training, checkpoint selection, threshold/scorer fitting or method selection on TEST.',
        'GT and ROI follow the unchanged historical shared evaluator; synthetic mixed images are not used.',
        'Tiny bins use GT y-extent mapped to native LR2, held fixed for all input branches.','',
        '| Condition | Pipeline | P % | R % | H % | TP | FP | FN | R <4 % | Median ms |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for condition in RECIPE['conditions']:
        for cell in CELLS:
            v=scores[condition][cell];tiny=v['bins'][0]['recall']
            tr='N/A' if tiny is None else f'{100*tiny:.2f}'
            lines.append(f'| {condition} | {cell} | {100*v["precision"]:.2f} | {100*v["recall"]:.2f} | {100*v["hmean"]:.2f} | {v["tp"]} | {v["fp"]} | {v["fn"]} | {tr} | {timings[condition][cell]["median_ms"]:.1f} |')
    lines+=['','## Prespecified primary comparison: ASF + EDSR + Q versus B1','',
            '| Condition | Metric | Delta | Paired source 95% CI |','|---|---|---:|---|']
    for condition in RECIPE['conditions']:
        new=scores[condition]['ASF/edsr_x2/Q'];old=scores[condition]['B1/native/F']
        for key,metric in [('hmean_pp','hmean'),('precision_pp','precision'),('recall_pp','recall'),('fp_count','fp'),('fn_count','fn')]:
            delta=(new[metric]-old[metric])*(100 if key.endswith('_pp') else 1)
            lo,hi=comparisons[condition]['B1/native/F']['ASF/edsr_x2/Q'][key]['ci95']
            lines.append(f'| {condition} | {key} | {delta:+.3f} | [{lo:+.3f}, {hi:+.3f}] |')
        lohi=comparisons[condition]['B1/native/F']['ASF/edsr_x2/Q']['recall_lt4_pp']['ci95']
        if lohi is not None:
            delta=100*(new['bins'][0]['recall']-old['bins'][0]['recall']);lo,hi=lohi
            lines.append(f'| {condition} | recall_lt4_pp | {delta:+.3f} | [{lo:+.3f}, {hi:+.3f}] |')
    lines+=['','2,000 paired-source bootstrap replicates, seed20261107. Absolute and all paired P/R/H/FP/FN/size-bin CIs in JSON.',
        'These intervals exclude training-seed variation, repeated development selection and historical/pretraining exposure.',
        'Hardware and Slurm allocation are recorded in runtime.json; do not infer hardware from other jobs.',
        'Fixed B0 .30/.45 epsilon.005 and common .40/.60 epsilon.01 are both reported; Q/RAW cutoffs stay frozen.',
        'All negatives and tradeoffs must be reported without test-driven retuning.']
    write_text(a.output/'results/textocr_test_report.md','\n'.join(lines)+'\n')
    save_json(a.output/'results/complete.json',dict(status='PASS',sources=len(rows),cells=len(CELLS),
        identity_sha256=a.digest,report_sha256=sha256(a.output/'results/textocr_test_report.md'),
        summary_sha256=sha256(a.output/'results/textocr_test_summary.json'),no_training=True,no_test_tuning=True))


def run(a):
    import torch
    import PIL
    from rev4.edsr import EDSR
    from rev4.quality_combo import frozen_model
    from rev4.textocr_test_data import recover,audit_images
    require(PIL.__version__=='11.3.0' and torch.cuda.is_available() and torch.cuda.device_count()==1,
            'Require audited Pillow and exactly one allocated GPU')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    save_json(a.output/'runtime.json',dict(slurm_job_id=os.environ['SLURM_JOB_ID'],
        slurm_node=os.environ.get('SLURMD_NODENAME'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu_name=torch.cuda.get_device_name(0),gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        torch=torch.__version__,pillow=PIL.__version__,matmul_tf32=False,cudnn_tf32=True,
        nvidia_smi=subprocess.check_output(['nvidia-smi','-L'],text=True)))
    rows,recovery=recover(a)
    audit_images(a,rows)
    print('PASS TEST recovery, TRAIN/VAL byte checks, source/SHA disjointness, EXIF and image hashes',flush=True)
    scorer=frozen_model(a.repo)
    sr=EDSR().float().eval().requires_grad_(False)
    sr.load_state_dict(torch.load(a.edsr_weight,map_location='cpu',weights_only=True),strict=True);sr.to('cuda:0')
    policy=read_json(a.evaluation_protocol)
    (a.output/'results').mkdir(exist_ok=True)
    preflight(a,rows,sr,scorer,policy)
    for name in GROUPS:evaluate_group(a,name,rows,sr,scorer,policy)
    # Recompute source hashes before completion; frozen reports are never silently amended.
    from submit_textocr_test import context,verify
    final=context();verify(final)
    require(final.signature==a.signature,'Source/data/config identity changed during TEST run')
    from rev4.textocr_test_data import TEST_NAME
    require(sha256(a.output/'prepared'/TEST_NAME)==recovery['test_sha256'],'Recovered TEST manifest changed')
    save_json(a.output/'final_identity_audit.json',dict(status='PASS',identity_sha256=a.digest,
        recovered_test_sha256=recovery['test_sha256'],inputs_and_code_unchanged=True))
    summarize(a,rows)
