#!/usr/bin/env python3
"""Submit the locked historical internal TextOCR TEST inference-only evaluation."""
import argparse
import faulthandler
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

from lowres.common import identity,read_json,run_lock,sha256
from rev4 import require
from rev4.durable_io import save_json,storage_probe,write_text
from rev4.icdar_transfer import MODEL_HASHES,EDSR_SHA,BASE_CONFIG_SHA,ASF_CONFIG_SHA
from rev4.textocr_test import RECIPE
from rev4.textocr_test_data import AUDIT,AUDIT_SHA256,TRAIN_SHA256,VAL_SHA256,TEXTVQA_TRAIN_SHA256,TEXTOCR_TRAIN_SHA256

REPO=Path(__file__).resolve().parent
FILES=('submit_textocr_test.py','rev4/textocr_test.py','rev4/textocr_test_data.py',
       'tests/test_textocr_test.py','docs/textocr-test-v1.md')


def context():
    from submit_icdar_transfer import context as inherited_context
    from run_all import options
    a=inherited_context();old=options([])
    a.output=REPO/'.runtime/textocr_test/v1'
    a.clean_root=old.clean_root;a.validation_manifest=old.validation_manifest
    a.evaluation_protocol=REPO/'docs/handoff/textvqa_evaluation_protocol.json'
    a.train_manifest=REPO/'.runtime/rev4_b1/train_recovery/verified/manifest__train__textvqa_clean_degraded_same_textocr_word_gt.jsonl'
    a.clean_json=a.clean_root/'TextVQA_0.5.1_train.json'
    a.textocr_json=a.clean_root.parents[1]/'textocr_0_1_train_json/TextOCR_0.1_train.json'
    a.legacy_repo=REPO.parent/'MonKeyOCR-'
    sources=set(a.launch['source'])|set(FILES)|{'docs/handoff/textvqa_evaluation_protocol.json'}
    a.launch=dict(recipe=RECIPE,no_training=True,no_test_tuning=True,
        source={f:sha256(REPO/f) for f in sorted(sources)})
    return a


def verify(a):
    from rev4.training_data import LEGACY_COMMIT
    for name,path in a.weights.items():require(sha256(path)==MODEL_HASHES[name],'Checkpoint changed: '+name)
    require(sha256(a.configs['base'])==BASE_CONFIG_SHA and sha256(a.configs['ASF'])==ASF_CONFIG_SHA,
            'Frozen inference config changed')
    require(sha256(a.edsr_weight)==EDSR_SHA,'EDSR checkpoint changed')
    sources=[(AUDIT,AUDIT_SHA256),(a.train_manifest,TRAIN_SHA256),(a.validation_manifest,VAL_SHA256),
             (a.clean_json,TEXTVQA_TRAIN_SHA256),(a.textocr_json,TEXTOCR_TRAIN_SHA256)]
    for path,digest in sources:require(sha256(path)==digest,'Historical data SHA changed: '+str(path))
    revision=subprocess.check_output(['git','-C',str(a.legacy_repo),'rev-parse',LEGACY_COMMIT+'^{commit}'],text=True).strip()
    require(revision==LEGACY_COMMIT,'Historical split implementation unavailable')
    a.signature=dict(launch=a.launch,input_sha256={str(p):d for p,d in sources},legacy_commit=revision,
        checkpoint_sha256=MODEL_HASHES,edsr_sha256=EDSR_SHA,
        config_sha256={k:sha256(p) for k,p in a.configs.items()})
    a.digest=identity(a.signature)
    return a.signature


def command(a):
    cuda=a.stack/'cuda_toolkit_12_8_1__private_nvidia_conda_environment/lib'
    pillow=REPO/'.runtime/MONKEY_V2__FULL_R1_LowRes_pilot_FROZEN_v2_0/pillow-11.3.0'
    env='export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='+shlex.quote(str(pillow))
    env+=' LD_LIBRARY_PATH='+shlex.quote(str(cuda))+'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; exec '
    return ['sbatch','--parsable','--job-name=monkey_v2_textocr_test','--ntasks=1','--account=uit',
        '--partition=normal','--gres=gpu:2g.35gb:1','--qos=mig2-35','--cpus-per-task=8','--mem=40G',
        '--time=12:00:00','--chdir='+str(REPO),'--output='+str(a.output/'logs/job_%j.stdout.log'),
        '--error='+str(a.output/'logs/job_%j.stderr.log'),'--wrap',
        env+shlex.join([str(a.python),'-u',str(REPO/'submit_textocr_test.py'),'--worker'])]


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group()
    g.add_argument('--plan-only',action='store_true');g.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args();a=context()
    if args.worker:
        import fcntl
        faulthandler.enable(all_threads=True)
        require(os.environ.get('SLURM_JOB_ID'),'Require Slurm GPU allocation')
        require(read_json(a.output/'submission/launch.json')==a.launch,'Code/plan changed since submission')
        try:
            with (a.output/'worker.lock').open('a') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                verify(a)
                require(read_json(a.output/'identity.json')==a.signature,'Inputs changed after submission')
                storage_probe(a.output)
                subprocess.run([str(a.python),'-m','unittest','tests.test_textocr_test','-v'],cwd=REPO,check=True)
                from rev4.textocr_test import run
                run(a)
        except BaseException:
            write_text(a.output/f'failure_{os.environ.get("SLURM_JOB_ID")}.txt',traceback.format_exc());raise
        return
    verify(a)
    if args.plan_only:
        import json
        print(json.dumps(dict(recipe=RECIPE,output=str(a.output),identity_sha256=a.digest,sbatch=command(a)),indent=2));return
    require(sys.platform=='linux' and not os.environ.get('SLURM_JOB_ID'),'Submit from HPC login')
    with run_lock(a.output/'submission'):
        ticket=a.output/'submission/latest_job.json'
        if (a.output/'results/complete.json').exists():print('Already completed:',a.output/'results/textocr_test_report.md');return
        if ticket.exists():
            job=read_json(ticket)['job_id']
            if job in subprocess.check_output(['squeue','--me','--noheader','--format=%i'],text=True).split():
                print('Already queued/running',job);return
        signature=a.output/'identity.json'
        if signature.exists():require(read_json(signature)==a.signature,'Existing version differs; preserve it')
        storage_probe(a.output);(a.output/'logs').mkdir(parents=True,exist_ok=True)
        save_json(signature,a.signature);save_json(a.output/'submission/launch.json',a.launch)
        job=subprocess.check_output(command(a),text=True).strip().split(';')[0]
        require(job.isdecimal(),'Unexpected sbatch response')
        save_json(ticket,dict(job_id=job,identity_sha256=a.digest,no_training=True,no_test_tuning=True))
        print('Submitted TextOCR TEST inference-only job',job,'\nReport:',a.output/'results/textocr_test_report.md',flush=True)


if __name__=='__main__':main()
