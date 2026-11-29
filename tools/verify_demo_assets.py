#!/usr/bin/env python3
"""Verify the demo handoff using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args();root=args.repo.resolve()
    manifest=json.loads((root/'docs/demo/assets.json').read_text(encoding='utf-8'))
    failures=[];total=0
    for name,expected in manifest['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file():failures.append('Missing/unsafe: '+name);continue
        with p.open('rb') as stream:
            if stream.read(100).startswith(b'version https://git-lfs.github.com/spec/v1'):
                failures.append('Git LFS pointer, run git lfs pull: '+name);continue
            stream.seek(0);actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected['sha256'] or p.stat().st_size!=expected['bytes']:failures.append('SHA/size mismatch: '+name)
        total+=p.stat().st_size
    for name,pipeline in manifest['pipelines'].items():
        for field in ['config','detector_checkpoint','edsr_checkpoint','q_model','q_metadata']:
            if pipeline.get(field) and pipeline[field] not in manifest['files']:
                failures.append('Pipeline asset not covered: '+name+'/'+field)
    if failures:raise SystemExit('\n'.join(failures))
    print(f'PASS: {len(manifest["files"])} demo assets, {len(manifest["pipelines"])} pipelines, {total:,} bytes verified.')
    print('UI reference and weights only; this check does not run model inference.')


if __name__=='__main__':main()
