"""Recover the historical TEST fold; never repartition an arbitrary image list."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from lowres.common import canonical, identity, jsonl, read_json, sha256
from rev4 import require
from rev4.durable_io import save_json, write_bytes
from rev4.train_recovery import (AUDIT, AUDIT_SHA256, TEXTVQA_TRAIN_SHA256,
    TEXTOCR_TRAIN_SHA256, audited_sources, frozen_row, targets)
from rev4.training_data import LEGACY_COMMIT, TRAIN_SHA256, read_legacy_modules

VAL_SHA256 = '5cbf2230b0f83ab30816aca8afc5cb466e0b3301030ccd25d7d6d62d3136dfff'
TEST_NAME = 'manifest__test__textvqa_clean_degraded_same_textocr_word_gt.jsonl'


def audit_partitions(train, validation, test):
    """Source AND encoded-byte grouping must remain disjoint across folds."""
    groups = {}
    for name, rows, count in [('train', train, 15222), ('validation', validation, 3262), ('test', test, 3263)]:
        ids = [r['source_image_id'] for r in rows]
        require(len(rows) == count and len(set(ids)) == count, 'Wrong/duplicate membership: '+name)
        groups[name] = (set(ids), {r['clean_sha256'] for r in rows})
    for left, right in [('train','validation'), ('train','test'), ('validation','test')]:
        require(not groups[left][0] & groups[right][0], 'Source leakage: '+left+'/'+right)
        require(not groups[left][1] & groups[right][1], 'Clean SHA leakage: '+left+'/'+right)
    return dict(status='PASS', counts={k:len(v[0]) for k,v in groups.items()},
                disjoint_source_ids=True, disjoint_clean_sha256=True)


def recover(a):
    """Validate both known folds byte-for-byte before accepting historical TEST."""
    checks = [(AUDIT, AUDIT_SHA256), (a.clean_json, TEXTVQA_TRAIN_SHA256),
              (a.textocr_json, TEXTOCR_TRAIN_SHA256), (a.train_manifest, TRAIN_SHA256),
              (a.validation_manifest, VAL_SHA256)]
    for path, digest in checks:
        require(sha256(path) == digest, 'Frozen reconstruction input changed: '+str(path))
    root = a.output/'prepared'
    root.mkdir(parents=True, exist_ok=True)
    target = root/TEST_NAME
    receipt = root/'split_recovery.json'
    if receipt.exists():
        saved = read_json(receipt)
        require(saved['input_sha256'] == {str(p):d for p,d in checks}
                and saved['legacy_commit'] == LEGACY_COMMIT
                and saved['test_sha256'] == sha256(target), 'TEST recovery cache identity changed')
        rows = list(jsonl(target))
        audit_partitions(list(jsonl(a.train_manifest)), list(jsonl(a.validation_manifest)), rows)
        return rows, saved
    official = {str(r['image_id']) for r in read_json(a.clean_json)['data']}
    sources = audited_sources(AUDIT, a.clean_root, official)
    validation = {r['source_image_id']:r for r in jsonl(a.validation_manifest)}
    with TemporaryDirectory(prefix='monkey-test-recovery-') as scratch:
        legacy, full, manifest = read_legacy_modules(a.legacy_repo, Path(scratch))
        textocr, _ = manifest.normalize_textocr(read_json(a.textocr_json))
        for source, original in validation.items():
            require(canonical(frozen_row(full, manifest, textocr, sources[source])) == canonical(original),
                    'Validation reconstruction differs: '+source)
        eligible = []
        stats = Counter()
        for source, row in sources.items():
            if source not in textocr['imgs'] or not textocr['img2Anns'].get(source):
                continue
            if source in validation or targets(manifest, textocr, row, stats)[3]['valid']:
                eligible.append(dict(source_image_id=source, clean_sha256=row['clean_sha256']))
        require(len(eligible) == 21747, 'Historical eligible membership changed')
        folds = legacy.split_source_groups(eligible, dict(train=.7, validation=.15, test=.15), 42)
        require(set(folds['validation']) == set(validation), 'Historical validation fold changed')
        reconstructed_train = [frozen_row(full, manifest, textocr, sources[s]) for s in folds['train']]
        train_bytes = b''.join(canonical(r) for r in reconstructed_train)
        import hashlib
        require(hashlib.sha256(train_bytes).hexdigest() == TRAIN_SHA256, 'TRAIN reconstruction SHA differs')
        rows = [frozen_row(full, manifest, textocr, sources[s]) for s in folds['test']]
        split_audit = audit_partitions(reconstructed_train, list(validation.values()), rows)
        payload = b''.join(canonical(r) for r in rows)
        write_bytes(target, payload)
    saved = dict(status='PASS', **{k:v for k,v in split_audit.items() if k != 'status'},
        legacy_commit=LEGACY_COMMIT, input_sha256={str(p):d for p,d in checks},
        test_sha256=sha256(target), test_source_ids_sha256=identity([r['source_image_id'] for r in rows]),
        train_reconstructed_byte_identical=True, validation_rows_byte_identical=3262,
        original_test_file_available=False, original_test_sha256_known=False,
        disclosure='Recovered historical TEST membership, not a fresh split. Original TEST file SHA unavailable; '
        'TRAIN SHA and every validation row reproduced. Historical TEST exposure and upstream TextOCR TRAIN pretraining apply.')
    save_json(receipt, saved)
    return rows, saved


def audit_images(a, rows):
    from shapely.geometry import shape
    from rev4.stage_a import open_native_lr, safe_path
    records = []
    for index, row in enumerate(rows, 1):
        path = safe_path(a.clean_root, row['clean_relpath'])
        require(sha256(path) == row['clean_sha256'], 'TEST clean image SHA: '+str(path))
        with open_native_lr(path)[0] as image:
            image.load()
            require(list(image.size) == row['clean_size'] and int(image.getexif().get(274,1)) == 1,
                    'TEST clean EXIF/dimensions: '+str(path))
        require(shape(row['roi_clean']).is_valid, 'Invalid TEST ROI')
        ids = []
        for entry in row['gt_clean']['valid']+row['gt_clean']['ignored']:
            geometry = shape(entry['geometry'])
            require(geometry.is_valid and not geometry.is_empty and geometry.area > 0, 'Invalid TEST GT geometry')
            ids.append(str(entry['ann_id']))
        require(len(ids) == len(set(ids)) and row['gt_clean']['valid'], 'Duplicate/empty TEST GT')
        records.append(dict(source_image_id=row['source_image_id'], clean_relpath=row['clean_relpath'],
            clean_sha256=row['clean_sha256'], clean_size=row['clean_size'],
            valid_gt=len(row['gt_clean']['valid']), ignored_gt=len(row['gt_clean']['ignored'])))
        if index % 250 == 0: print('TEST source audit', index, '/', len(rows), flush=True)
    report = dict(status='PASS', sources=len(records), all_clean_sha256_equal=True,
        all_exif_identity=True, all_dimensions_equal=True, records=records)
    save_json(a.output/'data_audit.json', report)
    return report
