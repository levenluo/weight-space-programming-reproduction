"""Verify downloaded entry records against pinned upstream manifests and output hashes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(directory, manifests):
    index = directory / 'ENTRIES.json'
    assert hashlib.sha256(index.read_bytes()).hexdigest() == '10beae334cb5df88801971b645104764b3bf6b12388823c49ff40466cf3d246d'
    summary = json.loads(index.read_text())
    assert set(summary['arms']) == {'p10c', 'p25c', 'p50c'}
    checked, pending = [], []
    for arm, rows in summary['arms'].items():
        manifest = json.loads((manifests / arm / 'manifest.json').read_text())
        assert len(rows) == manifest['changed_tensors']
        assert sum(row['changed'] for row in rows) == manifest['changed_entries_total']
        for i, (row, tensor) in enumerate(zip(rows, manifest['tensors'], strict=True)):
            assert row['name'] == tensor['name'] and row['shape'] == tensor['shape']
            assert row['changed'] == tensor['changed_entries']
            assert row['file'] == f'{arm}/{i:02d}.npz'
            path = directory / row['file']
            try:
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            except (FileNotFoundError, PermissionError):
                # Windows SCP may hold an exclusive handle while receiving a file.
                actual_hash = None
            if actual_hash != row['sha256']:
                pending.append(row['file'])
                continue
            with np.load(path, allow_pickle=False) as z:
                assert set(z.files) == {'flat_index', 'old_bf16_bits', 'new_bf16_bits'}
                indices, old, new = z['flat_index'], z['old_bf16_bits'], z['new_bf16_bits']
                assert indices.dtype == np.dtype('<u4')
                assert old.dtype == new.dtype == np.dtype('<u2')
                assert indices.shape == old.shape == new.shape == (row['changed'],)
                assert np.all(indices[1:] > indices[:-1])
                assert np.all(indices < np.prod(row['shape']))
                assert np.all(old != new)
            checked.append(row['file'])
    return {'status': 'ALL_LOCAL_FILES_VERIFIED' if not pending else 'INCOMPLETE_OR_HASH_MISMATCH',
            'verified_files': checked, 'pending_or_mismatched_files': pending,
            'scope': 'Downloaded bytes and entry schema; tensor replay was verified separately on Gadi.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('manifests', type=Path)
    args = parser.parse_args()
    result = verify(args.directory, args.manifests)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['status'] == 'ALL_LOCAL_FILES_VERIFIED' else 2)
