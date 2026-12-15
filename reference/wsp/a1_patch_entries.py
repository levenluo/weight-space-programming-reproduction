"""Export changed checkpoint entries and verify that the records replay exactly."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import st_numpy


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def export_tensor(run, directory, i, tensor, old, new):
    name = tensor["name"]
    assert digest(old) == tensor['base_sha256'] and digest(new) == tensor['edited_sha256']
    old, new = old.ravel(), new.ravel()
    indices = np.flatnonzero(old != new).astype('<u4')
    assert len(indices) == tensor['changed_entries'] and old.size < 2**32
    path = directory / f'{i:02d}.npz'
    np.savez_compressed(path, flat_index=indices, old_bf16_bits=old[indices], new_bf16_bits=new[indices])
    with np.load(path, allow_pickle=False) as entries:
        replay = old.copy()
        index = entries['flat_index']
        assert np.array_equal(index, indices)
        assert np.array_equal(replay[index], entries['old_bf16_bits'])
        replay[index] = entries['new_bf16_bits']
        assert digest(replay) == tensor['edited_sha256']
    return {'name':name,'shape':tensor['shape'],'file':str(path.relative_to(run)),
                    'changed':len(indices),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def export_arm(root, run, arm):
    source = root.parent / 'sources/lm_understand-logs/exp8_math/runs' / arm / 'edit'
    manifest = json.loads((source / 'manifest.json').read_text())
    base = root / 'models/qwen35_08b_text_base/model.safetensors'
    edited = root / f'models/qwen35_08b_text_{arm}/model.safetensors'
    directory = run / arm
    directory.mkdir()
    records = []
    for i, tensor in enumerate(manifest['tensors']):
        name = tensor['name']
        base_dtype, old = st_numpy.load(str(base), [name])[name]
        edit_dtype, new = st_numpy.load(str(edited), [name])[name]
        assert base_dtype == edit_dtype == 'BF16'
        assert list(old.shape) == list(new.shape) == tensor['shape']
        records.append(export_tensor(run, directory, i, tensor, old, new))
    assert sum(row['changed'] for row in records) == manifest['changed_entries_total']
    return records


if __name__ == '__main__':
    root, run = Path(os.environ['ROOT']), Path(os.environ['RUN'])
    arms = {arm:export_arm(root,run,arm) for arm in ('p10c','p25c','p50c')}
    with (run/'ENTRIES.json').open('x') as f:
        json.dump({'status':'ALL_CHANGED_ENTRIES_REPLAYED','index_order':'C-order flat index, zero based',
                   'value_format':'Raw BF16 bit patterns','arms':arms}, f, indent=2)
