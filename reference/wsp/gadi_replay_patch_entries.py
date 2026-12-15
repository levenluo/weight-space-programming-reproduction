"""Export old/new BF16 entries directly from the verified public base and edits."""
import json
from pathlib import Path

import numpy as np
from apply_edit import rebuild
import st_numpy
from a1_patch_entries import export_tensor
from gadi_fetch_patch_inputs import check


def main(data, run):
    entries = json.loads((data/'inputs.json').read_text())
    assert json.loads((data/'INPUTS_VERIFIED.json').read_text()) == entries
    for item in entries:
        assert check(data/item['path'], item), item['path']
    arms = {}
    for arm in ('p10c','p25c','p50c'):
        directory = run / arm
        directory.mkdir()
        src = data/'inputs'/arm
        manifest = json.loads((src/'manifest.json').read_text())
        records = []
        with np.load(src/'edit.npz',allow_pickle=False) as edits:
            for i,tensor in enumerate(manifest['tensors']):
                name = tensor['name']
                dtype, old = st_numpy.load(data/'inputs/model.safetensors',[name])[name]
                assert dtype == 'BF16' and list(old.shape) == tensor['shape']
                new = rebuild(old,tensor,edits,i)
                records.append(export_tensor(run,directory,i,tensor,old,new))
        assert sum(r['changed'] for r in records) == manifest['changed_entries_total']
        arms[arm] = records
    with (run/'ENTRIES.json').open('x') as stream:
        json.dump({'status':'ALL_CHANGED_ENTRIES_REPLAYED','arms':arms,
                   'index_order':'C-order flat index, zero based','value_format':'Raw BF16 bit patterns'},stream,indent=2)


if __name__ == '__main__':
    run = Path.cwd()
    main(run.parent/'a1_patch_inputs_v1',run)
