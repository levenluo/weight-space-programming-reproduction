"""CPU reconstruction for the approved, separate GADI_LOCAL_PAIRED_V1 branch."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
sys.path.insert(0, str(RUN / 'code'))
import st_numpy as S
import numpy as np
import apply_edit as A

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8388608), b''):
            h.update(b)
    return h.hexdigest()

def main():
    original = ROOT / 'a1_patch_inputs_v1/inputs/model.safetensors'
    assert sha(original) == '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'
    expected = {
        'base': '68194c7beef8da37beaddb33b02a3b076f0930d81b55808be59998ba10cfc9fb',
        'p10c': '38fc505e4700ecf4ab8860ebb8ccbc2ab6ccb1bf1063c9b77ea242e850fcc26e',
        'p25c': 'c0a761e7d5a0d2bf9d053d4bf5fcd25b764d74fd9507704652eed49ec3511b1b',
        'p50c': 'b42d767992c3421943a54d047d8e22d7524c045cd00f550ec177dafa5015d1d6'}
    all_t = S.load(str(original))
    base = {k: v for k, v in all_t.items() if k.startswith('model.language_model.') or k == 'lm_head.weight'}
    assert len(base) == 320
    del all_t
    results = {}
    for arm, target_sha in expected.items():
        target = RUN / 'models' / arm
        target.mkdir(parents=True, exist_ok=False)
        for f in (RUN / 'config').iterdir():
            shutil.copyfile(f, target / f.name)
        current = dict(base)
        if arm != 'base':
            edit = ROOT / 'a1_patch_inputs_v1/inputs' / arm
            manifest = json.loads((edit / 'manifest.json').read_text())
            with np.load(edit / 'edit.npz', allow_pickle=False) as z:
                for i, t in enumerate(manifest['tensors']):
                    dt, bits = base[t['name']]
                    assert dt == 'BF16'
                    assert hashlib.sha256(bits.tobytes()).hexdigest() == t['base_sha256']
                    new = A.rebuild(bits, t, z, i)
                    assert hashlib.sha256(new.tobytes()).hexdigest() == t['edited_sha256']
                    assert np.count_nonzero(new != bits) == t['changed_entries']
                    current[t['name']] = (dt, new)
        S.save(str(target / 'model.safetensors'), current, {'format': 'pt'})
        actual = sha(target / 'model.safetensors')
        assert actual == target_sha, (arm, actual, target_sha)
        results[arm] = {'sha256': actual, 'files': {p.name: sha(p) for p in target.iterdir()}}
        print(arm, actual, flush=True)
    (RUN / 'PREPARED.json').write_text(json.dumps({'status':'PASS', 'job':os.environ.get('PBS_JOBID'), 'models':results}, indent=2))

if __name__ == '__main__':
    main()
