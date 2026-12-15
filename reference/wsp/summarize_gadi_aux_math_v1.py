"""Summarize the frozen auxiliary patch comparisons without selecting a winner."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def summarize(path):
    path = Path(path)
    audit = json.loads(path.read_text(encoding='utf-8-sig'))
    assert audit['status'] == 'RAW_OUTPUTS_VERIFIED'
    assert set(audit['arms']) == {'base', 'p10c', 'p25c'}
    means = {}
    ids = None
    for arm, row in audit['arms'].items():
        current = [item['id'] for item in row['per_question']]
        assert len(current) == len(set(current)) == 500
        if ids is None:
            ids = current
        assert current == ids
        scores = np.asarray([item['correct'] for item in row['per_question']])
        assert scores.shape == (500, 4) and np.isin(scores, [0, 1]).all()
        assert row['n'] == 2000 and row['correct'] == int(scores.sum())
        assert abs(row['accuracy'] - scores.mean()) < 1e-12
        assert len(row['shards']) == 10
        assert {s['shard'] for s in row['shards']} == set(range(10))
        assert all(s['result']['status'] == 'FORMAL_SHARD_COMPLETE' for s in row['shards'])
        means[arm] = scores.mean(axis=1)
    indices = np.random.default_rng(20261104).integers(0, 500, size=(20000, 500))
    output = {
        'status': 'AUXILIARY_MATH500_LOCAL_PAIRED_COMPLETE',
        'audit_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'seed': 20261104, 'replicates': 20000,
        'bootstrap_unit': 'paired question retaining four generations',
        'scope': 'Prespecified public-patch comparisons; no independent discovery or best-arm selection',
        'interval_scope': 'Marginal 95 percent intervals; no simultaneous-coverage claim',
        'arms': {}, 'comparisons': {},
    }
    for arm, values in means.items():
        output['arms'][arm] = {k: audit['arms'][arm][k]
                               for k in ('correct', 'n', 'accuracy', 'length_capped', 'tokens')}
        output['arms'][arm]['ci95'] = np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist()
    for arm in ('p10c', 'p25c'):
        delta = means[arm] - means['base']
        output['comparisons'][arm + '_minus_base'] = {
            'effect': float(delta.mean()),
            'effect_ci95': np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist(),
        }
    return output


if __name__ == '__main__':
    print(json.dumps(summarize(sys.argv[1]), indent=2))
