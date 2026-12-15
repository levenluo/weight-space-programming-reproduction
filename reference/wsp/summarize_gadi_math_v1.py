"""Recompute the preregistered paired question bootstrap from verified scores."""
import json
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
audit = json.loads((root/'MATH_RAW_AUDIT.json').read_text(encoding='utf-8-sig'))
stored = json.loads((root/'MATH_PAIRED_RESULT.json').read_text())
assert audit['status'] == 'RAW_OUTPUTS_VERIFIED'
assert [r['id'] for r in audit['arms']['base']['per_question']] == [r['id'] for r in audit['arms']['p50c']['per_question']]
means = {arm:np.array([r['correct'] for r in audit['arms'][arm]['per_question']]).mean(axis=1) for arm in ('base','p50c')}
assert all(v.shape == (500,) for v in means.values())
indices = np.random.default_rng(20261104).integers(0,500,size=(20000,500))
for arm, values in means.items():
    ci = np.quantile(values[indices].mean(axis=1),[.025,.975])
    assert np.allclose(ci,stored[arm]['ci95'],rtol=0,atol=1e-12)
    assert np.isclose(values.mean(),stored[arm]['accuracy'])
effect = means['p50c']-means['base']
ci = np.quantile(effect[indices].mean(axis=1),[.025,.975])
assert np.allclose(ci,stored['effect_ci95'],rtol=0,atol=1e-12)
assert np.isclose(effect.mean(),stored['effect'])
print(json.dumps({'status':'BOOTSTRAP_RECOMPUTED_IDENTICAL','effect':float(effect.mean()),'ci95':ci.tolist()}))
