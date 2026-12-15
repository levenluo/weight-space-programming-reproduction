"""Compute frozen paired question bootstrap; do not alter acceptance thresholds."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

path=Path(sys.argv[1])
audit=json.loads(path.read_text(encoding='utf-8-sig'))
assert audit['status']=='RAW_OUTPUTS_VERIFIED'
task=audit['task']
assert task in ('gsm8k','ifeval')
ids=[[x['id'] for x in audit['arms'][arm]['per_question']] for arm in ('base','p50c')]
assert ids[0]==ids[1]
arrays={arm:np.array([x['correct'] for x in audit['arms'][arm]['per_question']]).mean(1) for arm in ('base','p50c')}
count=len(ids[0])
assert count==(1319 if task=='gsm8k' else 541)
rng=np.random.default_rng(20261104)
boot={arm:[] for arm in ('base','p50c','effect')}
for _ in range(20):
    indices=rng.integers(0,count,size=(1000,count))
    a,b=(arrays[arm][indices].mean(1) for arm in ('base','p50c'))
    boot['base'].extend(a)
    boot['p50c'].extend(b)
    boot['effect'].extend(b-a)
ci={key:np.quantile(value,[.025,.975]).tolist() for key,value in boot.items()}
author=.533 if task=='gsm8k' else .413
lo,hi=ci['effect']
criterion='EFFECT_REPRODUCED' if lo>0 and lo<=author<=hi else ('PARTIAL_DIRECTION' if lo>0 else 'NEGATIVE')
out={'task':task,'status':'LOCAL_PAIRED_COMPLETE','criterion':criterion,'seed':20261104,'replicates':20000,'bootstrap_unit':'paired question retaining two generations','author_effect':author,'effect':float((arrays['p50c']-arrays['base']).mean()),'effect_ci95':ci['effect'],'arms':{},'audit_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'scope':'Public patch replay only; original strict baseline FAIL preserved'}
for arm in arrays:
    out['arms'][arm]={key:audit['arms'][arm][key] for key in ('correct','n','accuracy','length_capped','tokens')}
    out['arms'][arm]['ci95']=ci[arm]
print(json.dumps(out,indent=2))
