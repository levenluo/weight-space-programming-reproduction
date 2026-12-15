"""Read-only validation of the baseline and both auxiliary MATH patch outputs; compact evidence export."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):
            h.update(b)
    return h.hexdigest()

protocol = json.loads((root/'PROTOCOL.json').read_text())
original = json.loads((root/'FORMAL_MATH_PROTOCOL.json').read_text())
auxiliary = json.loads((root/'FORMAL_P10P25_PROTOCOL.json').read_text())
assert sha(root/'gadi_paired_math_v1.py') == original['runner_sha256']
assert sha(root/'gadi_paired_p10p25_v1.py') == auxiliary['runner_sha256']
assert sha(root/'math500.jsonl') == protocol['benchmarks']['math500']['sha256']
ids = protocol['benchmarks']['math500']['all_ids']
prepared = json.loads((root/'PREPARED.json').read_text())
report = {'status':'RAW_OUTPUTS_VERIFIED','arms':{},'original_protocol_sha256':sha(root/'FORMAL_MATH_PROTOCOL.json'),'auxiliary_protocol_sha256':sha(root/'FORMAL_P10P25_PROTOCOL.json')}
prompts = {}
for arm in ('base','p10c','p25c'):
    formal = original if arm=='base' else auxiliary
    formal_hash = report['original_protocol_sha256' if arm=='base' else 'auxiliary_protocol_sha256']
    per = {}
    tokens = cuts = correct = 0
    shards = []
    for shard in range(10):
        p = root/('math500_'+arm)/('shard_'+str(shard))
        result = json.loads((p/'RESULT.json').read_text())
        contract = json.loads((p/'contract.json').read_text())
        assert result['status'] == 'FORMAL_SHARD_COMPLETE'
        assert result['formal_protocol_sha256'] == formal_hash
        assert contract['protocol_sha256'] == sha(root/'PROTOCOL.json')
        assert contract['runner_sha256'] == formal['runner_sha256']
        assert contract['model'] == prepared['models'][arm]
        assert contract['packages'] == protocol['packages']
        if arm=='base':
            prompts[shard] = contract['prompts']
        else:
            assert contract['prompts'] == prompts[shard]
        assert 'H200' in contract['device'] and contract['arm'] == arm
        assert sha(p/'responses.jsonl') == result['raw_sha256']
        seen = set()
        shard_tokens = 0
        for line in (p/'responses.jsonl').open():
            row = json.loads(line)
            key = (row['id'],row['sample'])
            assert key not in seen
            seen.add(key)
            assert row['correct'] in (0,1)
            assert row['finish_reason'] in ('stop','length')
            per.setdefault(row['id'],[]).append(row['correct'])
            correct += row['correct']
            cuts += row['finish_reason']=='length'
            shard_tokens += row['tokens']
        assert seen == {(i,s) for i in ids[shard::10] for s in range(4)}
        assert len(seen) == result['samples'] == 200
        assert shard_tokens == result['tokens']
        tokens += shard_tokens
        shards.append({'shard':shard,'result':result,'contract_sha256':sha(p/'contract.json')})
    assert set(per)==set(ids) and all(len(v)==4 for v in per.values())
    report['arms'][arm] = {'correct':correct,'n':2000,'accuracy':correct/2000,'length_capped':cuts,'tokens':tokens,'per_question':[{'id':i,'correct':per[i]} for i in ids],'shards':shards}
print(json.dumps(report,indent=2))
