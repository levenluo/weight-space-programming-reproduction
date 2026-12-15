"""Verify all frozen GSM8K/IFEval shards before computing paired effects."""
import hashlib
import json
from pathlib import Path
import sys

root, task = Path(sys.argv[1]), sys.argv[2]
assert task in ('gsm8k','ifeval')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):
            h.update(block)
    return h.hexdigest()

protocol=json.loads((root/'PROTOCOL.json').read_text())
formal_path=root/('FORMAL_GSM_PROTOCOL.json' if task=='gsm8k' else 'FORMAL_IFEVAL_PROTOCOL.json')
formal=json.loads(formal_path.read_text())
runner=root/('gadi_paired_gsm_v1.py' if task=='gsm8k' else 'gadi_paired_ifeval_v1.py')
assert sha(runner)==formal['runner_sha256']
ids=protocol['benchmarks'][task]['all_ids'] if task=='gsm8k' else formal['ids']
shards=10 if task=='gsm8k' else 5
assert len(ids)==(1319 if task=='gsm8k' else 541) and len(set(ids))==len(ids)
prepared=json.loads((root/'PREPARED.json').read_text())
report={'status':'RAW_OUTPUTS_VERIFIED','task':task,'formal_protocol_sha256':sha(formal_path),'arms':{}}
prompts={}
for arm in ('base','p50c'):
    per={}
    cuts=tokens=correct=0
    receipts=[]
    for shard in range(shards):
        p=root/(task+'_'+arm)/('shard_'+str(shard))
        result=json.loads((p/'RESULT.json').read_text())
        contract=json.loads((p/'contract.json').read_text())
        assert result['status']=='FORMAL_SHARD_COMPLETE'
        assert result['formal_protocol_sha256']==sha(formal_path)
        assert result['arm']==arm and result['shard']==shard
        assert contract['runner_sha256']==formal['runner_sha256']
        assert contract['protocol_sha256']==sha(root/'PROTOCOL.json')
        assert contract['model']==prepared['models'][arm]
        assert contract['packages']==protocol['packages'] and 'H200' in contract['device']
        if arm=='base':
            prompts[shard]=contract['prompts']
        else:
            assert contract['prompts']==prompts[shard]
        assert sha(p/'responses.jsonl')==result['raw_sha256']
        seen=set()
        shard_tokens=0
        for line in (p/'responses.jsonl').open():
            row=json.loads(line)
            key=(row['id'],row['sample'])
            assert key not in seen
            seen.add(key)
            assert row['task']==task and row['correct'] in (0,1)
            assert row['finish_reason'] in ('stop','length')
            per.setdefault(row['id'],[]).append(row['correct'])
            correct+=row['correct']
            cuts+=row['finish_reason']=='length'
            shard_tokens+=row['tokens']
        assert seen=={(i,s) for i in ids[shard::shards] for s in range(2)}
        assert len(seen)==result['samples']
        assert shard_tokens==result['tokens']
        tokens+=shard_tokens
        receipts.append({'shard':shard,'result':result,'contract_sha256':sha(p/'contract.json')})
    assert set(per)==set(ids) and all(len(v)==2 for v in per.values())
    report['arms'][arm]={'correct':correct,'n':2*len(ids),'accuracy':correct/(2*len(ids)),'length_capped':cuts,'tokens':tokens,'per_question':[{'id':i,'correct':per[i]} for i in ids],'shards':receipts}
print(json.dumps(report,indent=2))
