"""Independent ledger validation for E4 base/edited paired evaluation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(success, n):
    z=1.96; p=success/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,mid-half), min(1.,mid+half)]


def verify(folder, answer, *, expected_evaluator_sha256, expected_prompt_sha256):
    folder=Path(folder); result=json.loads((folder/'result.json').read_text())
    contract=json.loads((folder/'contract.json').read_text())
    assert result['status']=='COMPLETE_INDEPENDENT_REPLAY' and result['contract']==contract
    assert contract['answer_sha256']==sha(answer)
    assert contract['prompt_sha256']==expected_prompt_sha256
    assert contract['evaluator_sha256']==expected_evaluator_sha256
    assert contract['seed']==202611031 and contract['episodes']==1024 and contract['batch_size']==32
    assert contract['max_timesteps']==256 and contract['frame_skip']==2 and contract['dense_reward_scale']==.2
    assert contract['kinetix_revision']=='80ee9c292837c825cafaf9889323fdcc212efd1b'
    assert contract['jax']=='0.4.38' and contract['backend']=='cpu'
    # Parser failures are retained, but are not silently certified as a valid
    # realization of the requested patch.
    assert not contract['edit_report']['errors'], 'Edit parse failure retained; cannot certify patch'
    arms={}; ledger={}
    for arm in ('base','edited'):
        path=folder/(arm+'_episodes.jsonl')
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows)==1024 and {r['episode'] for r in rows}==set(range(1024))
        rows.sort(key=lambda r:r['episode'])
        assert all(r['outcome'] in (0,1,2,3) and 1<=r['length']<=256 for r in rows)
        assert all(math.isfinite(r[k]) for r in rows for k in ('return','body_x','green_x'))
        counts={label:sum(r['outcome']==i for r in rows) for i,label in enumerate(('timeout','success','red','invalid'))}
        summary=result['arms'][arm]
        assert summary['episodes']==1024 and summary['counts']==counts
        assert summary['success_rate']==counts['success']/1024
        assert abs(summary['mean_return']-statistics.mean(r['return'] for r in rows))<1e-9
        assert abs(summary['mean_length']-statistics.mean(r['length'] for r in rows))<1e-9
        assert summary['greedy']==json.loads((folder/(arm+'_greedy.json')).read_text())
        arms[arm]={**summary,'success_wilson95':wilson(counts['success'],1024),'episodes_sha256':sha(path)}
        ledger[arm]=[int(r['outcome']==1) for r in rows]
    diffs=[b-a for a,b in zip(ledger['base'],ledger['edited'])]
    mean=statistics.mean(diffs);se=statistics.stdev(diffs)/math.sqrt(1024)
    return {'status':'E4_PAIRED_LEDGER_VERIFIED','contract_sha256':sha(folder/'contract.json'),
        'arms':arms,'paired_success_difference':mean,'paired_se':se,
        'paired_approx95':[mean-1.96*se,mean+1.96*se] if se>0 else None,
        'paired_interval_note':'Normal approximation; no interval reported for zero empirical variance. See arm-wise Wilson intervals; all observed differences zero does not prove a zero population effect.',
        'scope':'Fixed-network paired episode uncertainty; not across-editor confidence; author RNG wrapper unavailable'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--answer',type=Path,required=True)
    p.add_argument('--evaluator-sha256',required=True);p.add_argument('--prompt-sha256',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=verify(a.folder,a.answer,expected_evaluator_sha256=a.evaluator_sha256,expected_prompt_sha256=a.prompt_sha256)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
