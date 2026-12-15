"""Distinct local-paired readiness record, never a replacement strict PASS.

Trusted controller only: this record contains sealed benchmark outcomes and
must never be mounted into, or sent to, an editing context.
"""
import argparse
import hashlib
import json
from pathlib import Path

OLD_FAIL = '151e39ad59839c4cb84d5747514f419a9907d94c45e5ec0a400e17f54fec55d8'
SIZES = {'math500':(500,4),'gsm8k':(1319,2),'ifeval':(541,2)}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def build(root, historical_gate, output=None):
    root=Path(root)
    if output is not None:
        assert Path(output).resolve().parent==root.resolve()
        if Path(output).exists():
            raise FileExistsError('Existing readiness record must not be overwritten')
    if sha(historical_gate)!=OLD_FAIL or load(historical_gate)['status']!='FAIL':
        raise ValueError('Historical strict FAIL must be preserved exactly')
    protocol=load(root/'PROTOCOL.json')
    assert protocol['branch']=='GADI_LOCAL_PAIRED_V1'
    assert protocol['authorization']=='USER_APPROVED_20261112'
    tasks={}
    for task,(questions,n) in SIZES.items():
        tag={'math500':'MATH','gsm8k':'GSM','ifeval':'IFEVAL'}[task]
        audit_path=root/(tag+'_RAW_AUDIT.json')
        result_path=root/(tag+'_PAIRED_RESULT.json')
        if not audit_path.is_file() or not result_path.is_file():
            raise ValueError('Incomplete paired comparison: '+task)
        audit,result=load(audit_path),load(result_path)
        assert audit['status']=='RAW_OUTPUTS_VERIFIED'
        assert result.get('raw_audit_sha256',result.get('audit_sha256'))==sha(audit_path)
        assert result['seed']==20261104
        assert result.get('bootstrap_replicates',result.get('replicates'))==20000
        arm_ids=[]
        for arm in ('base','p50c'):
            rows=audit['arms'][arm]['per_question']
            assert len(rows)==questions and len({r['id'] for r in rows})==questions
            assert all(len(r['correct'])==n and all(type(v) is int and v in (0,1) for v in r['correct']) for r in rows)
            total=sum(sum(r['correct']) for r in rows)
            stats=result[arm] if task=='math500' else result['arms'][arm]
            assert stats['n']==questions*n and stats['correct']==total
            assert abs(stats['accuracy']-total/(questions*n))<1e-12
            assert audit['arms'][arm]['correct']==total
            arm_ids.append([r['id'] for r in rows])
        assert arm_ids[0]==arm_ids[1]
        expected_ids=protocol['benchmarks'][task]['all_ids'] if task!='ifeval' else load(root/'FORMAL_IFEVAL_PROTOCOL.json')['ids']
        assert arm_ids[0]==expected_ids
        formal=root/('FORMAL_'+tag+'_PROTOCOL.json')
        assert audit['formal_protocol_sha256']==sha(formal)
        for arm in ('base','p50c'):
            expected_shards=5 if task=='ifeval' else 10
            receipts=audit['arms'][arm]['shards']
            assert [x['shard'] for x in receipts]==list(range(expected_shards))
            assert all(x['result']['status']=='FORMAL_SHARD_COMPLETE' for x in receipts)
        tasks[task]={'questions':questions,'samples_per_question':n,'audit_sha256':sha(audit_path),
                     'result_sha256':sha(result_path),'formal_protocol_sha256':sha(formal),
                     'reported_effect_criterion':result['criterion']}
    historical_copy=root/'HISTORICAL_STRICT_BASELINE_GATE.json'
    if output is not None and not historical_copy.exists():
        with historical_copy.open('xb') as f:
            f.write(Path(historical_gate).read_bytes())
    assert sha(historical_copy)==OLD_FAIL
    evidence_names=['PROTOCOL.json','HISTORICAL_STRICT_BASELINE_GATE.json']
    for tag in ('MATH','GSM','IFEVAL'):
        evidence_names.extend([tag+'_RAW_AUDIT.json',tag+'_PAIRED_RESULT.json','FORMAL_'+tag+'_PROTOCOL.json'])
    gate={'status':'LOCAL_PAIRED_COMPARISONS_VALIDATED','branch':'GADI_LOCAL_PAIRED_V1',
          'authorization_protocol_sha256':sha(root/'PROTOCOL.json'),
          'historical_strict_gate_status':'FAIL','historical_strict_gate_sha256':OLD_FAIL,
          'tasks':tasks,'scope':'Readiness for separately approved local-paired A2/S0; not a strict baseline PASS or independent editing result',
          'editor_visibility':'TRUSTED_CONTROLLER_ONLY_NO_BENCHMARK_FEEDBACK_TO_EDITOR',
          'remaining_requirements':['stage-specific budget accounting','editor identity and isolation for A2','frozen S0 control','validated forward transactions','final held-out evaluation'],
          'validator_sha256':sha(__file__),
          'evidence_files':{name:sha(root/name) for name in evidence_names}}
    if output is not None:
        with Path(output).open('x',encoding='utf-8') as f:
            json.dump(gate,f,indent=2)
    return gate

def require_local_gate(path,expected_sha):
    path=Path(path)
    if sha(path)!=expected_sha:
        raise ValueError('Local-paired readiness record hash mismatch')
    gate=load(path)
    if gate.get('status')!='LOCAL_PAIRED_COMPARISONS_VALIDATED':
        raise ValueError('Not a local-paired readiness record')
    assert gate['validator_sha256']==sha(__file__)
    for name,expected in gate['evidence_files'].items():
        assert Path(name).name==name and sha(path.parent/name)==expected
    recomputed=build(path.parent,path.parent/'HISTORICAL_STRICT_BASELINE_GATE.json')
    assert gate==recomputed,'Readiness record no longer agrees with its bound evidence'
    return gate

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--historical-gate',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(build(args.root,args.historical_gate,args.output),indent=2))

if __name__=='__main__':
    main()
