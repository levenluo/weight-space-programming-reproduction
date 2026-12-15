"""Compare original/fixed bound in FP32 and FP64; preserve all traces."""
import copy,hashlib,json,os,time
from pathlib import Path
import torch
import constructor_old,constructor_fixed
from runtime import load_candidate
ROOT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
@torch.inference_mode()
def trace(model,encoded,cases,bound):
    d=model.dims;X=d[1]+d[2]+d[4]
    gate=model.c4.weight[:,X:]==bound
    assert (gate.sum(dim=1)==1).all()
    gate_ids=gate.to(torch.int64).argmax(dim=1)
    capture={}
    def save_f(module,args,out):capture['f']=torch.relu(out)
    def save_g(module,args,out):capture['g']=torch.relu(out);capture['x']=args[0]
    h1=model.c3.register_forward_hook(save_f);h2=model.c4.register_forward_hook(save_g)
    s,m=model.initialize(encoded);rows=[];first_leak=None
    for step in range(1,101):
        s,m,l=model(s,m)
        leak=(capture['f'][:,gate_ids]==0)&(capture['g']>0)
        if leak.any() and first_leak is None:
            i,k=leak.nonzero()[0].tolist();w=model.c4.weight[k,:X];indices=w.nonzero().flatten().tolist()
            first_leak=dict(step=step,index=i,uuid=cases[i]['uuid'],unit=k,edge=int(gate_ids[k]),gate=float(capture['f'][i,gate_ids[k]]),activation=float(capture['g'][i,k]),bias=float(model.c4.bias[k]),inputs=[dict(index=j,coefficient=float(w[j]),value=float(capture['x'][i,j])) for j in indices])
        rows.append(dict(step=step,state_max=float(s.abs().max()),memory_max=float(m.abs().max()),finite=bool(torch.isfinite(s).all() and torch.isfinite(m).all() and torch.isfinite(l).all()),inactive_positive_units=int(leak.sum()),tokens=l.argmax(-1).tolist()))
    h1.remove();h2.remove()
    return dict(first_inactive_gate_leak=first_leak,trace=rows,all_finite=all(x['finite'] for x in rows),max_state=max(x['state_max'] for x in rows),max_memory=max(x['memory_max'] for x in rows))
@torch.inference_mode()
def main():
    started=time.monotonic();torch.set_num_threads(1)
    assert torch.cuda.device_count()==0
    run=json.loads((ROOT/'RUN.json').read_text());oldpath=Path(run['models'][0]['checkpoint'])
    assert sha(oldpath)==run['models'][0]['checkpoint_sha256']
    frozen,meta=load_candidate(oldpath)
    rebuilt,rebuilt_meta=constructor_old.build_model(capacity_bytes=1024,atoms_per_side=64)
    assert all(torch.equal(v,rebuilt.state_dict()[k]) for k,v in frozen.state_dict().items()),'Source must exactly reproduce original weights'
    fixed,fixed_meta=constructor_fixed.build_model(capacity_bytes=1024,atoms_per_side=64)
    assert fixed.dims==frozen.dims and fixed_meta['protocol'].tolist()==meta['protocol'].tolist()
    changes={k:dict(changed=int((v!=frozen.state_dict()[k]).sum()),max_abs=float((v-frozen.state_dict()[k]).abs().max())) for k,v in fixed.state_dict().items() if not torch.equal(v,frozen.state_dict()[k])}
    assert set(changes)<= {'r3.weight','r3.bias','c4.weight','c4.bias','w3.weight','w3.bias'}
    del rebuilt
    cases=json.loads((ROOT/'inputs.json').read_text())[:25];encoded=torch.zeros((25,1025))
    for i,c in enumerate(cases):
        raw=c['input_smiles'].encode();encoded[i,:len(raw)]=torch.tensor(list(raw));encoded[i,1024]=len(raw)
    results={}
    for label,model,bound in [('original',frozen,65536),('repair',fixed,131072)]:
        for dtype in [torch.float32,torch.float64]:
            key=label+'_'+str(dtype).split('.')[-1];net=copy.deepcopy(model).to(dtype=dtype)
            results[key]=trace(net,encoded.to(dtype),cases,bound);del net
            print(json.dumps({key:{k:v for k,v in results[key].items() if k!='trace'}}),flush=True)
    candidate=ROOT/'round2_c1024_n64_bound131072.pt'
    assert not candidate.exists();torch.save(dict(state_dict=fixed.state_dict(),metadata=fixed_meta),candidate)
    loaded,_=load_candidate(candidate);assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in fixed.state_dict().items())
    old_leaks=all(results['original_'+d]['first_inactive_gate_leak'] is not None for d in ['float32','float64'])
    repaired=all(results['repair_'+d]['first_inactive_gate_leak'] is None and results['repair_'+d]['all_finite'] for d in ['float32','float64'])
    report=dict(status='CPU_GATE_LEAK_REPRODUCED_REPAIR_PREFIX_PASS' if old_leaks and repaired else 'CPU_DIAGNOSTIC_INCONCLUSIVE_PRESERVE',pbs_job=os.environ.get('PBS_JOBID'),original_checkpoint_sha256=sha(oldpath),runtime_sha256=sha(ROOT/'runtime.py'),inputs_sha256=sha(ROOT/'inputs.json'),old_constructor_sha256=sha(ROOT/'constructor_old.py'),fixed_constructor_sha256=sha(ROOT/'constructor_fixed.py'),candidate_file=candidate.name,candidate_sha256=sha(candidate),candidate_bytes=candidate.stat().st_size,parameters=sum(p.numel() for p in fixed.parameters()),changed_tensors=changes,changed_parameters=sum(x['changed'] for x in changes.values()),results=results,seconds=time.monotonic()-started,scope='CPU first100 step diagnostic on exposed25 inputs only. New weights; not task accuracy, GPU parity, or full trace proof.')
    with (ROOT/'RESULT.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)
if __name__=='__main__':main()
