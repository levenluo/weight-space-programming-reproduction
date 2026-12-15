"""Independent finite CPU prefix replay. No generation or scoring changes."""
import hashlib,json,os,time
from pathlib import Path
import torch
from runtime import load_candidate
ROOT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
canonical=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
@torch.inference_mode()
def main():
    started=time.monotonic();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    assert torch.cuda.device_count()==0
    contract=json.loads((ROOT/'CONTRACT.json').read_text());assert sha(ROOT/'runtime.py')==contract['runtime_sha256']
    path=Path(contract['checkpoint']);assert sha(path)==contract['checkpoint_sha256']
    assert sha(ROOT/'batches.json')==contract['batches_sha256'];batches=json.loads((ROOT/'batches.json').read_text())
    model,metadata=load_candidate(path);assert all(torch.isfinite(x).all() for x in model.state_dict().values())
    capacity,_,_,_,_,padding=metadata['protocol'].tolist();checks=[]
    with (ROOT/'PREFIX_CHECKS.jsonl').open('x') as journal:
        for batch in batches:
            cases=batch['cases'];assert canonical(cases)==batch['case_content_sha256']
            encoded=torch.zeros((len(cases),capacity+1),dtype=torch.float32)
            for i,case in enumerate(cases):
                raw=case['input_smiles'].encode('utf-8');encoded[i,:capacity]=torch.tensor(list(raw[:capacity])+[padding]*(capacity-min(capacity,len(raw))),dtype=torch.float32);encoded[i,capacity]=len(raw)
            maxima={}
            def finite(name,tensor):
                assert torch.isfinite(tensor).all(),(batch['case_content_sha256'],step,name)
                maxima[name]=max(maxima.get(name,0),float(tensor.abs().max()))
            step=0;state,memory=model.initialize(encoded);finite('state',state);finite('memory',memory)
            for step in range(1,101):
                state,memory,logits=model(state,memory);finite('state',state);finite('memory',memory);finite('logits',logits)
            result=dict(status='FINITE_INITIALIZATION_AND_100_CPU_STEPS',case_content_sha256=batch['case_content_sha256'],n=len(cases),references=batch['references'],max_abs=maxima)
            journal.write(json.dumps(result)+'\n');journal.flush();checks.append(result);print(json.dumps(dict(checked=len(checks),total=len(batches),seconds=time.monotonic()-started)),flush=True)
    out=dict(status='ALL_FROZEN_BATCH_CPU_PREFIXES_FINITE',checkpoint_sha256=contract['checkpoint_sha256'],runtime_sha256=contract['runtime_sha256'],contract_sha256=sha(ROOT/'CONTRACT.json'),batches_sha256=sha(ROOT/'batches.json'),checks=checks,unique_batches=len(checks),referenced_batches=sum(len(x['references']) for x in checks),seconds=time.monotonic()-started,torch_version=torch.__version__,visible_devices=0,pbs_job=os.environ.get('PBS_JOBID'),scope='Independent deterministic CPU prefix replay; combines with recorded CPU/GPU equality. Not a saved original-state trace or full-generation equivalence proof.')
    with (ROOT/'RESULT.json').open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
