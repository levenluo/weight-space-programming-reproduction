"""Frozen numerical network evaluation. No chemistry or target outputs in inference."""
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from runtime import load_candidate

ROOT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
canonical_sha=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def write_new(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2)


@torch.inference_mode()
def batch_generate(cpu,gpu,metadata,cases,folder,identity,prefix_steps):
    expected=dict(identity,case_content_sha256=canonical_sha(cases),n_inputs=len(cases),
                  prefix_steps=prefix_steps)
    if folder.exists():
        # Only a hash-verified completed batch may be reused. A partial attempt
        # requires reconciliation; never overwrite it or restart it implicitly.
        complete=folder/'COMPLETED.sha256'
        assert complete.exists(),'Partial batch preserved; reconcile before resumption: '+str(folder)
        assert sha(folder/'RESULT.json')==complete.read_text().strip()
        saved=json.loads((folder/'RESULT.json').read_text())
        assert saved['identity']==expected
        assert len(saved['rows'])==len(cases)
        assert [r['uuid'] for r in saved['rows']]==[r['uuid'] for r in cases]
        assert all(a['input_smiles']==b['input_smiles'] for a,b in zip(saved['rows'],cases))
        return saved
    folder.mkdir(parents=True,exist_ok=False)
    write_new(folder/'IDENTITY.json',expected)
    capacity,output_limit,tick_limit,eos,blank,padding=metadata['protocol'].tolist()
    encoded=torch.zeros((len(cases),capacity+1),dtype=torch.float32)
    for i,case in enumerate(cases):
        raw=case['input_smiles'].encode('utf-8')
        encoded[i,:capacity]=torch.tensor(list(raw[:capacity])+[padding]*(capacity-min(capacity,len(raw))),dtype=torch.float32)
        encoded[i,capacity]=len(raw)
    a,am=cpu.initialize(encoded)
    gpu_input=encoded.cuda()
    b,bm=gpu.initialize(gpu_input)
    parity=torch.equal(a,b.cpu()) and torch.equal(am,bm.cpu())
    for _ in range(prefix_steps):
        a,am,al=cpu(a,am)
        b,bm,bl=gpu(b,bm)
        parity=parity and torch.equal(a,b.cpu()) and torch.equal(am,bm.cpu()) and torch.equal(al,bl.cpu())
    write_new(folder/'CPU_GPU_PARITY.json',dict(status='PASS' if parity else 'FAIL',
              cases=len(cases),steps=prefix_steps,
              scope='Exact initialization and requested prefix only; not full generation equivalence'))
    assert parity,'CPU/GPU numerical prefix mismatch; no generation started'
    state,memory=gpu.initialize(gpu_input)
    outputs=[bytearray() for _ in cases]
    done=[False]*len(cases)
    rows=[None]*len(cases)
    torch.cuda.synchronize()
    started=time.monotonic()
    with (folder/'rows.jsonl').open('x') as journal:
        def finish(i,status,tick,error=None):
            row=dict(cases[i],status=status,ticks=tick,
                     batch_completion_seconds=time.monotonic()-started,raw_output='')
            if status=='GENERATED':
                try:row['raw_output']=bytes(outputs[i]).decode('utf-8',errors='strict')
                except UnicodeDecodeError as exc:row.update(status='FAILED',error=repr(exc))
            if error is not None:row['error']=error
            if row['status']!='GENERATED':
                row['partial_output_bytes_base64']=base64.b64encode(bytes(outputs[i])).decode('ascii')
            row['emitted_bytes']=len(outputs[i])
            rows[i]=row;done[i]=True
            journal.write(json.dumps(row)+'\n');journal.flush()
        for tick in range(1,tick_limit+1):
            state,memory,logits=gpu(state,memory)
            tokens=logits.argmax(dim=-1).cpu().tolist()
            for i,token in enumerate(tokens):
                if done[i] or token==blank:continue
                if token==eos:
                    if outputs[i]:finish(i,'GENERATED',tick)
                    else:finish(i,'FAILED',tick,'Neural rejection: unsupported input; count as failure.')
                elif len(outputs[i])>=output_limit:
                    finish(i,'FAILED',tick,'Output limit exceeded; count as failure.')
                elif 0<=token<=255:outputs[i].append(token)
                else:finish(i,'FAILED',tick,'Invalid output byte token')
            if all(done):break
            if tick%5000==0:
                progress=dict(batch=str(folder.relative_to(ROOT)),tick=tick,completed=sum(done),
                              total=len(cases),elapsed_seconds=time.monotonic()-started)
                (ROOT/'progress.json').write_text(json.dumps(progress,indent=2))
                print(json.dumps(progress),flush=True)
        for i in range(len(cases)):
            if not done[i]:finish(i,'FAILED',tick_limit,'Recurrent step limit exceeded; count as failure.')
    torch.cuda.synchronize()
    report=dict(status='BATCH_GENERATION_COMPLETE',identity=expected,rows=rows,
                batch_seconds=time.monotonic()-started,
                candidate_sha256=identity['checkpoint_sha256'],runtime_sha256=sha(ROOT/'runtime.py'))
    write_new(folder/'RESULT.json',report)
    with (folder/'COMPLETED.sha256').open('x') as f:f.write(sha(folder/'RESULT.json')+'\n')
    print(json.dumps({'batch':str(folder.relative_to(ROOT)),'status':'COMPLETE',
                      'cases':len(rows),'batch_seconds':report['batch_seconds']}),flush=True)
    return report

