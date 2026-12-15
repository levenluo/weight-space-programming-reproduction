"""Frozen throughput/compatibility pilot; not a scientific efficacy result."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN / 'code'))
from prepare_math_audit import load_scorer

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, data):
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temp.replace(p)

def main():
    arm = sys.argv[1]
    assert arm in ('base', 'p50c')
    out = RUN / ('pilot_' + arm)
    out.mkdir(exist_ok=False)
    protocol = json.loads((RUN / 'PROTOCOL.json').read_text())
    assert protocol['branch'] == 'GADI_LOCAL_PAIRED_V1'
    assert protocol['authorization'] == 'USER_APPROVED_20261112'
    prepared = json.loads((RUN / 'PREPARED.json').read_text())
    assert prepared['status'] == 'PASS'
    model = RUN / 'models' / arm
    for name, digest in prepared['models'][arm]['files'].items():
        assert sha(model / name) == digest
    packages = {n:version(n) for n in protocol['packages']}
    assert packages == protocol['packages'], packages
    import torch
    assert torch.__version__ == protocol['torch_runtime_version']
    assert torch.cuda.device_count() == 1
    assert 'H200' in torch.cuda.get_device_name()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    Q = load_scorer(RUN / 'source')
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    rows = json.loads((RUN / 'samples.json').read_text())
    assert sha(RUN / 'samples.json') == protocol['samples_sha256']
    prompts = [tokenizer.apply_chat_template([{'role':'user', 'content':Q.build_prompt(r['problem'])}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
    save(out / 'contract.json', {'protocol_sha256':sha(RUN/'PROTOCOL.json'), 'runner_sha256':sha(__file__), 'arm':arm, 'model':prepared['models'][arm], 'packages':packages, 'job':os.environ.get('PBS_JOBID'), 'device':torch.cuda.get_device_name(), 'prompts':prompts})
    start = time.monotonic()
    engine = LLM(model=str(model), dtype='bfloat16', max_model_len=34816, max_num_seqs=32, gpu_memory_utilization=.75, seed=0)
    loaded = time.monotonic()
    count = tokens = 0
    with (out / 'responses.jsonl').open('x') as f:
        for task, n in [('math500',4),('gsm8k',2)]:
            indices = [i for i,r in enumerate(rows) if r['task'] == task]
            generated = engine.generate([prompts[i] for i in indices], SamplingParams(n=n, **protocol['sampling']))
            assert len(generated) == len(indices)
            for i, result in zip(indices, generated):
                assert len(result.outputs) == n
                for j, output in enumerate(result.outputs):
                    assert output.finish_reason in ('stop','length')
                    pred, _ = Q.extract(output.text)
                    rec = {'task':task,'id':rows[i]['id'],'sample':j,'text':output.text,'tokens':len(output.token_ids),'finish_reason':output.finish_reason,'pred':pred,'correct':int(Q.is_correct(pred,rows[i]['answer']))}
                    f.write(json.dumps(rec,ensure_ascii=False)+'\n')
                    f.flush()
                    os.fsync(f.fileno())
                    count += 1
                    tokens += len(output.token_ids)
    save(out / 'RESULT.json', {'status':'PILOT_COMPLETE','scope':'compatibility and throughput only; not efficacy', 'samples':count,'tokens':tokens,'load_seconds':loaded-start,'generation_scoring_seconds':time.monotonic()-loaded,'elapsed_seconds':time.monotonic()-start,'raw_sha256':sha(out/'responses.jsonl')})
    print('PILOT_COMPLETE',arm,flush=True)

if __name__ == '__main__':
    main()
