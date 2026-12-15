"""Execute the frozen all-network E5 setting transfer; no editor invocation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

root, run = Path(os.environ['ROOT']), Path(os.environ['RUN'])
inputs = root / 'independent_inputs/e5_transfer_v1'
protocol_path = inputs / 'protocol.json'
assert sha(protocol_path) == '3db2d0e9b30b61adae6ce6b35d739616a4042a33a25f4dc1f0ea331c97939225'
p = json.loads(protocol_path.read_text())
evaluator = run / 'e5_transfer.py'
assert sha(evaluator) == p['evaluator_sha256']
assert len(p['networks']) == 9 and len({n['id'] for n in p['networks']}) == 9
results = []
for network in p['networks']:
    answer = inputs / network['id'] / 'answer.md'
    assert sha(answer) == network['answer_sha256']
    for setting in p['settings']:
        out = run / setting['id'] / network['id']
        logfile = run / (setting['id'] + '_' + network['id'] + '.log')
        with logfile.open('ab') as log:
            subprocess.run([sys.executable, '-u', str(evaluator), '--source', os.environ['SRC'],
                '--output', str(out), '--game', network['game'], '--episodes', str(p['episodes_per_network_setting']),
                '--seed', str(p['seed']), '--answer', str(answer),
                '--sticky-action-prob', str(setting['sticky_action_prob'])],
                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=720)
        result = json.loads((out / 'result.json').read_text())
        reconstruction = json.loads((out / 'reconstruction.json').read_text())
        assert result['n'] == 1000 and result['status'] == 'COMPLETE_INDEPENDENT_REPLAY'
        assert not reconstruction['errors'] and reconstruction['answer_sha256'] == network['answer_sha256']
        assert result['episodes_sha256'] == sha(out / 'episodes.jsonl')
        assert result['contract']['evaluator_sha256'] == p['evaluator_sha256']
        assert result['contract']['sticky_action_prob'] == setting['sticky_action_prob']
        row = {'id': network['id'], 'setting': setting['id'], 'result': result}
        results.append(row)
        with (run / 'progress.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n'); f.flush(); os.fsync(f.fileno())
        print('COMPLETE', setting['id'], network['id'], result['mean'], flush=True)
assert len(results) == 18
with (run / 'TRANSFER_COMPLETE.json').open('x') as f:
    json.dump({'status': 'ALL_SETTINGS_EVALUATED', 'protocol_sha256': sha(protocol_path),
               'network_setting_pairs': 18, 'episodes': 18000, 'results': results}, f, indent=2)
