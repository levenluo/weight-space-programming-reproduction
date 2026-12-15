"""Validate all frozen E5 transfer episodes before producing paired summaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_run(folder, expected_evaluator, sticky):
    result = json.loads((folder/'result.json').read_text())
    contract = result['contract']
    assert result['status'] == 'COMPLETE_INDEPENDENT_REPLAY' and result['n'] == 1000
    assert contract['evaluator_sha256'] == expected_evaluator
    assert contract['sticky_action_prob'] == sticky and contract['seed'] == 202611030
    assert contract['episodes'] == 1000 and contract['max_steps'] == 10000 and contract['minatar'] == '1.0.15'
    assert sha(folder/'episodes.jsonl') == result['episodes_sha256']
    assert sha(folder/'network.npz') == contract['network_sha256']
    rows = [json.loads(line) for line in (folder/'episodes.jsonl').read_text().splitlines()]
    assert len(rows) == 1000 and {r['episode'] for r in rows} == set(range(1000))
    rows.sort(key=lambda r: r['episode'])
    for i, row in enumerate(rows):
        assert row['env_seed'] == 202611030+i and row['action_seed'] == 203611030+i
        assert 1 <= row['steps'] <= 10000 and math.isfinite(row['score'])
        assert bool(row['capped']) == (not bool(row['terminal']))
        if row['capped']: assert row['steps'] == 10000
    scores = [row['score'] for row in rows]
    mean, se = statistics.mean(scores), statistics.stdev(scores)/math.sqrt(1000)
    assert abs(mean-result['mean']) < 1e-10 and abs(se-result['se']) < 1e-10
    assert sum(r['capped'] for r in rows) == result['capped_episodes']
    return result, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    protocol = a.workspace/'protocols/e5_transfer_v1.json'
    assert sha(protocol) == '3db2d0e9b30b61adae6ce6b35d739616a4042a33a25f4dc1f0ea331c97939225'
    frozen = json.loads(protocol.read_text())
    completion = json.loads((a.results/'TRANSFER_COMPLETE.json').read_text())
    assert completion['status'] == 'ALL_SETTINGS_EVALUATED' and completion['protocol_sha256'] == sha(protocol)
    assert completion['network_setting_pairs'] == 18 and completion['episodes'] == 18000
    rows = []
    for network in frozen['networks']:
        base = a.workspace/network['baseline_result_path']
        baseline, original = read_run(base, frozen['parent_evaluator_sha256'], .1)
        assert baseline['episodes_sha256'] == network['baseline_episodes_sha256']
        assert baseline['contract']['network_sha256'] == network['baseline_network_sha256']
        for setting in frozen['settings']:
            folder = a.results/setting['id']/network['id']
            result, scores = read_run(folder, frozen['evaluator_sha256'], setting['sticky_action_prob'])
            assert baseline['game'] == result['game'] == result['contract']['game'] == network['game']
            reconstruction = json.loads((folder/'reconstruction.json').read_text())
            assert not reconstruction['errors'] and reconstruction['answer_sha256'] == network['answer_sha256']
            with np.load(base/'network.npz') as left, np.load(folder/'network.npz') as right:
                assert set(left.files) == set(right.files)
                assert all(np.array_equal(left[key], right[key]) for key in left.files)
            diff = [new-old for new, old in zip(scores, original)]
            gain, se = statistics.mean(diff), statistics.stdev(diff)/math.sqrt(1000)
            rows.append({'id': network['id'], 'game': network['game'], 'repetition': network['repetition'],
                'setting': setting['id'], 'sticky_action_prob': setting['sticky_action_prob'],
                'mean': result['mean'], 'se': result['se'], 'baseline_mean': baseline['mean'],
                'paired_difference': gain, 'paired_se': se, 'paired_approx95': [gain-1.96*se, gain+1.96*se],
                'capped': result['capped_episodes'], 'episodes_sha256': result['episodes_sha256']})
    groups = []
    for game in frozen['games']:
        for setting in frozen['settings']:
            values = [r['mean'] for r in rows if r['game'] == game and r['setting'] == setting['id']]
            assert len(values) == 3
            groups.append({'game': game, 'setting': setting['id'], 'editor_runs': 3,
                'descriptive_mean': statistics.mean(values), 'range': [min(values), max(values)]})
    with a.output.open('x', encoding='utf-8') as f:
        json.dump({'status': 'ALL_TRANSFER_RESULTS_VERIFIED', 'protocol_sha256': sha(protocol),
            'network_setting_pairs': len(rows), 'rows': rows, 'across_editors': groups,
            'scope': 'Environment-setting transfer of all nine fixed networks; paired intervals are within-network episode uncertainty, not editor uncertainty; no PPO comparator'}, f, indent=2)


if __name__ == '__main__': main()
