"""Reconstruct literal edits without exec/eval, then independently replay MinAtar.

Author evaluation seeds/wrapper are not published: new independent episode and
action RNG streams are fixed here and recorded as a reproduction difference.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time

import numpy as np

MAPPING = {"W1": "actor/dense1/kernel", "b1": "actor/dense1/bias",
           "W2": "actor/dense2/kernel", "b2": "actor/dense2/bias",
           "W3": "actor/logits/kernel", "b3": "actor/logits/bias"}
SHAPES = {"W1": (600, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 6), "b3": (6,)}
CHANNELS = {
    "breakout": ((0,), (), (3,), (1,), (2,), ()),
    "asterix": ((0,), (1,), (3,), (), (2,), ()),
    "seaquest": ((0, 1), (5, 6, 4), (5, 6, 9), (2,), (3, 1), (7, 8)),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = literal(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, (ast.List, ast.Tuple)):
        return [literal(x) for x in node.elts]
    raise ValueError("only literal numbers/lists are allowed")


def index(node):
    if isinstance(node, ast.Tuple):
        return tuple(index(n) for n in node.elts)
    if isinstance(node, ast.Slice):
        values = [None if n is None else literal(n) for n in (node.lower, node.upper, node.step)]
        if any(x is not None and type(x) is not int for x in values):
            raise ValueError("slice indices must be integers")
        return slice(*values)
    value = literal(node)
    if type(value) is not int:
        raise ValueError("index must be integer")
    return value


def apply_edits(text):
    blocks = re.findall(r"(?ms)^```edits\s*\n(.*?)^```", text)
    if not blocks:
        raise ValueError("no edits block")
    tensors = {k: np.zeros(v, dtype=np.float32) for k, v in SHAPES.items()}
    statements, errors = 0, []
    buffer, depth = [], 0
    for line in blocks[-1].splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        buffer.append(clean)
        depth += clean.count("[") - clean.count("]")
        if depth > 0:
            continue
        expression = " ".join(buffer)
        buffer, depth = [], 0
        statements += 1
        try:
            tree = ast.parse(expression)
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
                raise ValueError("single assignment required")
            statement = tree.body[0]
            if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Subscript):
                raise ValueError("single tensor slice required")
            lhs = statement.targets[0]
            if not isinstance(lhs.value, ast.Name) or lhs.value.id not in tensors:
                raise ValueError("unknown tensor")
            values = np.asarray(literal(statement.value), dtype=np.float32)
            if not np.isfinite(values).all() or np.abs(values).max(initial=0) > 1e6:
                raise ValueError("nonfinite or out-of-range value")
            tensors[lhs.value.id][index(lhs.slice)] = values
        except Exception as ex:
            errors.append({"statement": statements, "text": expression, "error": repr(ex)})
    if buffer:
        errors.append({"text": " ".join(buffer), "error": "unterminated statement"})
    return tensors, {"statements": statements, "errors": errors}


def observation(state, game):
    x = np.zeros((10, 10, 6), dtype=np.float32)
    for target, sources in enumerate(CHANNELS[game]):
        if sources:
            x[:, :, target] = np.any(state[:, :, list(sources)], axis=-1)
    return x.reshape(600)


def logits(x, t):
    h = np.tanh(x @ t["W1"] + t["b1"])
    h = np.tanh(h @ t["W2"] + t["b2"])
    return h @ t["W3"] + t["b3"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--game", choices=list(CHANNELS), required=True)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=202611030)
    p.add_argument("--answer", type=Path)
    p.add_argument("--reconstruction-only", action="store_true")
    p.add_argument("--sticky-action-prob", type=float, choices=(0.0, 0.1, 0.25), required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    experiment = args.source / "exp5_write_from_scratch"
    answer = args.answer or experiment / "runs" / args.game / "reply" / "answer.md"
    tensors, parsing = apply_edits(answer.read_text(encoding="utf-8"))
    report = {"game": args.game, "answer_sha256": sha(answer), **parsing}
    if args.answer is None:
        with np.load(experiment / "networks" / args.game / "hand.npz", allow_pickle=False) as expected:
            report["exact_tensor_match"] = {k: bool(np.array_equal(tensors[k], expected[v])) for k, v in MAPPING.items()}
        assert not parsing["errors"] and all(report["exact_tensor_match"].values()), report
    report["nonzero_weights"] = sum(int(np.count_nonzero(t)) for t in tensors.values())
    np.savez(out / "network.npz", **{MAPPING[k]: v for k, v in tensors.items()})
    (out / "reconstruction.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("RECONSTRUCTION", json.dumps(report), flush=True)
    if args.reconstruction_only:
        return
    from minatar import Environment
    assert importlib.metadata.version("minatar") == "1.0.15"
    contract = {"game": args.game, "seed": args.seed, "episodes": args.episodes, "max_steps": 10000,
                "sticky_action_prob": args.sticky_action_prob, "action_sampling": "float64 softmax of float32 numpy network; RandomState.choice",
                "network_sha256": sha(out / "network.npz"), "evaluator_sha256": sha(__file__), "minatar": "1.0.15",
                "numpy": np.__version__, "source_seeds": "unpublished; fixed new episode RNG and independent action RNG"}
    contract_path = out / "contract.json"
    if contract_path.exists():
        assert json.loads(contract_path.read_text()) == contract, "resume protocol mismatch"
    else:
        contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    path = out / "episodes.jsonl"
    completed = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert row["episode"] not in completed
            completed[row["episode"]] = row
    start = time.time()
    with path.open("a", encoding="utf-8") as f:
        for episode in range(args.episodes):
            if episode in completed:
                continue
            env = Environment(args.game, sticky_action_prob=args.sticky_action_prob)
            env.seed(args.seed + episode)
            env.reset()
            rng = np.random.RandomState(args.seed + 1000000 + episode)
            reward_sum, terminal = 0.0, False
            for step in range(10000):
                z = logits(observation(env.state(), args.game), tensors).astype(np.float64)
                assert np.isfinite(z).all()
                weights = np.exp(z - z.max())
                action = int(rng.choice(6, p=weights / weights.sum()))
                reward, terminal = env.act(action)
                reward_sum += float(reward)
                if terminal:
                    break
            row = {"episode": episode, "env_seed": args.seed + episode, "action_seed": args.seed + 1000000 + episode,
                   "score": reward_sum, "steps": step + 1, "terminal": bool(terminal), "capped": not terminal}
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            completed[episode] = row
            if len(completed) % 25 == 0:
                print("PROGRESS", args.game, len(completed), args.episodes, flush=True)
    assert set(completed) == set(range(args.episodes))
    rewards = np.array([completed[i]["score"] for i in range(args.episodes)])
    result = {"status": "COMPLETE_INDEPENDENT_REPLAY", "game": args.game, "n": len(rewards),
              "mean": float(rewards.mean()), "se": float(rewards.std(ddof=1) / np.sqrt(len(rewards))),
              "mean_steps": float(np.mean([r["steps"] for r in completed.values()])),
              "capped_episodes": sum(r["capped"] for r in completed.values()),
              "elapsed_this_segment_seconds": time.time() - start, "episodes_sha256": sha(path), "contract": contract}
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
