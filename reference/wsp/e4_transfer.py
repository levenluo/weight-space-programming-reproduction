"""Independent E4 evaluator using the pinned upstream Kinetix physics engine.

The author's wrapper and RNG streams were not released. This implementation
follows the released prompt, uses new declared streams, and reports that gap.
No training or parameter search is performed here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import jax
import jax.numpy as jnp
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file
from e4_weights import rounded_actor, apply_edits


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def policy(obs, weights):
    h = jax.nn.relu(obs @ weights["embed.W"] + weights["embed.b"])
    for i in range(5):
        h = jnp.tanh(h @ weights[f"actor{i}.W"] + weights[f"actor{i}.b"])
    return h @ weights["actor_head.W"] + weights["actor_head.b"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--kinetix", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--answer", type=Path)
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=202611031)
    p.add_argument("--gravity-scale", type=float, choices=(0.8, 1.0, 1.2), required=True)
    args = p.parse_args()
    assert jax.__version__ == "0.4.38", jax.__version__
    assert not jax.config.jax_enable_x64
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    src = args.source / "exp4_fix_car"
    prompt = src / "runs/oneshot_repair/reply/prompt.txt"
    answer = args.answer or src / "runs/oneshot_repair/reply/answer.md"
    base = rounded_actor(prompt.read_text(encoding="utf-8"))
    edited, edit_report = apply_edits(base, answer.read_text(encoding="utf-8"))
    if args.answer is None:
        with np.load(src / "networks/edited_actor.npz", allow_pickle=False) as reference:
            assert all(np.array_equal(edited[k], reference[k]) for k in base)
        assert not edit_report["errors"] and edit_report["statements"] == 51
    level = args.kinetix / "kinetix/levels/l/h2_car_ramp.json"
    state0, static, params = load_from_json_file(str(level))
    original_gravity = np.asarray(state0.gravity).copy()
    assert np.allclose(original_gravity, [0., -9.81], atol=1e-5)
    state0 = state0.replace(gravity=state0.gravity * args.gravity_scale)
    assert np.isfinite(np.asarray(state0.gravity)).all() and float(state0.gravity[1]) < 0
    # Only gravity changes; body geometry, joints, actuator bindings and goals
    # are unchanged. This is a legal continuous physics state parameter.
    # The prompt explicitly specifies dense scale .2; the saved level has .1.
    params = params.replace(dense_reward_scale=0.2, max_timesteps=256)
    assert static.frame_skip == 2
    assert (static.num_polygons, static.num_circles, static.num_joints, static.num_thrusters) == (12, 4, 6, 2)
    env = make_kinetix_env(ActionType.MULTI_DISCRETE, ObservationType.SYMBOLIC_FLAT,
                          None, params, static, auto_reset=False)
    obs0 = env.get_obs(state0)
    assert obs0.shape == (679,) and obs0.dtype == jnp.float32
    assert np.allclose(np.asarray(obs0)[[52, 53, 234, 235, 678]],
                       [2.8, .725, 2.5375, .735, -.981 * args.gravity_scale], atol=.001)
    np.save(out / "initial_observation.npy", np.asarray(obs0))
    contract = {"evaluator_sha256": sha(__file__), "parser_sha256": sha(Path(__file__).with_name("e4_weights.py")),
                "prompt_sha256": sha(prompt), "answer_sha256": sha(answer), "level_sha256": sha(level),
                "kinetix_revision": "80ee9c292837c825cafaf9889323fdcc212efd1b", "jax": jax.__version__,
                "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
                "numpy": np.__version__, "network_dtype": "float32; released decimal weights stored float64",
                "max_timesteps": 256, "frame_skip": 2, "dense_reward_scale": .2,
                "seed": args.seed, "episodes": args.episodes, "batch_size": args.batch_size,
                "gravity_scale": args.gravity_scale, "original_gravity": original_gravity.tolist(),
                "evaluated_gravity": np.asarray(state0.gravity).tolist(),
                "rng": "new PRNGKey(seed), fold_in(episode), split per timestep and per categorical entry",
                "difference": "author wrapper and RNG streams unavailable; independently reconstructed evaluation",
                "edit_report": edit_report}
    cp = out / "contract.json"
    if cp.exists():
        assert json.loads(cp.read_text()) == contract, "resume contract mismatch"
    else:
        save(cp, contract)

    def rollout(key, weights, greedy=False):
        # outcome: 0=timeout, 1=success, 2=red, 3=invalid.
        def body(carry):
            state, obs, key, done, outcome, total = carry
            key, action_key = jax.random.split(key)
            logits = policy(obs, weights)
            keys = jax.random.split(action_key, 6)
            logits_by_entry = [logits[a:b] for a, b in ((0, 3), (3, 6), (6, 9), (9, 12), (12, 14), (14, 16))]
            action = jnp.stack([jnp.argmax(x) if greedy else jax.random.categorical(k, x)
                                for k, x in zip(keys, logits_by_entry)])
            obs_next, state_next, reward, ended, info = env.step(key, state, action, params)
            finite = jax.tree.reduce(jnp.logical_and,
                                     jax.tree.map(lambda x: jnp.all(jnp.isfinite(x)), state_next), True)
            dense = -(info["distance"] - state.last_distance) * params.dense_reward_scale
            dense = jnp.where(state.last_distance == -1, 0., jnp.nan_to_num(dense, nan=0., posinf=0., neginf=0.))
            sparse = reward - dense
            result = jnp.where(~finite, 3, jnp.where(sparse < -.5, 2, jnp.where(info["GoalR"], 1, 0)))
            return state_next, obs_next, key, ended | ~finite, result, total + reward
        final = jax.lax.while_loop(lambda c: ~c[3], body,
                                  (state0, obs0, key, jnp.array(False), jnp.int32(0), jnp.float32(0)))
        state, obs, key, done, outcome, total = final
        return {"outcome": outcome, "length": state.timestep, "return": total,
                "body_x": state.polygon.position[5, 0], "green_x": state.circle.position[0, 0]}

    batched = jax.jit(jax.vmap(rollout, in_axes=(0, None)))
    greedy = jax.jit(lambda key, w: rollout(key, w, True))
    all_summary = {}
    for name, tensors in (("base", base), ("edited", edited)):
        weights = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in tensors.items()}
        greedy_result = {k: np.asarray(v).item() for k, v in greedy(jax.random.PRNGKey(args.seed), weights).items()}
        save(out / f"{name}_greedy.json", greedy_result)
        print(name, "GREEDY", greedy_result, flush=True)
        # No outcome is used to choose edits or parameters; failures remain results.
        path = out / f"{name}_episodes.jsonl"
        rows = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                assert row["episode"] not in rows
                rows[row["episode"]] = row
        start = time.time()
        with path.open("a", encoding="utf-8") as f:
            for first in range(0, args.episodes, args.batch_size):
                ids = list(range(first, min(first + args.batch_size, args.episodes)))
                if all(i in rows for i in ids):
                    continue
                keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(args.seed), i) for i in ids])
                result = {k: np.asarray(v) for k, v in batched(keys, weights).items()}
                for offset, episode in enumerate(ids):
                    if episode in rows:
                        continue
                    row = {"episode": episode, **{k: v[offset].item() for k, v in result.items()}}
                    f.write(json.dumps(row) + "\n")
                    rows[episode] = row
                f.flush()
                os.fsync(f.fileno())
                print(name, len(rows), "episodes", round(time.time() - start, 1), "seconds", flush=True)
        assert set(rows) == set(range(args.episodes))
        counts = {label: sum(r["outcome"] == value for r in rows.values())
                  for value, label in enumerate(("timeout", "success", "red", "invalid"))}
        all_summary[name] = {"episodes": len(rows), "counts": counts,
                             "success_rate": counts["success"] / len(rows),
                             "mean_return": float(np.mean([r["return"] for r in rows.values()])),
                             "mean_length": float(np.mean([r["length"] for r in rows.values()])),
                             "greedy": greedy_result}
    save(out / "result.json", {"status": "COMPLETE_INDEPENDENT_REPLAY", "contract": contract, "arms": all_summary})
    print(json.dumps(all_summary), flush=True)


if __name__ == "__main__":
    main()
