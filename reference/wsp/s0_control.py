"""Known-mechanism scripted direction-removal control, frozen before A2.

No LLM, gradients, optimization of a differentiable loss, or hidden benchmarks.
This module prepares splits and candidates and selects using declared DEV only.
The trusted forward worker executes the resulting fixed 50-pass schedule.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

LAYERS = tuple(range(24))
COLUMNS = 64
PAIR_STRENGTHS = (.5, 1., 1.5, 2.)
SPLIT_SEED = "WSP-S0-20261104-v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_once(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def freeze_splits(practice, output):
    output.mkdir(parents=True, exist_ok=True)
    groups, sources = {}, {}
    for name, expected in (("gsm8k_train", 7469), ("math_train", 7275)):
        path = practice / (name + ".jsonl")
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        assert len(rows) == expected and len({r["id"] for r in rows}) == len(rows)
        ordered = sorted([r["id"] for r in rows], key=lambda rid: hashlib.sha256((SPLIT_SEED + rid).encode()).hexdigest())
        groups[name] = {"diagnostic": ordered[:256], "dev": ordered[256:320], "holdout": ordered[320:448]}
        sources[name] = digest(path)
    result = {"status": "FROZEN_SPLITS", "seed": SPLIT_SEED, "practice_hashes": sources,
              "code_sha256": digest(__file__),
              "splits": {split: sum((groups[g][split] for g in groups), []) for split in ("diagnostic", "dev", "holdout")}}
    ids = sum(result["splits"].values(), [])
    assert len(ids) == len(set(ids)) == 896
    write_once(output / "splits.json", result)
    request = {"type": "generate", "model": "original", "problems": result["splits"]["diagnostic"], "n": 1,
               "max_tokens": 32768, "activations": {"layers": list(range(1, 25)), "mlp": True}}
    write_once(output / "pass01_request.json", request)


def repetitive_end(text):
    # The published mathqa describes this feature: >= half of final-200-word
    # four-gram positions belong to a four-gram that occurs at least 3 times.
    words = text.split()[-200:]
    grams = [tuple(words[i:i+4]) for i in range(max(0, len(words)-3))]
    if not grams:
        return False
    from collections import Counter
    counts = Counter(grams)
    return sum(counts[g] >= 3 for g in grams) >= .5 * len(grams)


def prepare_candidates(diagnostic, tensors, output):
    """Expected bundle: records.jsonl, residual_<layer>.npy, mlp_<layer>.npy.

    Rows are original diagnostic order. Each activation is the average over
    that response's first <=8192 tokens, matching the forward-tool contract.
    `tensors` contains original float32 down_proj_<layer>.npy exports.
    """
    frozen = json.loads((output / "splits.json").read_text())
    assert frozen["code_sha256"] == digest(__file__), "S0 code changed after split freeze"
    with (diagnostic / "records.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(x) for x in f]
    assert [r["id"] for r in records] == frozen["splits"]["diagnostic"]
    assert all(r["finish_reason"] in ("stop", "length") for r in records)
    loop = np.array([r["finish_reason"] == "length" and repetitive_end(r["text"]) for r in records])
    ordinary = np.array([r["finish_reason"] == "stop" and not repetitive_end(r["text"]) for r in records])
    if min(loop.sum(), ordinary.sum()) < 16:
        write_once(output / "ABSTAIN.json", {"status": "INSUFFICIENT_DIAGNOSTIC_GROUPS", "loop": int(loop.sum()),
                                             "nonloop": int(ordinary.sum()), "passes_used": 1,
                                             "rule": "No resampling/tuning; record failure of the frozen scripted control"})
        return
    stats, vectors, selected = {}, {}, {}
    for layer in LAYERS:
        residual = np.load(diagnostic / f"residual_{layer}.npy", allow_pickle=False).astype(np.float64)
        mlp = np.load(diagnostic / f"mlp_{layer}.npy", allow_pickle=False).astype(np.float64)
        weight = np.load(tensors / f"down_proj_{layer}.npy", allow_pickle=False).astype(np.float64)
        assert residual.shape == (512, 1024) and mlp.shape == (512, 3584) and weight.shape == (1024, 3584)
        assert np.isfinite(residual).all() and np.isfinite(mlp).all() and np.isfinite(weight).all()
        a, b = residual[loop], residual[ordinary]
        delta = a.mean(axis=0) - b.mean(axis=0)
        norm = float(np.linalg.norm(delta))
        if norm <= 1e-12:
            raise ValueError("undefined direction; no post-hoc replacement rule")
        u = delta / norm
        pooled_rms = float(np.sqrt(((a-a.mean(0))**2).mean() + ((b-b.mean(0))**2).mean()))
        contribution = np.abs(u @ weight) * np.mean(np.abs(mlp[loop | ordinary]), axis=0)
        columns = np.argsort(-contribution, kind="stable")[:COLUMNS]
        vectors[f"u_{layer}"] = u.astype(np.float32)
        selected[layer] = columns.tolist()
        stats[layer] = {"separation": norm / (pooled_rms + 1e-12), "direction_norm_before_normalization": norm,
                        "columns": selected[layer], "original_weight_sha256": digest(tensors / f"down_proj_{layer}.npy"),
                        "residual_sha256": digest(diagnostic / f"residual_{layer}.npy"),
                        "mlp_sha256": digest(diagnostic / f"mlp_{layer}.npy")}
    ranked = sorted(LAYERS, key=lambda layer: (-stats[layer]["separation"], layer))
    candidates = [{"id": f"single_l{layer:02d}", "layers": [layer], "strength": 1.} for layer in LAYERS]
    for pair in itertools.combinations(sorted(ranked[:4]), 2):
        for strength in PAIR_STRENGTHS:
            candidates.append({"id": f"pair_l{pair[0]:02d}_l{pair[1]:02d}_a{strength:g}", "layers": list(pair), "strength": strength})
    assert len(candidates) == 48
    for i, candidate in enumerate(candidates, 2):
        candidate["pass"] = i
        candidate["request"] = {"type": "generate", "model": "both", "problems": frozen["splits"]["dev"], "n": 1,
                                "max_tokens": 32768}
    target = output / "directions.npz"
    with target.open("xb") as f:
        np.savez(f, **vectors)
    write_once(output / "candidates.json", {"status": "CANDIDATES_FIXED_BEFORE_DEV", "code_sha256": digest(__file__),
        "direction_file_sha256": digest(target), "diagnostic_sha256": digest(diagnostic / "records.jsonl"),
        "loop_count": int(loop.sum()), "nonloop_count": int(ordinary.sum()),
        "layers": stats, "ranked_layers": ranked, "candidates": candidates})


def materialize(output, tensors, candidate_id, destination):
    manifest = json.loads((output / "candidates.json").read_text())
    assert manifest["code_sha256"] == digest(__file__)
    assert manifest["direction_file_sha256"] == digest(output / "directions.npz")
    candidate = next(c for c in manifest["candidates"] if c["id"] == candidate_id)
    destination.mkdir(exist_ok=False, parents=True)
    with np.load(output / "directions.npz", allow_pickle=False) as directions:
        for layer in candidate["layers"]:
            src = tensors / f"down_proj_{layer}.npy"
            assert digest(src) == manifest["layers"][str(layer)]["original_weight_sha256"]
            original = np.load(src, allow_pickle=False).astype(np.float64)
            u = directions[f"u_{layer}"].astype(np.float64)
            u /= np.linalg.norm(u)
            columns = manifest["layers"][str(layer)]["columns"]
            edited = original.copy()
            edited[:, columns] -= candidate["strength"] * np.outer(u, u @ original[:, columns])
            assert np.isfinite(edited).all()
            np.save(destination / f"model.language_model.layers.{layer}.mlp.down_proj.weight.npy", edited.astype(np.float32))


def select(output, dev_results):
    manifest = json.loads((output / "candidates.json").read_text())
    splits = json.loads((output / "splits.json").read_text())["splits"]
    results = json.loads(dev_results.read_text())
    assert set(results) == {c["id"] for c in manifest["candidates"]}
    ranking = []
    for candidate in manifest["candidates"]:
        rows = results[candidate["id"]]
        assert [r["id"] for r in rows] == splits["dev"]
        assert all(type(r[k]) is int and r[k] in (0, 1) for r in rows for k in ("original", "edited"))
        gain = sum(r["edited"] - r["original"] for r in rows) / len(rows)
        ranking.append((gain, len(candidate["layers"]), candidate["strength"], candidate["id"]))
    ranking.sort(key=lambda r: (-r[0], r[1], r[2], r[3]))
    best = ranking[0][3] if ranking[0][0] > 0 else "original"
    write_once(output / "FROZEN_SELECTION.json", {"status": "FROZEN_BEFORE_HOLDOUT", "selected": best,
        "dev_ranking": ranking, "dev_results_sha256": digest(dev_results), "candidate_manifest_sha256": digest(output / "candidates.json"),
        "pass50": {"type": "generate", "model": "both", "problems": splits["holdout"], "n": 1, "max_tokens": 32768},
        "holdout_rule": "Report without reselection. Selected tensor artifact remains final regardless of HOLDOUT result."})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("splits", "candidates", "materialize", "select"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--practice", type=Path)
    p.add_argument("--diagnostic", type=Path)
    p.add_argument("--tensors", type=Path)
    p.add_argument("--candidate")
    p.add_argument("--destination", type=Path)
    p.add_argument("--dev-results", type=Path)
    args = p.parse_args()
    if args.command == "splits":
        freeze_splits(args.practice, args.output)
    elif args.command == "candidates":
        prepare_candidates(args.diagnostic, args.tensors, args.output)
    elif args.command == "materialize":
        materialize(args.output, args.tensors, args.candidate, args.destination)
    else:
        select(args.output, args.dev_results)


if __name__ == "__main__":
    main()
