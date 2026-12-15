"""Validate complete generated shards and apply the approved A1 criteria.

Bootstrap units are questions, keeping repeated samples together. Intervals,
seed and replicate count are fixed here before independent model generation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

SIZES = {"math500": (500, 4, 10), "gsm8k": (1319, 2, 10), "ifeval": (541, 2, 5)}
AUTHOR_BASE = {"math500": .079, "gsm8k": .138, "ifeval": .210}
AUTHOR_DELTA = {"math500": .402, "gsm8k": .533, "ifeval": .413}
BOOTSTRAP_SEED = 20261104
BOOTSTRAP_REPLICATES = 20000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def cluster_interval(question_values):
    values = np.asarray(question_values, dtype=np.float64)
    assert values.ndim == 1 and len(values) > 1 and np.isfinite(values).all()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = []
    for start in range(0, BOOTSTRAP_REPLICATES, 250):
        indices = rng.integers(len(values), size=(min(250, BOOTSTRAP_REPLICATES-start), len(values)))
        estimates.append(values[indices].mean(axis=1))
    lo, hi = np.quantile(np.concatenate(estimates), [.025, .975])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi),
            "questions": len(values), "unit": "question", "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED, "method": "percentile cluster bootstrap"}


def collect(paths, arm, task, expected_ids):
    expected_n, samples, shards = SIZES[task]
    assert len(paths) == shards and len(set(map(str, paths))) == shards, "missing/duplicate shard paths"
    assert len(expected_ids) == expected_n
    values, seen_shards, signature, evidence = {}, set(), None, []
    for path in map(Path, paths):
        result = json.loads((path / "result.json").read_text())
        contract = json.loads((path / "contract.json").read_text())
        assert result["status"] == "COMPLETE_SHARD" and not result["invalid"]
        assert result["raw_sha256"] == sha(path / "responses.jsonl")
        assert result["contract_sha256"] == sha(path / "contract.json")
        assert contract["arm"] == arm and contract["task"] == task and contract["samples"] == samples
        shard = contract["shard"]
        assert type(shard) is int and 0 <= shard < shards and shard not in seen_shards
        assert contract["shards"] == shards
        seen_shards.add(shard)
        expected_shard_ids = expected_ids[shard::shards]
        assert contract["ids"] == expected_shard_ids, "shard order/provenance mismatch"
        current_signature = {k: v for k, v in contract.items() if k not in ("shard", "ids")}
        if signature is None:
            signature = current_signature
        assert signature == current_signature, "protocol/model differs across shards"
        raw = {}
        with (path / "responses.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                key = (row["id"], row["sample"])
                assert key not in raw and row["id"] in expected_shard_ids
                assert type(row["sample"]) is int and 0 <= row["sample"] < samples
                assert row["finish_reason"] in ("stop", "length")
                assert row["correct"] in (0, 1) and type(row["correct"]) is int
                raw[key] = row["correct"]
        assert len(raw) == len(expected_shard_ids) * samples
        per = json.loads((path / "per_problem.json").read_text())
        assert [r["id"] for r in per] == expected_shard_ids
        for row in per:
            rid = row["id"]
            assert rid not in values
            observed = [raw[(rid, i)] for i in range(samples)]
            assert row["correct"] == observed
            values[rid] = float(np.mean(observed))
        assert result["total"] == len(raw) and result["correct"] == sum(raw.values())
        evidence.append({"path": str(path), "result_sha256": sha(path / "result.json"),
                         "contract_sha256": sha(path / "contract.json")})
    assert set(values) == set(expected_ids) and seen_shards == set(range(shards))
    return values, signature, evidence


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True, help="Explicit arm -> task -> shard directory list")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert set(manifest["base"]) == set(SIZES), "all three baseline tasks are required"
    expected = {}
    for task in ("math500", "gsm8k"):
        with (args.root / f"sealed_bench/{task}.jsonl").open(encoding="utf-8") as f:
            expected[task] = [json.loads(x)["id"] for x in f]
    with (args.root / "sources/google_ifeval_e6890f85757d/instruction_following_eval/data/input_data.jsonl").open(encoding="utf-8") as f:
        expected["ifeval"] = ["ifeval_" + str(json.loads(x)["key"]) for x in f]
    collected, baseline_tasks, effects, evidence = {}, {}, {}, {}
    for arm, tasks in manifest.items():
        assert arm in ("base", "p10c", "p25c", "p50c")
        for task, paths in tasks.items():
            values, signature, records = collect(paths, arm, task, expected[task])
            collected[arm, task] = values
            evidence[arm + "/" + task] = records
            if arm == "base":
                ci = cluster_interval([values[i] for i in expected[task]])
                baseline_tasks[task] = {**ci, "author_value": AUTHOR_BASE[task],
                                        "author_in_95ci": ci["lo"] <= AUTHOR_BASE[task] <= ci["hi"]}
    gate = {"status": "PASS" if all(x["author_in_95ci"] for x in baseline_tasks.values()) else "FAIL",
            "tasks": baseline_tasks, "manifest_sha256": sha(args.manifest), "analysis_sha256": sha(__file__),
            "evidence": {k: v for k, v in evidence.items() if k.startswith("base/")}}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "BASELINE_ALIGNMENT_GATE.json").write_text(json.dumps(gate, indent=2))
    for (arm, task), values in collected.items():
        if arm == "base":
            continue
        base = collected["base", task]
        ci = cluster_interval([values[i] - base[i] for i in expected[task]])
        # Positive improvement is required; a significant loss is never success.
        status = "PASS" if ci["lo"] > 0 and ci["lo"] <= AUTHOR_DELTA[task] <= ci["hi"] else "PARTIAL" if ci["lo"] > 0 else "NEGATIVE"
        effects[arm + "/" + task] = {**ci, "status": status,
            "author_delta": AUTHOR_DELTA[task] if arm == "p50c" else None,
            "comparison": "p50c effect criterion" if arm == "p50c" else "secondary budget arm; direction only"}
        if arm != "p50c":
            effects[arm + "/" + task]["status"] = "POSITIVE_DIRECTION" if ci["lo"] > 0 else "NEGATIVE"
    if effects:
        result = {"status": "EFFECTS_REPORTED" if gate["status"] == "PASS" else "BASELINE_MISALIGNED_NO_EFFECT_CLAIM",
                  "effects": effects, "evidence": evidence, "analysis_sha256": sha(__file__)}
        (args.output / "EFFECTS.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
