"""Offline reanalysis. Only numpy and the committed records are needed."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "reference/wsp"))
from e5_replay import apply_edits, MAPPING


def check(ok, label):
    if not ok:
        raise ValueError(f"Verification failed: {label}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def paired():
    root = RESULTS / "e8"
    gate = read(root / "LOCAL_PAIRED_GATE.json")
    check(read(root / "strict-baseline.json")["status"] == "FAIL", "historical gate")
    for key, expected in gate["evidence_files"].items():
        if key not in ("HISTORICAL_STRICT_BASELINE_GATE.json", "PROTOCOL.json"):
            check(digest(root / key) == expected, key)
    base_math = None
    for tag, n, k in [("MATH", 500, 4), ("GSM", 1319, 2), ("IFEVAL", 541, 2),
                      ("AUX_MATH", 500, 4)]:
        path = root / (tag + "_RAW_AUDIT.json")
        audit = read(path)
        result = read(root / (tag + "_PAIRED_RESULT.json"))
        check(digest(path) == result.get("audit_sha256", result.get("raw_audit_sha256")), tag)
        check(audit["status"] == "RAW_OUTPUTS_VERIFIED", tag)
        arms = audit["arms"]
        baseline = arms["base"]["per_question"]
        if tag == "MATH":
            base_math = baseline
        if tag == "AUX_MATH":
            check(baseline == base_math, "shared MATH baseline")
        ids = [r["id"] for r in baseline]
        check(len(set(ids)) == len(ids) == n, tag)
        means = {}
        for arm, record in arms.items():
            q = record["per_question"]
            check([r["id"] for r in q] == ids, "pairing")
            scores = np.array([r["correct"] for r in q])
            expected = result.get("arms", result)[arm]
            check(scores.shape == (n, k) and np.isin(scores, [0, 1]).all(), arm)
            check(scores.sum() == expected["correct"] == record["correct"]
                  and expected["n"] == n*k, arm)
            means[arm] = scores.mean(axis=1)
        for arm in sorted(set(arms) - {"base"}):
            delta = means[arm] - means["base"]
            expected = (result["comparisons"][arm + "_minus_base"]
                        if tag == "AUX_MATH" else result)
            rng = np.random.default_rng(20261104)
            draws = []
            for _ in range(20):
                ix = rng.integers(0, n, size=(1000, n))
                draws.extend(delta[ix].mean(axis=1))
            ci = np.quantile(draws, [0.025, 0.975])
            np.testing.assert_allclose(ci, expected["effect_ci95"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(delta.mean(), expected["effect"], rtol=0, atol=1e-12)
            if tag != "AUX_MATH":
                check(0 < ci[0] <= result["author_effect"] <= ci[1], tag)
            print(f"{tag} {arm}: {delta.mean()*100:+.2f} pp [{ci[0]*100:.2f}, {ci[1]*100:.2f}]")


def episodes(path, n, record=None):
    if record:
        check(digest(path) == record["episodes_sha256"], path)
    data = rows(path)
    check(sorted(x["episode"] for x in data) == list(range(n)), path)
    return data


def games():
    root = RESULTS / "e4"
    records = read(root / "summary.json")["rows"]
    check(len(records) == 12, "E4")
    for r in records:
        for arm, ref in r["arms"].items():
            path = root / f"{r['editor']}_{r['gravity_scale']}_{arm}.jsonl"
            data = episodes(path, 1024, ref)
            counts = Counter(x["outcome"] for x in data)
            check([counts[i] for i in range(4)] ==
                  [ref["counts"][x] for x in ("timeout", "success", "red", "invalid")], path)
    print("E4: 24,576 records verified, including repeated controls")
    root = RESULTS / "e5"
    for game, mean in {"asterix": 53.341, "breakout": 511.334, "seaquest": 52.837}.items():
        data = episodes(root / "author" / (game+".jsonl"), 1000)
        check(sum(x["score"] for x in data) / 1000 == mean, game)
    base = {}
    for r in read(root / "independent.json")["rows"]:
        name = f"e5_{r['game']}_r{r['repetition']}"
        data = episodes(root / "sticky01" / (name+".jsonl"), 1000, r)
        check(sum(x["score"] for x in data) / 1000 == r["mean"], name)
        base[name] = data
        nets, meta = apply_edits((ROOT / "edits" / (name+".md")).read_text(encoding="utf8"))
        check(not meta["errors"] and set(nets) == set(MAPPING), name)
        check(all(np.isfinite(x).all() for x in nets.values()), name)
    transfers = read(root / "transfer.json")["rows"]
    check(len(base) == 9 and len(transfers) == 18, "E5 coverage")
    drops = 0
    for r in transfers:
        name = r["id"]
        data = episodes(root / r["setting"] / (name+".jsonl"), 1000, r)
        check(all((a["env_seed"], a["action_seed"]) == (b["env_seed"], b["action_seed"])
                  for a, b in zip(base[name], data)), name)
        check(sum(x["score"] for x in data)/1000 == r["mean"], name)
        check(sum(x["score"] for x in base[name])/1000 == r["baseline_mean"], name)
        drops += r["sticky_action_prob"] == 0.25 and r["mean"] < r["baseline_mean"]
    check(drops == 9, "E5 transfer")
    print("E5: 9 edit programs, 27,000 independent-policy episodes and 3,000 author replay episodes verified")


def chemistry():
    root = RESULTS / "chemxrg"
    for tag in ("main", "repair", "unmapped"):
        data = rows(root / (tag+".jsonl"))
        check(len({r["id"] for r in data}) == len(data), tag)
        groups = ({"main": {"n": 1024, "strict": 899, "unknown": 0}}
                  if tag == "main" else read(root / (tag+".json"))["cohorts"])
        check({x["cohort"] for x in data} == set(groups), tag)
        for name, ref in groups.items():
            c = Counter(x["passed"] for x in data if x["cohort"] == name)
            check(sum(c.values()) == ref["n"] and c[None] == ref["unknown"]
                  and c[True] == ref.get("passed", ref.get("strict")), name)
            print(f"{name}: {c[True]} pass, {c[False]} fail, {c[None]} unknown")


if __name__ == "__main__":
    for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, path = entry.split("  ", 1)
        check(digest(ROOT / path) == expected, path)
    paired()
    games()
    chemistry()
    print("Offline verification passed.")
