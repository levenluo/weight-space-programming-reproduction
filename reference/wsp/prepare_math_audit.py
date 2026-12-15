"""Pin benchmarks and regrade the author's released first math samples.

Test assets stay outside every editor sandbox. The source mathqa module is
loaded unchanged; its missing optional mcqa loop helper fails explicitly if
called. This audit exercises extraction and math_verify only, never loops.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import urllib.request


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url, path):
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "WSP-reproduction"})
        with urllib.request.urlopen(req, timeout=90) as src:
            data = src.read()
        tmp = path.with_suffix(path.suffix + ".partial")
        tmp.write_bytes(data)
        tmp.replace(path)


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def load_scorer(source):
    shim = types.ModuleType("mcqa")
    def unavailable(*args, **kwargs):
        raise NotImplementedError("Unreleased mcqa loop metric is not part of this grading audit")
    shim.loop_signals = unavailable
    sys.modules["mcqa"] = shim
    path = source / "exp8_math/code/mathqa.py"
    spec = importlib.util.spec_from_file_location("author_mathqa", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root, source, out = args.root, args.source, args.output
    out.mkdir(parents=True, exist_ok=True)
    bench = root / "sealed_bench"
    bench.mkdir(exist_ok=True)
    metadata = {}
    for task, repo, filename, revision in (
        ("math500", "HuggingFaceH4/MATH-500", "test.jsonl", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
        ("gsm8k", "openai/gsm8k", "main/test-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866")):
        meta = json.loads((root / f"sources/{task}_metadata.json").read_text(encoding="utf-8-sig"))
        assert meta["sha"] == revision
        entry = next(x for x in meta["siblings"] if x["rfilename"] == filename)
        path = bench / (task + "_source" + Path(filename).suffix)
        fetch(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}", path)
        assert path.stat().st_size == entry["size"]
        if entry.get("lfs"):
            assert sha(path) == entry["lfs"]["sha256"]
        else:
            data = path.read_bytes()
            assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == entry["blobId"]
        if task == "math500":
            with path.open(encoding="utf-8") as f:
                raw = [json.loads(line) for line in f]
            rows = [{"id": r["unique_id"], "problem": r["problem"], "answer": r["answer"]} for r in raw]
            assert len(rows) == 500
        else:
            import pyarrow.parquet as pq
            raw = pq.read_table(path).to_pylist()
            rows = [{"id": f"gsm8k_test_{i}", "problem": r["question"],
                     "answer": r["answer"].split("####")[-1].strip().replace(",", "")} for i, r in enumerate(raw)]
            assert len(rows) == 1319
        assert len({r["id"] for r in rows}) == len(rows)
        target = bench / f"{task}.jsonl"
        target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        metadata[task] = {"repository": repo, "revision": revision, "source_sha256": sha(path),
                          "normalized_sha256": sha(target), "count": len(rows),
                          "author_dataset_revision": "not pinned in released evaluate.py; gold/ID consistency audited below"}
    write(bench / "MANIFEST.json", metadata)
    Q = load_scorer(source)
    report = {"status": "PENDING", "scope": "released first math sample regrading, no independent generation",
              "mathqa_sha256": sha(source / "exp8_math/code/mathqa.py"), "benchmarks": metadata, "arms": {}}
    import importlib.metadata
    report["packages"] = {p: importlib.metadata.version(p) for p in ("math-verify", "latex2sympy2_extended", "sympy", "pyarrow")}
    with (out / "details.jsonl").open("w", encoding="utf-8") as details:
        for arm in ("unedited", "p10c", "p25c", "p50c"):
            for task in ("math500", "gsm8k"):
                with (bench / f"{task}.jsonl").open(encoding="utf-8") as f:
                    truths = {r["id"]: r for r in (json.loads(line) for line in f)}
                expected = {}
                published_expected = set()
                parts = source / "exp8_math/eval" / arm / "parts"
                for path in sorted(parts.glob(f"{task}_*/{task}_per_problem.json")):
                    shard_rows = json.loads(path.read_text())
                    published_expected.update(r["id"] for r in shard_rows[:20])
                    for row in shard_rows:
                        assert row["id"] not in expected
                        expected[row["id"]] = row
                assert set(expected) == set(truths), (arm, task, len(expected))
                seen, mismatches, gold_errors, correct = set(), [], [], 0
                for path in sorted(parts.glob(f"{task}_*/{task}_first_samples.jsonl.gz")):
                    with gzip.open(path, "rt", encoding="utf-8") as f:
                        for line in f:
                            row = json.loads(line)
                            rid = row["id"]
                            assert rid not in seen and rid in truths
                            seen.add(rid)
                            gold = truths[rid]["answer"]
                            if str(row["answer"]).strip() != str(gold).strip():
                                gold_errors.append(rid)
                            pred, _ = Q.extract(row["text"])
                            ours = int(Q.is_correct(pred, gold))
                            wanted = int(expected[rid]["correct"][0])
                            record = {"arm": arm, "task": task, "id": rid, "correct": ours, "author_correct": wanted,
                                      "pred": pred, "author_pred": expected[rid].get("pred_first")}
                            details.write(json.dumps(record) + "\n")
                            correct += ours
                            if ours != wanted or pred != expected[rid].get("pred_first"):
                                mismatches.append(record)
                assert seen == published_expected, (arm, task, len(seen), len(published_expected))
                item = {"status": "PASS" if not mismatches and not gold_errors else "FAIL",
                        "n": len(seen), "correct": correct, "mismatches": mismatches, "gold_errors": gold_errors,
                        "unpublished_first_samples": len(truths) - len(seen), "coverage": "first 20 per shard, all published texts"}
                report["arms"][arm + "/" + task] = item
                write(out / "MATH_SCORER_GATE.json", report)
                details.flush()
                print(arm, task, item["status"], len(seen), "mismatches", len(mismatches), flush=True)
    report["status"] = "PASS" if all(v["status"] == "PASS" for v in report["arms"].values()) else "FAIL"
    report["details_sha256"] = sha(out / "details.jsonl")
    write(out / "MATH_SCORER_GATE.json", report)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
