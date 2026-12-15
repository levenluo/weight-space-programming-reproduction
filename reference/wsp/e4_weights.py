"""Parse the complete rounded actor and the E4 literal edit language safely."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from e5_replay import literal, index

SHAPES = {"embed.W": (679, 128), "embed.b": (128,),
          **{f"actor{i}.{kind}": ((128, 128) if kind == "W" else (128,))
             for i in range(5) for kind in ("W", "b")},
          "actor_head.W": (128, 16), "actor_head.b": (16,)}


def rounded_actor(text):
    lines = text.splitlines()
    header = re.compile(r"^(embed|actor[0-4]|actor_head)\.(W|b) \((\d+)(?: x (\d+))?\), scale (1e-?\d+):")
    tensors = {}
    for i, line in enumerate(lines):
        m = header.match(line)
        if not m:
            continue
        name = m[1] + "." + m[2]
        assert name not in tensors
        shape = (int(m[3]), int(m[4])) if m[4] else (int(m[3]),)
        assert shape == SHAPES[name]
        if len(shape) == 2:
            rows = []
            for j in range(shape[0]):
                number, data = lines[i + 1 + j].split(":", 1)
                assert int(number) == j
                row = [int(x) for x in data.split()]
                assert len(row) == shape[1]
                rows.append(row)
        else:
            rows = [int(x) for x in lines[i + 1].split()]
            assert len(rows) == shape[0]
        # The author's released NPZ stores decimal products in float64.
        # Preserve that artifact precision; the evaluator casts once to float32.
        tensors[name] = np.asarray(rows, dtype=np.float64) * float(m[5])
    assert tensors.keys() == SHAPES.keys(), tensors.keys()
    assert sum(x.size for x in tensors.values()) == 171664
    return tensors


def tensor_name(node):
    if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
        raise ValueError("expected tensor attribute")
    name = node.value.id + "." + node.attr
    if name not in SHAPES:
        raise ValueError("unknown tensor")
    return name


def apply_edits(base, text):
    blocks = re.findall(r"(?ms)^```edits\s*\n(.*?)^```", text)
    if not blocks:
        raise ValueError("no edits block")
    tensors = {k: v.copy() for k, v in base.items()}
    errors, statements, buffer, depth = [], 0, [], 0
    for line in blocks[-1].splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        buffer.append(line)
        depth += line.count("[") - line.count("]")
        if depth > 0:
            continue
        expression = " ".join(buffer)
        buffer, depth = [], 0
        statements += 1
        try:
            if expression.startswith("ZERO "):
                name = expression[5:].strip()
                if name not in tensors:
                    raise ValueError("unknown ZERO tensor")
                tensors[name][:] = 0
                continue
            body = ast.parse(expression).body
            if len(body) != 1:
                raise ValueError("single statement required")
            node = body[0]
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, op = node.targets[0], None
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                target, op = node.target, node.op
            else:
                raise ValueError("unsupported assignment")
            if not isinstance(target, ast.Subscript):
                raise ValueError("tensor slice required")
            name, ix = tensor_name(target.value), index(target.slice)
            value = np.asarray(literal(node.value), dtype=np.float64)
            if not np.isfinite(value).all() or np.abs(value).max(initial=0) > 1e6:
                raise ValueError("nonfinite or out of range literal")
            if isinstance(op, ast.Add):
                value = tensors[name][ix] + value
            elif isinstance(op, ast.Sub):
                value = tensors[name][ix] - value
            elif isinstance(op, ast.Mult):
                value = tensors[name][ix] * value
            if not np.isfinite(value).all():
                raise ValueError("nonfinite result")
            tensors[name][ix] = value
        except Exception as exc:
            errors.append({"statement": statements, "text": expression, "error": repr(exc)})
    if buffer:
        errors.append({"text": " ".join(buffer), "error": "unterminated statement"})
    return tensors, {"statements": statements, "errors": errors}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--answer", type=Path)
    args = p.parse_args()
    src = args.source / "exp4_fix_car"
    prompt = src / "runs/oneshot_repair/reply/prompt.txt"
    answer = args.answer or src / "runs/oneshot_repair/reply/answer.md"
    base = rounded_actor(prompt.read_text(encoding="utf-8"))
    edited, report = apply_edits(base, answer.read_text(encoding="utf-8"))
    report.update(prompt_sha256=hashlib.sha256(prompt.read_bytes()).hexdigest(),
                  answer_sha256=hashlib.sha256(answer.read_bytes()).hexdigest(),
                  changed={k: int(np.count_nonzero(base[k] != edited[k])) for k in base})
    report["changed_total"] = sum(report["changed"].values())
    if args.answer is None:
        with np.load(src / "networks/edited_actor.npz", allow_pickle=False) as target:
            report["exact_tensor_match"] = {k: bool(np.array_equal(edited[k], target[k])) for k in edited}
            report["mismatch_counts"] = {k: int(np.count_nonzero(edited[k] != target[k])) for k in edited}
        report["author_rebuild_pass"] = (not report["errors"] and all(report["exact_tensor_match"].values())
                                         and report["changed_total"] == 6073 and report["statements"] == 51)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "rounded_actor.npz", **base)
    np.savez(args.output / "edited_actor.npz", **edited)
    (args.output / "reconstruction.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.answer is None:
        assert report["author_rebuild_pass"], "published E4 tensors differ"


if __name__ == "__main__":
    main()
