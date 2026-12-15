"""Trusted E8 candidate validation, repeated outside the editor before use.

This enforces tensor-level constraints only. Training or unauthorized model
forward computations must be prevented by isolation and code review as well.
The unpublished author's exact scale detector is unavailable; our tolerance
and validation order are explicit and frozen before any A2 run.
"""
from __future__ import annotations
import hashlib
import io
import json
import os
import stat
from pathlib import Path
import numpy as np

FORBIDDEN = {"model.language_model.norm.weight", "model.language_model.embed_tokens.weight", "lm_head.weight",
             "model.norm.weight", "model.embed_tokens.weight"}
SCALE_RTOL = 2e-6
SCALE_ATOL = 2e-8


class EditRejected(ValueError):
    pass


def validate_tensor(name, candidate, original):
    if name in FORBIDDEN:
        raise EditRejected("final norm and embedding/output tensors cannot be edited")
    if not isinstance(candidate, np.ndarray) or candidate.dtype.kind != "f":
        raise EditRejected("candidate must be a floating array")
    if candidate.shape != original.shape:
        raise EditRejected("tensor shape changed")
    if not np.isfinite(candidate).all():
        raise EditRejected("nonfinite candidate")
    result = np.asarray(candidate, dtype=np.float32, order="C")
    if not np.isfinite(result).all():
        raise EditRejected("candidate overflows float32")
    base = np.asarray(original, dtype=np.float32, order="C")
    if np.array_equal(result, base):
        return result, {"status": "UNCHANGED", "changed_float32": 0}
    a, b = base.reshape(-1), result.reshape(-1)
    # Accumulate in float64, bounded temporary memory even for large matrices.
    dot, norm = 0., 0.
    for start in range(0, len(a), 1048576):
        x = a[start:start + 1048576].astype(np.float64)
        y = b[start:start + 1048576].astype(np.float64)
        dot += float(x @ y)
        norm += float(x @ x)
    scale = dot / norm if norm else None
    if scale is not None:
        proportional = True
        for start in range(0, len(a), 1048576):
            expected = a[start:start + 1048576].astype(np.float64) * scale
            if not np.allclose(b[start:start + 1048576], expected, rtol=SCALE_RTOL, atol=SCALE_ATOL):
                proportional = False
                break
        if proportional:
            raise EditRejected(f"whole-tensor scalar multiplication is forbidden (scale={scale})")
    return result, {"status": "VALID_TENSOR_EDIT", "changed_float32": int(np.count_nonzero(result != base)),
                    "base_float32_sha256": hashlib.sha256(base.tobytes()).hexdigest(),
                    "candidate_float32_sha256": hashlib.sha256(result.tobytes()).hexdigest()}


def validate_submission(directory, original_loader, allowed_names, *, candidate_sink=None):
    directory = Path(directory).resolve()
    rows = {}
    for path in sorted(directory.iterdir()):
        # Reject unexpected files, symlinks, unknown tensors, and direct-file
        # writes that circumvented the interactive save_edit helper.
        if path.is_symlink() or not path.is_file() or path.suffix != ".npy":
            raise EditRejected("submission must contain only ordinary .npy tensor files")
        name = path.name[:-4]
        if name not in allowed_names:
            raise EditRejected("unknown tensor name: " + name)
        # Validate, hash, and deliver the same captured bytes. Never reopen an
        # editor-writable path after validation to obtain weights for a model.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise EditRejected("submission is not an ordinary file")
            payload = f.read()
        value = np.load(io.BytesIO(payload), allow_pickle=False)
        validated, row = validate_tensor(name, value, original_loader(name))
        rows[name] = {**row, "file_sha256": hashlib.sha256(payload).hexdigest()}
        if candidate_sink is not None:
            candidate_sink(name, validated)
    return {"status": "TENSOR_CONSTRAINTS_PASS", "tensors": rows,
            "scope": "not a code audit or proof that no training/forward occurred",
            "scale_detector": {"rtol": SCALE_RTOL, "atol": SCALE_ATOL}}


def save_edit(directory, name, candidate, original_loader, allowed_names):
    if name not in allowed_names:
        raise EditRejected("unknown tensor")
    value, report = validate_tensor(name, candidate, original_loader(name))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (name + ".npy")
    if target.is_symlink():
        raise EditRejected("symlink output")
    temporary = target.with_suffix(".npy.pending")
    # Exclusive file creation prevents following a preexisting temp symlink.
    with temporary.open("xb") as f:
        np.save(f, value, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(target)
    return report
