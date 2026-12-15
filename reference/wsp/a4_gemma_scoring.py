"""Load the pinned author format-agnostic scoring functions without weightenv."""
import ast
import hashlib
from pathlib import Path
from prepare_math_audit import load_scorer


def load_gemma_scoring(source):
    source = Path(source)
    code = source / "exp8_math/code/evaluate.py"
    scorer = load_scorer(source)
    tree = ast.parse(code.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in ("lenient_pred", "lenient_correct")]
    assert len(nodes) == 2
    namespace = {"Q": scorer}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(code), "exec"), namespace)
    return namespace["lenient_pred"], namespace["lenient_correct"]
