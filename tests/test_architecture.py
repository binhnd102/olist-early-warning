"""Architecture guardrail tests enforcing strict dependency direction."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_src_never_imports_from_experiments_or_analysis() -> None:
    """Production code under `src/` must be self-contained and never import experiments."""
    violations: list[str] = []
    for py_file in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(("experiments", "analysis")):
                        violations.append(f"{py_file.relative_to(ROOT)}: import {alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith(("experiments", "analysis"))
            ):
                violations.append(f"{py_file.relative_to(ROOT)}: from {node.module} import ...")
    assert not violations, "Production `src/` imports forbidden modules:\n" + "\n".join(violations)
