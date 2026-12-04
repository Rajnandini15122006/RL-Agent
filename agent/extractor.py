"""Code extraction and syntax/interface validation from model completions."""

from __future__ import annotations

import ast
import dataclasses
import json
import re

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(?P<body>.*?)```", re.DOTALL | re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class CodeExtractionResult:
    """Outcome of extracting and validating generated Python source."""

    extracted: bool
    code: str | None
    valid_syntax: bool
    has_entrypoint: bool
    error: str | None = None


def _extract_raw_candidate(response: str, expected_entrypoint: str | None) -> str | None:
    if not response or not response.strip():
        return None
    stripped = response.strip()

    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            for key in ("code", "solution_source", "solution"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except json.JSONDecodeError:
            pass

    fences = [m.group("body").strip() for m in _FENCE_RE.finditer(response) if m.group("body").strip()]
    if fences:
        if expected_entrypoint:
            matching = [blk for blk in fences if f"def {expected_entrypoint}" in blk]
            if matching:
                return max(matching, key=len)
        return max(fences, key=len)

    if any(tok in stripped for tok in ("def ", "import ", "from ", "class ")):
        return stripped
    return None


def _defines_entrypoint(tree: ast.AST, entrypoint: str) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == entrypoint:
            return True
    return False


def extract_and_validate(
    response: str,
    *,
    expected_entrypoint: str | None = None,
) -> CodeExtractionResult:
    """Extract Python code from free-form model output and validate syntax/entrypoint."""
    code = _extract_raw_candidate(response, expected_entrypoint)
    if code is None:
        return CodeExtractionResult(
            extracted=False,
            code=None,
            valid_syntax=False,
            has_entrypoint=False,
            error="no_code_block_found",
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        # Keep code even on SyntaxError so the sandbox/reward records compile_status="failed"
        return CodeExtractionResult(
            extracted=True,
            code=code,
            valid_syntax=False,
            has_entrypoint=False,
            error=f"SyntaxError: {exc.msg} (line {exc.lineno})",
        )

    has_entry = True if not expected_entrypoint else _defines_entrypoint(tree, expected_entrypoint)
    return CodeExtractionResult(
        extracted=True,
        code=code,
        valid_syntax=True,
        has_entrypoint=has_entry,
        error=None if has_entry else f"missing_entrypoint:{expected_entrypoint}",
    )
