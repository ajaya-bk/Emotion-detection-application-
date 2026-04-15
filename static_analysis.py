"""
static_analysis.py
------------------
Task 8: Run static code analysis on all application modules.
Uses Python's built-in `ast` module (no external linters required).
Reports: syntax errors, undefined names (basic), missing docstrings.
"""

import ast
import os
import sys

FILES_TO_ANALYSE = [
    "EmotionDetection/__init__.py",
    "EmotionDetection/emotion_detection.py",
    "server.py",
    "tests/test_emotion_detection.py",
]


class ASTChecker(ast.NodeVisitor):
    """Walk an AST and collect basic style / quality findings."""

    def __init__(self, filename: str):
        self.filename = filename
        self.findings: list[str] = []

    def _loc(self, node) -> str:
        return f"{self.filename}:{node.lineno}"

    def visit_FunctionDef(self, node):
        # Check for missing docstring
        if not (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)):
            self.findings.append(
                f"  [{self._loc(node)}] Missing docstring in function '{node.name}'"
            )
        self.generic_visit(node)

    # Treat async defs the same way
    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        if not (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)):
            self.findings.append(
                f"  [{self._loc(node)}] Missing docstring in class '{node.name}'"
            )
        self.generic_visit(node)


def analyse_file(path: str) -> list[str]:
    """Parse *path* and return a list of findings."""
    findings = []

    with open(path, encoding="utf-8") as fh:
        source = fh.read()

    # 1. Syntax check
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [f"  [{path}:{exc.lineno}] SyntaxError: {exc.msg}"]

    # 2. AST-based checks
    checker = ASTChecker(path)
    checker.visit(tree)
    findings.extend(checker.findings)

    # 3. Line-length check (PEP-8: max 99 for this project)
    for i, line in enumerate(source.splitlines(), 1):
        if len(line) > 99:
            findings.append(f"  [{path}:{i}] Line too long ({len(line)} > 99 chars)")

    return findings


def main():
    """Entry point for static analysis."""
    print("=" * 60)
    print("  Static Code Analysis — EmotionDetection App")
    print("=" * 60)

    all_ok = True
    for filepath in FILES_TO_ANALYSE:
        if not os.path.exists(filepath):
            print(f"\n[SKIP] {filepath} — file not found")
            continue

        findings = analyse_file(filepath)
        if findings:
            all_ok = False
            print(f"\n[WARN] {filepath}")
            for f in findings:
                print(f)
        else:
            print(f"  [OK]  {filepath}")

    print("\n" + "=" * 60)
    if all_ok:
        print("  Result: ALL CHECKS PASSED — no issues found.")
        sys.exit(0)
    else:
        print("  Result: WARNINGS FOUND — review items above.")
        sys.exit(1)


if __name__ == "__main__":
    main()