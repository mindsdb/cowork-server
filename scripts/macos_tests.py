"""Choose the unit test files a pull request runs on macOS.

The nightly run covers the whole suite on macOS. A pull request runs only the
test files that exercise macOS behavior, read from the checked-out tree so no
list goes stale. A test file is chosen when any of these holds:

1. It names ``darwin``, ``sys.platform`` or ``platform.system(``, so it
   branches or skips on the platform.
2. It imports a top-level function or class in ``cowork/`` whose body compares
   the platform with ``"darwin"`` or uses the Seatbelt sandbox, or it imports a
   module that does either at import time. A test that reaches such code only
   through another module is left to the nightly run.
3. It holds a case listed in ``scripts/macos_required_cases.txt``, which the
   check requires to pass on macOS.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
import re
import sys

REQUIRED_CASES = Path("scripts/macos_required_cases.txt")

_PLATFORM_TEXT = re.compile(r"darwin|sys\.platform|platform\.system\(", re.IGNORECASE)
_SEATBELT_NAMES = frozenset({"build_seatbelt_sandbox", "SeatbeltSandbox"})
# Names that hold the platform in the source tree: `sys.platform`,
# `platform.system()`, and the locals `control_service.py` and
# `runtime_client.py` assign from them.
_PLATFORM_NAMES = frozenset({"platform", "system"})


@dataclass(frozen=True)
class Choice:
    """One chosen test file, relative to the repository root, and why it was chosen."""

    path: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class MacosCode:
    """What in ``cowork/`` branches on macOS: whole modules, and the top-level names in the others."""

    modules: frozenset[str]
    names: dict[str, frozenset[str]]


def required_cases(root: Path) -> list[str]:
    """The node IDs the macOS check requires to pass, one per line of the committed list."""
    return [line.strip() for line in (root / REQUIRED_CASES).read_text(encoding="utf-8").splitlines() if line.strip()]


def _reads_platform(node: ast.expr) -> bool:
    source = ast.unparse(node)
    return "sys.platform" in source or "platform.system()" in source or source in _PLATFORM_NAMES


def _branches_on_macos(node: ast.AST) -> bool:
    """Whether ``node`` compares the platform with ``"darwin"`` or names the Seatbelt sandbox."""
    if isinstance(node, ast.Compare):
        sides = [node.left, *node.comparators]
        return any("darwin" in ast.unparse(side).lower() for side in sides) and any(
            _reads_platform(side) for side in sides
        )
    if isinstance(node, ast.Name):
        return node.id in _SEATBELT_NAMES
    if isinstance(node, ast.Attribute):
        return node.attr in _SEATBELT_NAMES
    return False


def _module_name(root: Path, path: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def macos_code(root: Path) -> MacosCode:
    """Find each top-level function or class in ``cowork/`` that branches on macOS."""
    modules: set[str] = set()
    names: dict[str, frozenset[str]] = {}
    for path in sorted((root / "cowork").rglob("*.py")):
        module = _module_name(root, path)
        found: set[str] = set()
        for statement in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
            if not any(_branches_on_macos(node) for node in ast.walk(statement)):
                continue
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found.add(statement.name)
            else:
                modules.add(module)
        if found:
            names[module] = frozenset(found)
    return MacosCode(modules=frozenset(modules), names=names)


def _imports(tree: ast.Module) -> tuple[set[str], set[str]]:
    """The modules a test file imports or patches by dotted name, and the names it uses from them."""
    modules: set[str] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("cowork."):
            # A patch target such as "cowork.common.paths.sys.platform".
            parts = node.value.split(".")
            modules.update(".".join(parts[:end]) for end in range(2, len(parts) + 1))
            names.update(parts)
    return modules, names


def choose(root: Path) -> list[Choice]:
    """The test files under ``tests/``, outside ``tests/integration``, that run on macOS for a pull request."""
    code = macos_code(root)
    required_files = {nodeid.split("::", 1)[0] for nodeid in required_cases(root)}
    choices: list[Choice] = []
    for path in sorted((root / "tests").rglob("test_*.py")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith("tests/integration/"):
            continue
        source = path.read_text(encoding="utf-8")
        reasons: list[str] = []
        if _PLATFORM_TEXT.search(source):
            reasons.append("names the platform")
        modules, names = _imports(ast.parse(source, filename=str(path)))
        reasons.extend(f"imports {module}" for module in sorted(code.modules & modules))
        for module in sorted(code.names.keys() & modules):
            used = sorted(code.names[module] & names)
            if used:
                reasons.append(f"uses {module}.{', '.join(used)}")
        if relative in required_files:
            reasons.append("holds a required case")
        if reasons:
            choices.append(Choice(path=relative, reasons=tuple(reasons)))
    missing = required_files - {choice.path for choice in choices}
    if missing:
        raise ValueError(f"Required cases name files that don't exist: {sorted(missing)}")
    return choices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="the repository root")
    parser.add_argument("--explain", action="store_true", help="print why each file was chosen")
    args = parser.parse_args(argv)
    for choice in choose(args.root):
        print(f"{choice.path}  ({'; '.join(choice.reasons)})" if args.explain else choice.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
