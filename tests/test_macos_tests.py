"""The test files a pull request runs on macOS, as scripts/macos_tests.py chooses them."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest

from scripts.macos_tests import choose, macos_code, main, required_cases

ROOT = Path(__file__).resolve().parents[1]

_SOURCE = {
    "cowork/__init__.py": "",
    "cowork/folders.py": '''
        """Folders. On darwin, names compare without case."""
        import sys


        def comparable(name):
            if sys.platform == "darwin":
                return name.casefold()
            return name


        def plain(name):
            """Nothing here depends on darwin."""
            return name
    ''',
    "cowork/watch.py": '''
        import sys

        if sys.platform == "darwin":
            COUNT = "attr"
        else:
            COUNT = "listdir"


        def count():
            return COUNT
    ''',
    "cowork/runner.py": '''
        from cowork.sandbox import build_seatbelt_sandbox


        class Runner:
            def start(self):
                return build_seatbelt_sandbox()


        def other():
            return 1
    ''',
    "cowork/sandbox.py": '''
        def build_seatbelt_sandbox():
            return object()
    ''',
}
_TESTS = {
    "tests/test_platform_skip.py": '''
        import sys
        import pytest

        @pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
        def test_it():
            pass
    ''',
    "tests/test_comparable.py": '''
        from cowork.folders import comparable

        def test_it():
            assert comparable("A")
    ''',
    "tests/test_plain.py": '''
        from cowork.folders import plain

        def test_it():
            assert plain("A") == "A"
    ''',
    "tests/test_module_attribute.py": '''
        from cowork import folders

        def test_it():
            assert folders.comparable("A")
    ''',
    "tests/test_patch_target.py": '''
        def test_it(monkeypatch):
            monkeypatch.setattr("cowork.folders.comparable", str)
    ''',
    "tests/test_watch.py": '''
        from cowork.watch import count

        def test_it():
            assert count()
    ''',
    "tests/test_runner.py": '''
        from cowork.runner import Runner

        def test_it():
            assert Runner
    ''',
    "tests/test_other.py": '''
        from cowork.runner import other

        def test_it():
            assert other() == 1
    ''',
    "tests/test_required.py": '''
        def test_native_case():
            pass
    ''',
    "tests/integration/test_on_a_mac.py": '''
        import sys

        def test_it():
            assert sys.platform
    ''',
    "tests/helpers.py": '''
        import sys

        PLATFORM = sys.platform
    ''',
}


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    for relative, text in {**_SOURCE, **_TESTS}.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dedent(text), encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/macos_required_cases.txt").write_text(
        "tests/test_required.py::test_native_case\n\n", encoding="utf-8"
    )
    return tmp_path


def _chosen(root: Path) -> dict[str, tuple[str, ...]]:
    return {choice.path: choice.reasons for choice in choose(root)}


def test_each_rule_chooses_its_file_and_a_file_that_meets_none_stays_out(tree):
    assert _chosen(tree) == {
        "tests/test_comparable.py": ("uses cowork.folders.comparable",),
        "tests/test_module_attribute.py": ("uses cowork.folders.comparable",),
        "tests/test_patch_target.py": ("uses cowork.folders.comparable",),
        "tests/test_platform_skip.py": ("names the platform",),
        "tests/test_required.py": ("holds a required case",),
        "tests/test_runner.py": ("uses cowork.runner.Runner",),
        "tests/test_watch.py": ("imports cowork.watch",),
    }


def test_only_the_names_that_branch_on_macos_count_not_a_docstring_or_a_neighbor(tree):
    code = macos_code(tree)

    assert code.modules == {"cowork.watch"}
    assert code.names == {
        "cowork.folders": {"comparable"},
        "cowork.runner": {"Runner"},
    }


def test_a_new_platform_test_and_a_new_darwin_branch_join_with_no_list_to_edit(tree):
    (tree / "tests/test_new_platform.py").write_text("import platform\n\nNAME = platform.system()\n", encoding="utf-8")
    source = dedent(_SOURCE["cowork/folders.py"])
    docstring = '    """Nothing here depends on darwin."""\n'
    assert docstring in source
    branch = '    if sys.platform != "darwin":\n        return name.lower()\n'
    (tree / "cowork/folders.py").write_text(source.replace(docstring, branch), encoding="utf-8")

    chosen = _chosen(tree)

    assert chosen["tests/test_new_platform.py"] == ("names the platform",)
    assert chosen["tests/test_plain.py"] == ("uses cowork.folders.plain",)


def test_a_required_case_in_a_missing_file_stops_the_choice(tree):
    (tree / "scripts/macos_required_cases.txt").write_text("tests/test_gone.py::test_it\n", encoding="utf-8")

    with pytest.raises(ValueError, match="tests/test_gone.py"):
        choose(tree)


def test_the_command_prints_one_path_per_line(tree, capsys):
    assert main(["--root", str(tree)]) == 0

    assert capsys.readouterr().out.splitlines() == sorted(_chosen(tree))


def test_the_repository_choice_holds_every_required_case_and_leaves_most_files_out():
    chosen = {choice.path for choice in choose(ROOT)}
    every_file = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").rglob("test_*.py")
        if not path.relative_to(ROOT).as_posix().startswith("tests/integration/")
    }

    assert {nodeid.split("::", 1)[0] for nodeid in required_cases(ROOT)} <= chosen
    assert "tests/test_macos_tests.py" in chosen
    assert chosen < every_file
    assert len(chosen) * 4 < len(every_file)
