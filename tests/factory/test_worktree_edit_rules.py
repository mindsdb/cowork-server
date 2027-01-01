import os

import pytest

from cowork.factory.worktree_edit_rules import (
    CARVE_OUTS, RULE_PATH_SPECIALS, auto_mode_edit_asks, rule_folder, worktree_edit_rules,
)

#: Folders and the rules they get. cowork's src/main/factory/session-settings.test.ts holds the same table for
#: ``worktreeEditRules``, so both repositories write the same rule text for the same folder. The folders sit under
#: a root that doesn't exist, so neither side's real path changes them.
RULE_VECTORS: list[tuple[list[str], list[str]]] = [
    (["/vectors/wt/cowork"], ["//vectors/wt/cowork/**"]),
    (["/vectors/wt/a b"], ["//vectors/wt/a b/**"]),
    (["/vectors/wt/ünï"], ["//vectors/wt/ünï/**"]),
    (["/vectors/wt/x/../y"], ["//vectors/wt/y/**"]),
    (["/vectors/wt/x", "/vectors/wt/x/"], ["//vectors/wt/x/**"]),
    (["/vectors/wt/one", "/vectors/wt/two"], ["//vectors/wt/one/**", "//vectors/wt/two/**"]),
    (["/vectors/wt/a*b", "/vectors/wt/a?b", "/vectors/wt/a[b]", "/vectors/wt/a\\b", "/vectors/wt/!a",
      "/vectors/wt/#a", "/vectors/wt/a(b)", "/vectors/wt/a\nb", "/vectors/wt/a\x7fb", "/vectors/wt/trailing ",
      "/vectors/trailing /wt", "relative/wt", "", "/"], []),
]
CARVE_OUT_VECTOR = ["//vectors/wt/cowork/.git", "//vectors/wt/cowork/.codex/**", "//vectors/wt/cowork/.agents/**",
                    "//vectors/wt/cowork/.mcp.json"]
#: Folders and the path their ask rules name in auto mode: the folder itself when an allow rule could name it, else the
#: nearest folder above it that one could, with ``**`` for the names below it. cowork's
#: src/main/factory/session-settings.test.ts holds the same table for ``launchEditRules``, so an agent switched to auto
#: mode from the Inbox gets the same ask rules as one that starts in it.
ASK_VECTORS = [
    ("/vectors/wt/cowork", "//vectors/wt/cowork"),
    ("/vectors/wt/a b", "//vectors/wt/a b"),
    ("/vectors/wt/x/../y", "//vectors/wt/y"),
    ("/vectors/wt/a(b)", "//vectors/wt/**"),
    ("/vectors/wt/a#b/c", "//vectors/wt/**"),
    ("/vectors/My (old)/notes", "//vectors/**"),
    ("/vectors/wt/a\nb", "//vectors/wt/**"),
    ("/vectors/trailing /wt", "//vectors/**"),
    ("/(x)/wt", "//**"),
    ("/", "//**"),
    ("relative/wt", "//**"),
]


@pytest.mark.parametrize(("folders", "allow"), RULE_VECTORS)
def test_each_folder_gets_one_allow_at_its_absolute_path_or_none(folders, allow):
    rules = worktree_edit_rules(folders=folders)
    assert list(rules.allow) == allow
    assert len(rules.ask) == len(allow) * len(CARVE_OUTS)


def test_the_four_carve_outs_keep_asking_inside_each_allowed_folder():
    assert list(worktree_edit_rules(folders=["/vectors/wt/cowork"]).ask) == CARVE_OUT_VECTOR
    assert RULE_PATH_SPECIALS == "*?[]\\!#()"


def test_a_link_in_the_path_resolves_to_its_real_folder(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    assert rule_folder(path=str(tmp_path / "link")) == os.path.realpath(real)
    assert worktree_edit_rules(folders=[str(tmp_path / "link")]).allow == (f"/{os.path.realpath(real)}/**",)


@pytest.mark.parametrize(("folder", "path"), ASK_VECTORS)
def test_an_auto_mode_ask_never_covers_less_than_its_folder(folder, path):
    assert auto_mode_edit_asks(folders=[folder], in_place=True) == (f"{path}/**",)
    assert auto_mode_edit_asks(folders=[folder], in_place=False) == tuple(
        f"{path}/{carve_out}" for carve_out in CARVE_OUTS)


def test_auto_mode_asks_cover_every_folder_and_none_repeats():
    in_place = ["/vectors/projects/alpha", "/vectors/notes/alpha", "/vectors/projects/alpha/", "/vectors/old/a(b)",
                "/vectors/old/c(d)"]
    assert auto_mode_edit_asks(folders=in_place, in_place=True) == (
        "//vectors/projects/alpha/**", "//vectors/notes/alpha/**", "//vectors/old/**/**")
    made = ["/vectors/wt/cowork", "/vectors/wt/other", "/vectors/wt/cowork"]
    assert list(auto_mode_edit_asks(folders=made, in_place=False)) == [
        *CARVE_OUT_VECTOR, *(f"//vectors/wt/other/{carve_out}" for carve_out in CARVE_OUTS)]


def test_an_auto_mode_ask_names_a_linked_folder_by_its_real_one(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    assert auto_mode_edit_asks(folders=[str(tmp_path / "link")], in_place=True) == (
        f"/{os.path.realpath(real)}/**",)
