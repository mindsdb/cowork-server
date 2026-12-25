import os

import pytest

from cowork.factory.worktree_edit_rules import CARVE_OUTS, RULE_PATH_SPECIALS, rule_folder, worktree_edit_rules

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
