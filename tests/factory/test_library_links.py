"""The path a link in a Library page names (``cowork.factory.library_links``).

The desktop's reader follows the same links by the same rule, and its tests carry the same cases: cowork's
src/renderer/cowork/factory/library/relativePage.test.ts. A case added here belongs there too."""

import pytest

from cowork.factory.library_links import linked_path, names_markdown_file

SOURCE = "findings/2026-12-03-trace.md"


@pytest.mark.parametrize(("href", "path"), [
    ("../plan/linked.md", "plan/linked.md"),
    ("linked.md", "findings/linked.md"),
    ("./linked.md", "findings/linked.md"),
    ("../plan/a%20b.md", "plan/a b.md"),
    ("../design/2026/Session%20store.md", "design/2026/Session store.md"),
    ("../README.MD", "README.MD"),
    ("..//plan/./linked.md", "plan/linked.md"),
    ("%2e%2e/plan/linked.md", "plan/linked.md"),
    # Decoded once, so a doubly encoded dot pair stays a literal name.
    ("%252e%252e/linked.md", "findings/%2e%2e/linked.md"),
    ("r%C3%A9sum%C3%A9.md", "findings/r\u00e9sum\u00e9.md"),
])
def test_a_relative_link_names_a_path_from_its_pages_folder(href, path):
    assert linked_path(source=SOURCE, href=href) == path


def test_a_link_from_a_nested_page_climbs_to_the_library_folder_and_no_further():
    assert linked_path(source="archive/2025/q4/n9.md", href="../../2026/n1.md") == "archive/2026/n1.md"
    assert linked_path(source="archive/2025/q4/n9.md", href="../../../n1.md") == "n1.md"
    assert linked_path(source="archive/2025/q4/n9.md", href="../../../../n1.md") is None


def test_a_link_with_no_source_page_starts_from_the_top_of_the_library_folder():
    assert linked_path(source="", href="design/plan.md") == "design/plan.md"
    assert linked_path(source="", href="../plan.md") is None


@pytest.mark.parametrize("href", [
    "", "/plan/linked.md", "//host/linked.md", "\\linked.md", "https://example.com/linked.md", "file:linked.md",
    "../../plan/linked.md", "..%2fplan%2flinked.md", "..%5clinked.md", "plan\\linked.md", "../plan/linked%00.md",
    "../plan/linked%C2%85.md", "../plan%zz/linked.md", "../plan/linked%2.md", "../plan/%ff.md", "../plan/notes.txt",
    "../plan/", "../plan/linked.md/.", "../plan/linked.md/", "../plan/linked.md/..", "\ud800.md",
])
def test_any_other_link_names_no_page(href):
    assert linked_path(source=SOURCE, href=href) is None


def test_a_markdown_files_name_ends_in_md_in_any_case():
    assert names_markdown_file(path="a/B.Md") and names_markdown_file(path=".md")
    assert not names_markdown_file(path="a.mdx") and not names_markdown_file(path="pg_1") and not names_markdown_file(path="")
