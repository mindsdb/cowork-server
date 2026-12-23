"""Pick the anton staging locks, and check the release PR locks anton's final."""

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("anton_final_lock_under_test", ROOT / "scripts/anton_final_lock.py")
lock = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lock)

FILE = [{"yanked": False}]


@pytest.mark.parametrize(
    "lower, higher",
    [
        ("2.26.11.13.1rc3", "2.26.11.13.1"),
        ("2.26.11.13.1rc3", "2.26.11.15.1"),
        ("2.26.11.13.1rc2", "2.26.11.13.1rc3"),
        ("1.0a2", "1.0b1"),
        ("1.0b1", "1.0rc1"),
        ("2.26.9.2.1", "2.26.10.1.1"),
        ("1.0.0rc1", "1.0"),
        ("1!1.0rc1", "1!1.0"),
        ("1.0.dev1", "1.0"),
        ("1.0", "1.0.post1"),
    ],
)
def test_versions_sort_in_pep440_order(lower, higher):
    assert lock.sort_key(lower) < lock.sort_key(higher)


def test_the_newest_candidate_replaces_the_lock():
    releases = {
        "2.26.11.13.1rc3": FILE,
        "2.26.11.15.1": FILE,
        "2.26.11.16.1rc1": FILE,
        "2.26.11.16.1rc2": FILE,
    }
    assert lock.candidate_replacement("2.26.11.13.1rc3", releases) == "2.26.11.16.1rc2"
    # A locked final moves to a candidate that sorts above it.
    assert lock.candidate_replacement("2.26.11.15.1", releases) == "2.26.11.16.1rc2"


@pytest.mark.parametrize("locked, releases", [
    # A mid-week hotfix final sorts above the lock, but outside the freeze only candidates count.
    ("2.26.11.16.1rc1", {"2.26.11.16.1rc1": FILE, "2.26.11.17.1": FILE}),
    # Already the newest, or every candidate sorts below the lock.
    ("2.26.11.16.1rc1", {"2.26.11.16.1rc1": FILE, "2.26.11.15.1rc9": FILE}),
    ("2.26.11.17.1", {"2.26.11.16.1rc1": FILE, "2.26.11.17.1": FILE}),
    # A dev build, a yanked candidate and a tag with no file never count.
    ("1.0rc1", {"1.1.dev1": FILE, "1.1rc1": [{"yanked": True}], "1.2rc1": []}),
])
def test_no_candidate_replaces_the_lock(locked, releases):
    assert lock.candidate_replacement(locked, releases) is None


@pytest.mark.parametrize("version, candidate", [
    ("1.0rc1", True), ("1.0a1", True), ("1.0b2", True), ("1.0", False), ("1.0.dev1", False),
    ("1.0rc1.dev1", False), ("1.0.post1", False), ("not-a-version", False),
])
def test_what_counts_as_a_candidate(version, candidate):
    assert lock.is_candidate(version) is candidate


def test_the_locked_version_is_read_from_the_export():
    export = "aiohttp==3.14.0 \\\n    --hash=sha256:a\nanton-agent==2.26.11.13.1rc3 \\\n    --hash=sha256:b\n"
    assert lock.locked_version(export) == "2.26.11.13.1rc3"


PYPROJECT = (
    '[project]\ndependencies = [\n'
    '    # 2.26.11.20.1rc3 is the first with the feature.\n'
    '    "anton-agent>={floor},<3",\n'
    '    "other>=1",\n]\n'
)


def test_a_candidate_floor_is_raised_to_the_final():
    raised = lock.raise_floor(PYPROJECT.format(floor="2.26.11.20.1rc3"), "2.26.11.20.1")
    assert raised == PYPROJECT.format(floor="2.26.11.20.1")


def test_a_final_floor_is_left_alone():
    text = PYPROJECT.format(floor="2.26.11.15.1")
    assert lock.raise_floor(text, "2.26.11.20.1") == text


@pytest.mark.parametrize("text", [
    '[project]\ndependencies = ["other>=1"]\n',
    '[project]\ndependencies = ["anton-agent>=1.0rc1"]\n[project.optional-dependencies]\nx = ["anton-agent>=1.0rc1"]\n',
])
def test_the_floor_must_be_found_exactly_once(text):
    with pytest.raises(ValueError, match="Expected one anton-agent>= floor"):
        lock.raise_floor(text, "1.0")


ALLOWANCE = (
    '[project]\ndependencies = ["anton-agent>=1.0rc1,<3"]\n\n'
    '[tool.cowork.release.allow-prerelease]\n'
    '# Removed by the relock.\n'
    'other = "2.0b1"\n'
    '{entry}'
    'later = "3.0rc1"\n\n'
    '[tool.other]\n'
    'anton-agent = "kept"\n'
)


def test_the_relock_drops_only_anton_agents_allowance():
    dropped = lock.drop_allowance(ALLOWANCE.format(entry='anton-agent = "1.0rc1"\n'))
    assert dropped == ALLOWANCE.format(entry="")


def test_no_allowance_is_left_alone():
    text = ALLOWANCE.format(entry="")
    assert lock.drop_allowance(text) == text


def test_an_allowance_the_relock_cannot_remove_is_refused():
    with pytest.raises(ValueError, match="Could not remove anton-agent's entry"):
        lock.drop_allowance(ALLOWANCE.format(entry='"anton-agent" = "1.0rc1"\n'))


def test_a_candidate_floor_drops_to_an_older_final():
    # During the freeze a candidate cut after the final sorts above it.
    lowered = lock.raise_floor(PYPROJECT.format(floor="2.26.12.7.2rc1"), "2.26.12.7.1")
    assert lowered == PYPROJECT.format(floor="2.26.12.7.1")


def test_a_final_below_a_final_floor_is_refused():
    with pytest.raises(ValueError, match="older than the final floor"):
        lock.raise_floor(PYPROJECT.format(floor="2.26.12.7.1"), "2.26.11.29.1")


@pytest.mark.parametrize("value, expected", [
    ("2.26.11.15.1", "2.26.11.15.1"), ("", None), ("2.26.11.16.1rc1", None), ("not-a-version", None),
])
def test_only_a_final_announcement_is_waited_for(value, expected):
    assert lock.announced_final(value) == expected


def test_waits_until_pypi_lists_the_announced_final():
    listings = iter([{"2.26.11.9.1": FILE}, {"2.26.11.9.1": FILE}, {"2.26.11.9.1": FILE, "2.26.11.15.1": FILE}])
    sleeps = []
    releases = lock.releases_listing("2.26.11.15.1", fetch=lambda: next(listings), sleep=sleeps.append,
                                     attempts=5, interval=1)
    assert "2.26.11.15.1" in releases
    assert sleeps == [1, 1]


def test_no_announcement_reads_pypi_once():
    calls = []
    def fetch():
        calls.append(1)
        return {"2.26.11.9.1": FILE}
    lock.releases_listing(None, fetch=fetch, sleep=lambda _: None)
    assert len(calls) == 1


def test_gives_up_when_pypi_never_lists_the_announced_final():
    with pytest.raises(RuntimeError, match="periodic run will retry"):
        lock.releases_listing("2.26.11.15.1", fetch=lambda: {"2.26.11.15.1": [{"yanked": True}]},
                              sleep=lambda _: None, attempts=3, interval=0)


def test_releases_are_read_from_the_simple_index_files():
    index = {"files": [
        {"filename": "anton_agent-2.26.11.15.1-py3-none-any.whl", "yanked": False},
        {"filename": "anton_agent-2.26.11.15.1.tar.gz", "yanked": False},
        {"filename": "anton_agent-2.26.11.16.1rc1.tar.gz", "yanked": "bad build"},
        {"filename": "anton-agent-latest.zip", "yanked": False},
    ]}
    releases = lock.releases_from_index(index)
    assert sorted(releases) == ["2.26.11.15.1", "2.26.11.16.1rc1"]
    assert len(releases["2.26.11.15.1"]) == 2
    assert lock.installable(releases["2.26.11.15.1"])
    assert not lock.installable(releases["2.26.11.16.1rc1"])


def test_the_listing_comes_from_the_index_the_resolver_reads():
    assert lock.INDEX == "https://pypi.org/simple/anton-agent/"


def at(when):
    return [{"yanked": False, "upload-time": when}]


# PyPI's anton-agent uploads around the 7 Dec final, plus the 21 Nov tag whose
# release run was cancelled, so it has no file.
PYPI = {
    "2.26.11.21.1": [],
    "2.26.11.29.1": at("2026-11-29T22:11:11.783375Z"),
    "2.26.12.6.1rc2": at("2026-12-06T21:39:09.549971Z"),
    "2.26.12.7.1rc1": at("2026-12-07T00:04:37.298158Z"),
    "2.26.12.7.1": at("2026-12-07T00:43:23.254509Z"),
    "2.26.12.7.2rc1": at("2026-12-07T13:24:51.051381Z"),
}


def test_the_upload_time_is_the_earliest_files():
    files = at("2026-12-07T00:50:00Z") + at("2026-12-07T00:43:23.254509Z")
    assert lock.uploaded(files).isoformat() == "2026-12-07T00:43:23.254509+00:00"
    assert lock.uploaded([{"yanked": False}]) is None


def test_the_newest_final_needs_an_installable_file():
    assert lock.newest_final(PYPI) == "2.26.12.7.1"
    assert lock.newest_final({"2.26.12.14.1": [], **PYPI}) == "2.26.12.7.1"
    assert lock.newest_final({"2.26.12.7.2rc1": PYPI["2.26.12.7.2rc1"]}) is None


@pytest.mark.parametrize("locked, frozen, expected", [
    # Frozen: the newest final replaces anything uploaded before it.
    ("2.26.12.7.1rc1", True, "2.26.12.7.1"),   # a candidate below it
    ("2.26.11.29.1", True, "2.26.12.7.1"),     # an older final
    ("2.26.12.7.1", True, None),               # already the newest final
    ("2.26.12.7.2rc1", True, None),            # uploaded after it
    # Outside the freeze: PyPI's newest candidate when it sorts above the lock, never a final.
    ("2.26.12.7.1rc1", False, "2.26.12.7.2rc1"),
    ("2.26.11.29.1", False, "2.26.12.7.2rc1"),
    ("2.26.12.7.2rc1", False, None),
])
def test_the_freeze_relocks_by_upload_order(locked, frozen, expected):
    assert lock.choose(locked, PYPI, frozen=frozen) == expected


def test_the_freeze_replaces_a_candidate_above_the_final_uploaded_before_it():
    # Synthetic: anton hasn't done this, but a final uploaded after a candidate
    # that sorts above it still replaces it.
    releases = {"2.26.11.21.2rc1": at("2026-11-21T02:34:30Z"), "2.26.11.21.1": at("2026-11-21T03:00:00Z")}
    assert lock.choose("2.26.11.21.2rc1", releases, frozen=True) == "2.26.11.21.1"
    assert lock.choose("2.26.11.21.2rc1", releases, frozen=False) is None


def test_the_freeze_replaces_a_lock_pypi_has_no_time_for():
    assert lock.choose("2.26.12.7.0rc9", PYPI, frozen=True) == "2.26.12.7.1"


@pytest.mark.parametrize("value, frozen", [("true", True), ("TRUE", True), ("false", False), ("", False)])
def test_the_freeze_comes_from_the_workflow(monkeypatch, value, frozen):
    monkeypatch.setenv("FROZEN", value)
    assert lock.is_frozen() is frozen


def test_only_the_freeze_waits_for_an_announced_final(monkeypatch):
    monkeypatch.setenv("ANNOUNCED_VERSION", "2.26.12.7.1")
    calls = []
    def listing(announced):
        calls.append(announced)
        return PYPI
    assert lock.select("2.26.11.29.1", frozen=False, listing=listing) == "2.26.12.7.2rc1"
    assert lock.select("2.26.11.29.1", frozen=True, listing=listing) == "2.26.12.7.1"
    assert calls == [None, "2.26.12.7.1"]


@pytest.mark.parametrize("locked, allowed, releases, ok, says", [
    ("2.26.12.7.1", None, PYPI, True, "ships anton's newest final"),
    ("2.26.11.29.1", None, PYPI, False, "published a newer final"),
    # The allowance holds while anton has published no final since the candidate...
    ("2.26.12.7.2rc1", "2.26.12.7.2rc1", PYPI, True, "ships release candidate `2.26.12.7.2rc1` under"),
    # ...and stops once one is out.
    ("2.26.12.7.1rc1", "2.26.12.7.1rc1", PYPI, False, "no longer applies"),
    ("2.26.12.6.1rc2", "2.26.12.6.1rc2", PYPI, False, "no longer applies"),
    ("2.26.12.7.2rc1", None, PYPI, False, "No allowance names"),
    ("2.26.12.7.2rc1", "2.26.12.7.1rc1", PYPI, False, "No allowance names"),
    ("2.26.11.21.1", None, PYPI, False, "no installable file"),
    ("2.26.12.7.2rc1", "2.26.12.7.2rc1", {"2.26.12.7.2rc1": PYPI["2.26.12.7.2rc1"]}, False,
     "no installable final"),
])
def test_the_release_check(locked, allowed, releases, ok, says):
    passed, lines = lock.release_verdict(locked, releases, allowed)
    assert passed is ok
    assert says in " ".join(lines)


def test_the_release_summary_names_both_versions_and_the_allowance():
    _, lines = lock.release_verdict("2.26.12.7.2rc1", PYPI, "2.26.12.7.2rc1")
    assert lines[:3] == [
        "Locked: `anton-agent==2.26.12.7.2rc1` (release candidate).",
        "PyPI's newest final: `2.26.12.7.1`, uploaded 2026-12-07 00:43 UTC.",
        "anton has not published a final since `2.26.12.7.2rc1`.",
    ]


@pytest.mark.parametrize("locked, allowance, code", [
    ("2.26.12.7.1", "", 0),
    ("2.26.12.7.1rc1", '\n[tool.cowork.release.allow-prerelease]\nanton-agent = "2.26.12.7.1rc1"\n', 1),
])
def test_check_release_reads_the_lock_and_writes_the_summary(tmp_path, monkeypatch, locked, allowance, code):
    contract, pyproject, summary = tmp_path / "req.txt", tmp_path / "pyproject.toml", tmp_path / "summary.md"
    contract.write_text(f"anton-agent=={locked} \\\n    --hash=sha256:b\n")
    pyproject.write_text('[project]\ndependencies = []\n' + allowance)
    monkeypatch.setattr(lock, "CONTRACT", contract)
    monkeypatch.setattr(lock, "PYPROJECT", pyproject)
    monkeypatch.setattr(lock, "fetch_releases", lambda: PYPI)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert lock.check_release() == code
    assert f"anton-agent=={locked}" in summary.read_text()
    assert "2.26.12.7.1" in summary.read_text()


def test_a_pypi_blip_is_retried(monkeypatch):
    import io
    import json as _json
    import urllib.error
    answers = [urllib.error.URLError("reset"), io.BytesIO(_json.dumps({"files": []}).encode())]
    class Response:
        def __init__(self, body):
            self.body = body
        def __enter__(self):
            return self.body
        def __exit__(self, *exc):
            return False
    def urlopen(request, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Response(answer)
    monkeypatch.setattr(lock.urllib.request, "urlopen", urlopen)
    sleeps = []
    assert lock.fetch_releases(sleep=sleeps.append) == {}
    assert sleeps == [10]


def test_without_the_freeze_from_the_workflow_only_a_final_replaces_a_candidate(monkeypatch):
    # main's copy of the workflow before it read the freeze passes no FROZEN.
    monkeypatch.delenv("FROZEN", raising=False)
    assert lock.freeze_state() is None
    assert lock.choose("2.26.12.7.1rc1", PYPI, frozen=None) == "2.26.12.7.1"
    assert lock.choose("2.26.12.7.2rc1", PYPI, frozen=None) is None
    monkeypatch.setenv("FROZEN", "false")
    assert lock.freeze_state() is False
