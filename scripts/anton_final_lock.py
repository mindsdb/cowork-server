"""Name the anton-agent staging should lock, and check the release PR locks anton's final.

Staging runs anton's newest release candidate to test the agent code that
ships next. A production release may not: desktop installs exactly the anton
the lock names.

With no argument this prints the version `.github/workflows/anton-final-lock.yml`
relocks staging to, or nothing. Outside the release freeze that is PyPI's
newest candidate when it sorts above the lock; never a final, so a mid-week
anton hotfix final doesn't move staging. While staging is frozen it is PyPI's
newest final whenever the locked version was uploaded before it, so an older
final, or a candidate that sorts above the final but came before it, is
replaced too. A candidate cut after the final stays: it ships only under an
allowance. A newer final does not prove it carries the candidate's code; the
relock PR's CI is that check, and a person merges it.

With `--check-release` it fails unless the lock names PyPI's newest final. A
candidate that `[tool.cowork.release.allow-prerelease]` names passes only while
anton has published no final since it. The `final-release-lock` check runs this
on the staging -> main release PR.
"""

from datetime import datetime
import http.client
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

from packaging.utils import InvalidSdistFilename, InvalidWheelFilename, parse_sdist_filename, parse_wheel_filename
from packaging.version import InvalidVersion, Version

sys.path.insert(0, str(Path(__file__).resolve().parent))

from release_contract import ALLOWANCE_TABLE, CONTRACT, PIN, PYPROJECT, allowed_prereleases  # noqa: E402

PACKAGE = "anton-agent"
# The listing `uv lock` resolves from. PyPI's JSON API can list an upload
# before this does, and a final missing here fails the relock.
INDEX = f"https://pypi.org/simple/{PACKAGE}/"
# The lower bound of anton-agent in pyproject.toml's dependencies.
FLOOR = re.compile(rf'"{PACKAGE}>=([^,"]+)')
# anton-agent's line in pyproject.toml's table of allowed production pre-releases,
# with the table's header and the lines before it kept in group 1.
ALLOWANCE = re.compile(
    rf'(^\[{re.escape(".".join(ALLOWANCE_TABLE))}\]\n(?:(?!\[)[^\n]*\n)*?){re.escape(PACKAGE)} = "[^"\n]*"\n',
    re.MULTILINE,
)
# How long a run started by anton's release waits for PyPI to list the final.
WAIT_ATTEMPTS = 20
WAIT_SECONDS = 30.0


def sort_key(version: str) -> Version:
    return Version(version)


def is_final(version: str) -> bool:
    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    return not parsed.is_prerelease and not parsed.is_devrelease


def locked_version(export: str) -> str:
    for line in export.splitlines():
        match = PIN.match(line)
        if match and match.group(1) == PACKAGE:
            return match.group(2)
    raise ValueError(f"{PACKAGE} is not pinned in {CONTRACT.name}")


def is_candidate(version: str) -> bool:
    """A release candidate (or alpha, beta), not a dev build."""
    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    return parsed.is_prerelease and not parsed.is_devrelease


def final_replacement(locked: str, releases: dict[str, list[dict]]) -> str | None:
    """Before this workflow passed the freeze: the newest final above a locked candidate."""
    if is_final(locked):
        return None
    finals = [version for version, files in releases.items()
              if is_final(version) and installable(files) and sort_key(version) > sort_key(locked)]
    return max(finals, key=sort_key, default=None)


def candidate_replacement(locked: str, releases: dict[str, list[dict]]) -> str | None:
    """Outside the freeze: PyPI's newest installable candidate, if it sorts above `locked`."""
    candidates = [version for version, files in releases.items() if is_candidate(version) and installable(files)]
    newest = max(candidates, key=sort_key, default=None)
    return newest if newest is not None and sort_key(newest) > sort_key(locked) else None


def uploaded(files: list[dict]) -> datetime | None:
    """When PyPI first listed a version: its earliest file's upload time."""
    times = [datetime.fromisoformat(file["upload-time"]) for file in files if file.get("upload-time")]
    return min(times, default=None)


def newest_final(releases: dict[str, list[dict]]) -> str | None:
    """The newest final PyPI can install. A tag with no file never counts."""
    finals = [version for version, files in releases.items() if is_final(version) and installable(files)]
    return max(finals, key=sort_key, default=None)


def published_since(locked: str, final: str, releases: dict[str, list[dict]]) -> bool:
    """Whether `final` was uploaded after `locked`; True when PyPI has no time for `locked`."""
    locked_at, final_at = uploaded(releases.get(locked, [])), uploaded(releases.get(final, []))
    return locked_at is None or final_at is None or final_at > locked_at


def frozen_replacement(locked: str, releases: dict[str, list[dict]]) -> str | None:
    """During the freeze: PyPI's newest final, if it was uploaded after `locked`.

    Upload order, not version order, so an older final, and a candidate that
    sorts above the final but was uploaded before it, are replaced as well. A
    candidate uploaded after the final, such as `2.26.12.7.2rc1` after
    `2.26.12.7.1`, is newer work and stays.
    """
    newest = newest_final(releases)
    if newest is None or newest == locked or not published_since(locked, newest, releases):
        return None
    return newest


def choose(locked: str, releases: dict[str, list[dict]], *, frozen: bool | None) -> str | None:
    """`frozen` is None when an older copy of the workflow doesn't say: keep to finals then."""
    if frozen is None:
        return final_replacement(locked, releases)
    return frozen_replacement(locked, releases) if frozen else candidate_replacement(locked, releases)


def raise_floor(pyproject: str, final: str) -> str:
    """Set a release-candidate anton-agent floor to `final`. A candidate relock leaves the floor alone.

    A final floor stays: it names the oldest anton the server starts with. A
    candidate floor lets pip and uv pick newer candidates, and
    `release_contract.py --require-final` refuses it in a production release.
    During the freeze the final can sort below the candidate floor, which then
    drops to it.
    """
    floors = FLOOR.findall(pyproject)
    if len(floors) != 1:
        raise ValueError(f"Expected one {PACKAGE}>= floor in pyproject.toml, found {len(floors)}")
    if is_final(floors[0]):
        if sort_key(final) < sort_key(floors[0]):
            raise ValueError(f"{PACKAGE} {final} is older than the final floor {floors[0]}")
        return pyproject
    return FLOOR.sub(f'"{PACKAGE}>={final}', pyproject)


def drop_allowance(pyproject: str) -> str:
    """Remove anton-agent's production pre-release allowance, which no longer names the lock.

    The table and its other entries stay. An entry this can't remove, such as a
    quoted key, is refused rather than left to wave a later candidate through.
    """
    dropped = ALLOWANCE.sub(r"\1", pyproject)
    if PACKAGE in allowed_prereleases(dropped):
        raise ValueError(f"Could not remove {PACKAGE}'s entry from [{'.'.join(ALLOWANCE_TABLE)}]")
    return dropped


def installable(files: list[dict]) -> bool:
    return bool(files) and not all(file.get("yanked") for file in files)


def file_version(filename: str) -> str | None:
    """The version a wheel or sdist filename names, or None for any other file."""
    try:
        if filename.endswith(".whl"):
            return str(parse_wheel_filename(filename)[1])
        return str(parse_sdist_filename(filename)[1])
    except (InvalidWheelFilename, InvalidSdistFilename, InvalidVersion):
        return None


def releases_from_index(index: dict) -> dict[str, list[dict]]:
    """The simple index's files, grouped by the version each one names."""
    releases: dict[str, list[dict]] = {}
    for file in index["files"]:
        version = file_version(file["filename"])
        if version is not None:
            releases.setdefault(version, []).append(file)
    return releases


def fetch_releases(*, sleep=time.sleep, attempts: int = 3) -> dict[str, list[dict]]:
    """PyPI's listing, retried, since every hourly run now reads it."""
    request = urllib.request.Request(INDEX, headers={"Accept": "application/vnd.pypi.simple.v1+json"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return releases_from_index(json.load(response))
        except (OSError, http.client.HTTPException):  # URLError, timeouts and dropped connections
            if attempt + 1 == attempts:
                raise
            sleep(10)
    raise AssertionError("unreachable")


def announced_final(value: str) -> str | None:
    """The final anton's release says it published, if the value is one.

    The value only decides how long to wait for PyPI; what gets locked is
    still read from PyPI, so a wrong or missing value can't choose a version.
    """
    if value and is_final(value):
        return value
    if value:
        print(f"ignoring announced version {value!r}: not a final release", file=sys.stderr)
    return None


def releases_listing(announced: str | None, *, fetch=fetch_releases, sleep=time.sleep,
                     attempts: int = WAIT_ATTEMPTS, interval: float = WAIT_SECONDS) -> dict[str, list[dict]]:
    """PyPI's releases, once they list the announced final as installable.

    The simple index can trail an upload by a minute or two, so a run started
    by anton's release retries before deciding there is nothing to relock.
    """
    releases = fetch()
    for _ in range(attempts - 1):
        if announced is None or installable(releases.get(announced, [])):
            return releases
        print(f"PyPI doesn't list {PACKAGE}=={announced} yet; retrying in {interval:.0f}s", file=sys.stderr)
        sleep(interval)
        releases = fetch()
    if announced is not None and not installable(releases.get(announced, [])):
        raise RuntimeError(f"PyPI still doesn't list {PACKAGE}=={announced}; the periodic run will retry")
    return releases


def select(locked: str, *, frozen: bool | None, listing=None) -> str | None:
    """The version to relock `locked` to. Only a run that may lock a final waits for its announcement."""
    announced = announced_final(os.environ.get("ANNOUNCED_VERSION", "")) if frozen is not False else None
    return choose(locked, (listing or releases_listing)(announced), frozen=frozen)


def is_frozen() -> bool:
    """The workflow's reading of the `staging_frozen` repository property."""
    return os.environ.get("FROZEN", "").strip().lower() == "true"


def freeze_state() -> bool | None:
    """The freeze, or None when the workflow passes none (main's copy before it read the freeze)."""
    return is_frozen() if "FROZEN" in os.environ else None


def _when(files: list[dict]) -> str:
    at = uploaded(files)
    return at.strftime("%Y-%m-%d %H:%M UTC") if at else "an unknown time"


def release_verdict(locked: str, releases: dict[str, list[dict]], allowed: str | None) -> tuple[bool, list[str]]:
    """Whether a release may ship `locked`, and the lines that say why."""
    kind = "final" if is_final(locked) else "release candidate"
    lines = [f"Locked: `{PACKAGE}=={locked}` ({kind})."]
    newest = newest_final(releases)
    if newest is None:
        return False, lines + [f"PyPI lists no installable final {PACKAGE}."]
    lines.append(f"PyPI's newest final: `{newest}`, uploaded {_when(releases[newest])}.")
    if locked == newest:
        return True, lines + ["The release ships anton's newest final."]
    if not installable(releases.get(locked, [])):
        return False, lines + [f"PyPI has no installable file for `{locked}`. Lock `{newest}`."]
    if is_final(locked):
        return False, lines + [f"anton has published a newer final. Merge the anton relock PR into staging "
                               f"if one is open, or lock `{newest}`."]
    since = published_since(locked, newest, releases)
    lines.append(f"anton {'has' if since else 'has not'} published a final since `{locked}`.")
    if allowed == locked and not since:
        return True, lines + [f"The release ships release candidate `{locked}` under the "
                              f"[{'.'.join(ALLOWANCE_TABLE)}] allowance."]
    if allowed == locked:
        return False, lines + [f"The allowance for `{locked}` no longer applies because a final has been "
                               f"published since. Merge the anton relock PR into staging if one is open, "
                               f"or lock `{newest}`."]
    return False, lines + [f"No allowance names `{locked}`. Lock `{newest}`, or add the candidate to "
                           f"[{'.'.join(ALLOWANCE_TABLE)}] to ship it on purpose."]


def check_release() -> int:
    locked = locked_version(CONTRACT.read_text())
    allowed = allowed_prereleases(PYPROJECT.read_text()).get(PACKAGE)
    ok, lines = release_verdict(locked, fetch_releases(), allowed)
    report = "\n".join(f"- {line}" for line in lines)
    print(report, file=sys.stderr)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as handle:
            handle.write(f"### anton-agent in this release\n\n{report}\n")
    return 0 if ok else 1


def main() -> int:
    locked = locked_version(CONTRACT.read_text())
    frozen = freeze_state()
    version = select(locked, frozen=frozen)
    print(f"locked {PACKAGE}=={locked}; frozen: {frozen}; replacement: {version or 'none'}", file=sys.stderr)
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a") as handle:
            handle.write(f"locked={locked}\nversion={version or ''}\n")
    elif version:
        print(version)
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-release"]:
        raise SystemExit(check_release())
    if sys.argv[1:]:
        raise SystemExit(f"Unknown arguments: {sys.argv[1:]}")
    raise SystemExit(main())
