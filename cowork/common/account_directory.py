"""Who counts as another account on macOS and Linux, and whether another account can write an entry.

An entry is exposed when another account can write it (exposure_of): another
account owns it, or it has the other-write bit, or it has the group-write bit
and its group has a member other than the user and the administrators, or a
member nobody can name. Another account is any account other than the user,
root (every account with uid 0) and the administrators: the members of the
platform's administrator groups (ADMINISTRATOR_GROUPS), listed or by primary
group, who can already act as root. A link's own mode means nothing.

The groups and their members come from the account directory, which the
process reads once, and only when an entry needs it: an owner other than the
user and root, or a group-writable entry (process_account_directory). On
Linux it is read through the system's name services (Python's grp and pwd,
which read what ``getent`` reads), and on macOS from the local directory by
``dscl``. It can't be read on a Linux host whose name services read accounts
from a service that may not list them whole, such as sssd joined to Active
Directory, on a Mac whose search path in effect names another directory or
no node, or when a tool fails.
Only uid 0 then counts as an administrator, and every group-writable entry
counts as exposed. cowork's ``readAccountDirectory`` and ``otherMembers``
(src/main/private-files.ts) read the same sources with the same unknown
cases, and anton reads them the same way.

Windows has no grp or pwd module, and every server module that reads the
settings imports this one (through private_project), so they are imported
only where the directory is read, on macOS or Linux.
"""

from __future__ import annotations

import functools
import os
import re
import stat
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

from cowork.common.launch_environment import launch_value

#: The groups whose members can already act as root: macOS's ``admin``, and
#: on Linux ``sudo`` (Debian, Ubuntu), ``wheel`` (Fedora, Arch) and ``admin``
#: (older Ubuntu). cowork's ``ADMINISTRATOR_GROUPS`` names the same ones.
ADMINISTRATOR_GROUPS: Mapping[str, tuple[str, ...]] = {"darwin": ("admin",), "linux": ("sudo", "wheel", "admin")}

#: macOS's groups whose members opendirectoryd computes rather than lists, so
#: ``dscl`` names none of them, though every local account is in
#: ``everyone`` and ``localaccounts``.
COMPUTED_GROUPS_ON_MACOS = (
    "everyone",
    "localaccounts",
    "netaccounts",
    "authedusers",
    "interactusers",
    "netusers",
    "consoleusers",
)

#: The name services that list every account and group: the local files and
#: systemd's own accounts. A directory service such as sss, ldap or winbind
#: lists only what it has cached, or nothing, by default.
LISTED_NAME_SERVICES = frozenset({"files", "compat", "systemd", "altfiles", "extrausers", "db"})

NSSWITCH_CONF = Path("/etc/nsswitch.conf")

#: How long one directory tool may run, in seconds.
_TOOL_TIMEOUT = 10

#: dscl's read of the search path the Mac uses now (_search_path_nodes).
#: ``SearchPath`` is the path of the policy in effect, the custom one or the
#: automatic one, while ``CSPSearchPath`` holds the custom path even where
#: the Mac runs the automatic policy (``SearchPolicy: NSPSearchPath``), which
#: adds a node DHCP names, such as an LDAP server's. anton's
#: ``_DSCL_SEARCH_PATH`` and cowork's ``DSCL_SEARCH_PATH`` ask the same key.
_DSCL_SEARCH_PATH = ("/Search", "-read", "/", "SearchPath")

#: ``dscl``'s standard output for its arguments, or None when it fails to run
#: or exits with an error.
DsclRunner = Callable[[Sequence[str]], "str | None"]


class GroupMembers(StrEnum):
    """Whether a group has a member other than the user and the administrators (AccountDirectory.other_members)."""

    NONE = "none"
    SOME = "some"
    #: The group's members can't all be named: a computed or nested group on
    #: macOS, a group the directory doesn't list, or a directory that can't be
    #: read.
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class AccountDirectory:
    """The groups and who is in them, as read_account_directory read them."""

    #: The user's own account name.
    user: str
    #: Each group's members by its gid: its listed members and every account
    #: whose primary group it is, by name, or None for a group whose members
    #: can't all be named. A group missing here could not be listed.
    members: Mapping[int, frozenset[str] | None]
    #: The accounts that can already act as root: every uid 0 account and the
    #: members of the administrator groups, by name.
    administrators: frozenset[str]
    #: The same accounts by uid, 0 included.
    administrator_uids: frozenset[int]

    def other_members(self, gid: int) -> GroupMembers:
        """Whether the group ``gid`` has a member other than the user and the administrators."""
        members = self.members.get(gid)
        if members is None:
            return GroupMembers.UNKNOWN
        if any(name != self.user and name not in self.administrators for name in members):
            return GroupMembers.SOME
        return GroupMembers.NONE


class _Account(NamedTuple):
    """An account the directory lists: its name, its uid and its primary group's gid."""

    name: str
    uid: int
    gid: int


class _Group(NamedTuple):
    """A group the directory lists: its name, its gid and the members it lists by name."""

    name: str
    gid: int
    #: The members it lists by name, or None when they can't all be named.
    members: tuple[str, ...] | None


def read_account_directory(
    *,
    platform: str = sys.platform,
    user: str | None = None,
    run_dscl: DsclRunner | None = None,
    nsswitch: Path = NSSWITCH_CONF,
) -> AccountDirectory | None:
    """Read the groups and the accounts in them; None where they can't be read.

    On Linux it reads them through the system's name services (grp and pwd),
    unless /etc/nsswitch.conf names a service that may not list them whole
    (names_accounts_the_system_may_not_list). On macOS it reads the local
    directory with ``dscl`` (``run_dscl``), unless the search path in effect
    names another directory, as on a Mac bound to Active Directory or LDAP
    or one whose automatic policy took an LDAP node from DHCP, or names no
    node (_search_path_nodes), and a computed or nested group's members are
    unknown. ``user`` is the user's account name, by default the effective
    uid's. Elsewhere it reads nothing.
    """
    if platform != "darwin" and not platform.startswith("linux"):
        return None
    if user is None:
        import pwd

        try:
            user = pwd.getpwuid(os.geteuid()).pw_name
        except KeyError:
            return None
    if platform == "darwin":
        listed = _list_macos_directory(run_dscl or _dscl_output)
    else:
        listed = _list_linux_directory(nsswitch)
    if listed is None:
        return None
    accounts, groups = listed
    return _directory_from(accounts, groups, user=user, platform=platform)


@functools.cache
def process_account_directory() -> AccountDirectory | None:
    """The account directory, read once per process, on its first use (read_account_directory)."""
    return read_account_directory()


def is_administrator(uid: int) -> bool:
    """Whether the account ``uid`` can already act as root: uid 0, or a member of an administrator group.

    The account directory is read only for a uid other than 0. Where it can't
    be read, only uid 0 counts.
    """
    if uid == 0:
        return True
    directory = process_account_directory()
    return directory is not None and uid in directory.administrator_uids


def other_members(gid: int) -> GroupMembers:
    """Whether the group ``gid`` has a member other than the user and the administrators; UNKNOWN where the directory can't be read."""
    directory = process_account_directory()
    return GroupMembers.UNKNOWN if directory is None else directory.other_members(gid)


class Exposure(StrEnum):
    """Why another account can write an entry (exposure_of)."""

    #: An account other than the user, root and the administrators owns it.
    ANOTHER_OWNER = "another_owner"
    #: Its other-write bit is set.
    OTHER_WRITE = "other_write"
    #: Its group-write bit is set, and its group has a member other than the
    #: user and the administrators.
    GROUP_WRITE = "group_write"
    #: Its group-write bit is set, and its group's members can't all be named.
    GROUP_UNKNOWN = "group_unknown"


def exposure_of(st: os.stat_result) -> Exposure | None:
    """Why another account can write the entry whose lstat is ``st``, or None when none can.

    A link's own mode means nothing, so a link is exposed only by its owner.
    The account directory is read only for an owner other than the user and
    root, or for a group-writable entry.
    """
    if st.st_uid != os.geteuid() and not is_administrator(st.st_uid):
        return Exposure.ANOTHER_OWNER
    if stat.S_ISLNK(st.st_mode):
        return None
    if st.st_mode & stat.S_IWOTH:
        return Exposure.OTHER_WRITE
    if not st.st_mode & stat.S_IWGRP:
        return None
    members = other_members(st.st_gid)
    if members is GroupMembers.NONE:
        return None
    return Exposure.GROUP_WRITE if members is GroupMembers.SOME else Exposure.GROUP_UNKNOWN


def names_accounts_the_system_may_not_list(conf: str | None) -> bool:
    """Whether /etc/nsswitch.conf, whose text is ``conf``, reads accounts or groups from a service that may not list them whole.

    sssd with ``enumerate = false``, its default, does on a Linux host joined
    to Active Directory or LDAP: a local group may then be the primary group
    of accounts the name services don't list. ``conf`` is None for a file
    that exists but can't be read, which is the cautious answer, True. A
    missing file is read as empty: glibc then reads the local files, and
    musl, which has no name services, reads only those.
    """
    if conf is None:
        return True
    for line in conf.splitlines():
        database = re.match(r"^\s*(passwd|group)\s*:(.*)$", line.split("#", 1)[0])
        if database is None:
            continue
        # A bracketed action, such as [NOTFOUND=return], names no service.
        services = re.sub(r"\[[^\]]*\]", " ", database[2]).split()
        if any(service not in LISTED_NAME_SERVICES for service in services):
            return True
    return False


def _read_nsswitch(path: Path) -> str | None:
    """The text of the name-service switch at ``path``: empty when it is missing, None when it can't be read."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    except OSError:
        return None


def _list_linux_directory(nsswitch: Path) -> tuple[list[_Account], list[_Group]] | None:
    """The accounts and groups the name services list, or None when they may not list them whole."""
    import grp
    import pwd

    if names_accounts_the_system_may_not_list(_read_nsswitch(nsswitch)):
        return None
    accounts = [_Account(entry.pw_name, entry.pw_uid, entry.pw_gid) for entry in pwd.getpwall()]
    groups = [_Group(entry.gr_name, entry.gr_gid, tuple(entry.gr_mem)) for entry in grp.getgrall()]
    return accounts, groups


def _org_mode() -> bool:
    """Whether the server runs in org tenancy, where it starts no process (tests/test_no_subprocess_static.py).

    It reads COWORK_TENANCY_MODE from the launch environment, as the
    settings chain does (app_settings._env_file_chain), and never the
    settings: the desktop's chain reads the directory while app_settings is
    still importing, through env_file_may_be_read, before get_app_settings
    exists.
    """
    return launch_value("COWORK_TENANCY_MODE") == "org"


def _dscl_output(args: Sequence[str]) -> str | None:
    """The standard output of ``/usr/bin/dscl`` with ``args``, or None when it fails to run or exits with an error.

    Only the desktop's checks ask, on macOS, with fixed arguments. In org
    tenancy it starts nothing and answers None, so the directory reads as
    unknown.
    """
    if _org_mode():
        return None
    try:
        done = subprocess.run(
            ["/usr/bin/dscl", *args], capture_output=True, text=True, timeout=_TOOL_TIMEOUT, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _dscl_list(run_dscl: DsclRunner, record_path: str, key: str) -> list[list[str]] | None:
    """``dscl . -list <record_path> <key>``'s lines: a record's name, then the key's values, split on blanks."""
    output = run_dscl([".", "-list", record_path, key])
    if output is None:
        return None
    return [fields for fields in (line.split() for line in output.splitlines()) if fields]


def _search_path_nodes(output: str) -> tuple[str, ...]:
    """The directory nodes that ``dscl /Search -read / SearchPath`` (_DSCL_SEARCH_PATH) names in its output ``output``, in order; none where the output holds no ``SearchPath`` key.

    dscl writes a key's values on the key's line, after the key, or, where a
    value holds a space, such as ``/Active Directory/CORP/All Domains``, one
    value to a line below it, each such line starting with a space. Only the
    values of the ``SearchPath`` key count. dscl answers a key it doesn't
    hold with ``No such key: SearchPath`` and exit status 0, which names no
    node, so the caller can't tell which directory the Mac searches.
    """
    nodes: list[str] = []
    in_the_key = False
    for line in output.splitlines():
        if line.startswith(" "):
            if in_the_key and line.strip():
                nodes.append(line.strip())
            continue
        key, colon, values = line.partition(":")
        in_the_key = bool(colon) and key == "SearchPath"
        if in_the_key:
            nodes.extend(values.split())
    return tuple(nodes)


def _searches_another_directory(nodes: Iterable[str]) -> bool:
    """Whether the search path's ``nodes`` (_search_path_nodes) hold a directory node beyond the local ones, ``/Local/...`` and ``/BSD/...``, whose accounts the local node doesn't list.

    A Mac bound to Active Directory or LDAP, or one whose automatic policy
    takes an LDAP node from DHCP, searches such a node.
    """
    return any(not node.startswith(("/Local/", "/BSD/")) for node in nodes)


def _list_macos_directory(run_dscl: DsclRunner) -> tuple[list[_Account], list[_Group]] | None:
    """The local directory's accounts and groups by ``dscl``, or None when it can't be read, or when the search path in effect names no node or another directory."""
    search_path = run_dscl(_DSCL_SEARCH_PATH)
    gids = _dscl_list(run_dscl, "/Groups", "PrimaryGroupID")
    memberships = _dscl_list(run_dscl, "/Groups", "GroupMembership")
    nested = _dscl_list(run_dscl, "/Groups", "NestedGroups")
    uids = _dscl_list(run_dscl, "/Users", "UniqueID")
    primary = _dscl_list(run_dscl, "/Users", "PrimaryGroupID")
    if None in (search_path, gids, memberships, nested, uids, primary):
        return None
    nodes = _search_path_nodes(search_path)
    if not nodes or _searches_another_directory(nodes):
        return None
    listed = {name: list(members) for name, *members in memberships}
    unnamed = {name for name, *_nodes in nested} | set(COMPUTED_GROUPS_ON_MACOS)
    groups = [
        _Group(name, int(gid), None if name in unnamed else tuple(listed.get(name, ())))
        for name, gid, *_rest in (fields for fields in gids if len(fields) >= 2)
        if _is_id(gid)
    ]
    primary_gid = {fields[0]: int(fields[1]) for fields in primary if len(fields) >= 2 and _is_id(fields[1])}
    accounts = [
        _Account(name, int(uid), primary_gid[name])
        for name, uid, *_rest in (fields for fields in uids if len(fields) >= 2)
        if _is_id(uid) and name in primary_gid
    ]
    return accounts, groups


def _is_id(text: str) -> bool:
    """Whether ``text`` is a uid or gid as the directory writes one, such as ``20`` or ``-2``."""
    return re.fullmatch(r"-?\d+", text) is not None


def _directory_from(
    accounts: Iterable[_Account], groups: Iterable[_Group], *, user: str, platform: str
) -> AccountDirectory:
    """The AccountDirectory the listed ``accounts`` and ``groups`` make for ``user`` on ``platform``."""
    accounts = list(accounts)
    members: dict[int, set[str] | None] = {}
    gid_of: dict[str, int] = {}
    for group in groups:
        gid_of[group.name] = group.gid
        if group.members is None or members.get(group.gid, set()) is None:
            members[group.gid] = None
        else:
            members.setdefault(group.gid, set()).update(group.members)
    for account in accounts:
        known = members.get(account.gid)
        if known is not None:
            known.add(account.name)
    administrators = {account.name for account in accounts if account.uid == 0} | {"root"}
    for name in ADMINISTRATOR_GROUPS.get("linux" if platform.startswith("linux") else platform, ()):
        gid = gid_of.get(name)
        if gid is not None:
            administrators.update(members.get(gid) or ())
    return AccountDirectory(
        user=user,
        members={gid: None if names is None else frozenset(names) for gid, names in members.items()},
        administrators=frozenset(administrators),
        administrator_uids=frozenset({0, *(account.uid for account in accounts if account.name in administrators)}),
    )
