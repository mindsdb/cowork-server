"""Who counts as another account, and whether another account can write an entry (cowork.common.account_directory).

The account directory names each group's members, listed or by primary
group, and the administrators: every uid 0 account and the members of the
platform's administrator groups. Where it can't name them all, as for a
Linux host whose name services read sssd, a macOS group whose members the
system computes, or a tool that fails, the group's members are unknown, and
where the whole directory can't be read only uid 0 counts as an
administrator. cowork's readAccountDirectory and otherMembers pin the same
cases.
"""
from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from pathlib import Path

import pytest

from cowork.common import account_directory
from cowork.common.account_directory import (
    AccountDirectory,
    Exposure,
    GroupMembers,
    exposure_of,
    names_accounts_the_system_may_not_list,
    read_account_directory,
)
from tests._private_folders import with_gid, with_uid

posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX owners and modes")

#: dscl's answers on a Mac with one other person's account, ``guest-user``,
#: an administrator, ``admin-user``, and the user, ``me``. It answers the
#: search path of the policy in effect (SearchPath) and nothing for the
#: custom path, which a Mac on the automatic policy doesn't search.
_DSCL = {
    ("/Search", "-read", "/", "SearchPath"): "SearchPath: /Local/Default\n",
    (".", "-list", "/Groups", "PrimaryGroupID"): (
        "admin  80\neveryone  12\nstaff  20\nwheel  0\nproject  701\nteam  702\nsolo  703\n"
    ),
    (".", "-list", "/Groups", "GroupMembership"): (
        "admin  root admin-user me\nwheel  root\nproject  me admin-user\nteam  me\nsolo\n"
    ),
    (".", "-list", "/Groups", "NestedGroups"): "team  ABCDEFAB-CDEF-ABCD-EFAB-CDEF0000000C\n",
    (".", "-list", "/Users", "UniqueID"): "root  0\nadmin-user  501\nguest-user  502\nme  503\n",
    (".", "-list", "/Users", "PrimaryGroupID"): "root  0\nadmin-user  20\nguest-user  20\nme  20\n",
}


def _dscl(answers: dict[tuple[str, ...], str | None]):
    def run_dscl(args: Sequence[str]) -> str | None:
        return answers[tuple(args)]

    return run_dscl


def _macos(
    *, search: str | None = None, custom: str | None = None, memberships_unread: bool = False
) -> AccountDirectory | None:
    answers: dict[tuple[str, ...], str | None] = dict(_DSCL)
    if search is not None:
        answers[("/Search", "-read", "/", "SearchPath")] = search
    if custom is not None:
        answers[("/Search", "-read", "/", "CSPSearchPath")] = custom
    if memberships_unread:
        answers[(".", "-list", "/Groups", "GroupMembership")] = None
    return read_account_directory(platform="darwin", user="me", run_dscl=_dscl(answers))


def test_a_macs_directory_names_each_groups_members_listed_and_by_primary_group():
    directory = _macos()

    assert directory is not None
    assert directory.administrators == {"root", "admin-user", "me"}
    assert directory.administrator_uids == {0, 501, 503}
    # staff lists nobody, but it is the primary group of guest-user.
    assert directory.other_members(20) is GroupMembers.SOME
    # The user and an administrator are no other members.
    assert directory.other_members(701) is GroupMembers.NONE
    assert directory.other_members(703) is GroupMembers.NONE
    assert directory.other_members(0) is GroupMembers.NONE


def test_a_macs_computed_or_nested_group_has_members_nobody_can_name():
    directory = _macos()

    assert directory is not None
    # everyone lists nobody in dscl, though every account is in it.
    assert directory.other_members(12) is GroupMembers.UNKNOWN
    # team nests another group, whose members its own list doesn't show.
    assert directory.other_members(702) is GroupMembers.UNKNOWN
    # A gid the directory doesn't list.
    assert directory.other_members(4242) is GroupMembers.UNKNOWN


def test_a_mac_that_searches_another_directory_has_no_directory_to_read():
    assert _macos(search="SearchPath:\n /Local/Default\n /Active Directory/EXAMPLE/All Domains\n") is None
    assert _macos(search="SearchPath: /Local/Default /BSD/local\n") is not None


def test_a_mac_on_the_automatic_policy_whose_search_path_takes_an_ldap_node_from_dhcp_has_no_directory_to_read():
    # A Mac on the automatic search policy (SearchPolicy: NSPSearchPath)
    # searches the node DHCP names, such as an LDAP server's, while its
    # custom path (CSPSearchPath) still names only the local node, since the
    # Mac keeps that path but doesn't search it. That node's accounts may be
    # in a local group, so the reader asks for the search path in effect
    # (SearchPath) and reads no directory. Before, it asked for the custom
    # path, read the local node as whole, and missed those accounts, which
    # failed open.
    directory = _macos(
        search="SearchPath: /Local/Default /LDAPv3/dhcp.example.test\n", custom="CSPSearchPath: /Local/Default\n"
    )

    assert directory is None


def test_a_mac_whose_search_path_answer_names_no_node_has_no_directory_to_read():
    # dscl answers a key it doesn't hold with "No such key: <key>" and exit
    # status 0. That answer names no node, so the reader can't tell which
    # directory the Mac searches, and reads none. Before, an answer with no
    # node read as a Mac that searches only its local node.
    directory = _macos(search="No such key: SearchPath\n", custom="No such key: CSPSearchPath\n")

    assert directory is None


def test_a_directory_a_tool_cant_read_is_unknown():
    assert _macos(memberships_unread=True) is None


@pytest.mark.parametrize(
    ("conf", "unlisted"),
    [
        ("passwd: files systemd\ngroup: files systemd\nhosts: files dns\n", False),
        ("passwd: files [NOTFOUND=return] db\ngroup: compat\n", False),
        ("passwd: files sss\ngroup: files sss\n", True),
        ("passwd: files\ngroup: files ldap  # bound to LDAP\n", True),
        ("# group: files sss\npasswd: files\n", False),
        ("", False),
        (None, True),
    ],
    ids=["local-files", "bracketed-action", "sssd", "ldap", "commented-out", "missing-file", "unreadable-file"],
)
def test_a_linux_host_whose_name_services_may_not_list_every_account_has_no_directory(conf, unlisted):
    assert names_accounts_the_system_may_not_list(conf) is unlisted


@posix_only
def test_a_linux_directory_names_each_groups_members_listed_and_by_primary_group(tmp_path, monkeypatch):
    # The name services' own entries, as pwd.getpwall and grp.getgrall give
    # them on a Ubuntu host whose umask 002 makes the user's files writable by
    # the user's own group.
    import grp
    import pwd
    from types import SimpleNamespace

    def account(name: str, uid: int, gid: int) -> SimpleNamespace:
        return SimpleNamespace(pw_name=name, pw_uid=uid, pw_gid=gid)

    def group(name: str, gid: int, *members: str) -> SimpleNamespace:
        return SimpleNamespace(gr_name=name, gr_gid=gid, gr_mem=list(members))

    monkeypatch.setattr(
        pwd,
        "getpwall",
        lambda: [
            account("root", 0, 0),
            account("me", 1000, 1000),
            account("sudoer", 1001, 1001),
            account("wheeler", 1002, 1002),
            account("boss", 1003, 115),
            account("guest", 1004, 100),
        ],
    )
    monkeypatch.setattr(
        grp,
        "getgrall",
        lambda: [
            group("root", 0),
            group("me", 1000),
            group("sudo", 27, "sudoer"),
            group("wheel", 10, "wheeler"),
            group("admin", 115),
            group("users", 100),
            group("team", 2000, "me", "sudoer"),
            group("shared", 2001, "me", "guest"),
        ],
    )
    conf = tmp_path / "nsswitch.conf"
    conf.write_text("passwd: files systemd\ngroup: files systemd\n", encoding="utf-8")

    directory = read_account_directory(platform="linux", user="me", nsswitch=conf)

    assert directory is not None
    # sudo and wheel by their listed members, admin by its primary-group account.
    assert directory.administrators == {"root", "sudoer", "wheeler", "boss"}
    assert directory.administrator_uids == {0, 1001, 1002, 1003}
    # The user's own group, which lists nobody, has the user alone.
    assert directory.other_members(1000) is GroupMembers.NONE
    # The user and an administrator are no other members.
    assert directory.other_members(2000) is GroupMembers.NONE
    # users lists nobody, but it is the primary group of guest.
    assert directory.other_members(100) is GroupMembers.SOME
    assert directory.other_members(2001) is GroupMembers.SOME
    # A gid the name services don't list.
    assert directory.other_members(4242) is GroupMembers.UNKNOWN


def test_a_linux_host_that_reads_sssd_has_no_directory_to_read(tmp_path):
    conf = tmp_path / "nsswitch.conf"
    conf.write_text("passwd: files sss\ngroup: files sss\nshadow: files sss\n", encoding="utf-8")

    assert read_account_directory(platform="linux", user="me", nsswitch=conf) is None


@posix_only
def test_a_linux_name_switch_that_cant_be_read_leaves_the_directory_unknown(tmp_path):
    # A folder at the name can't be read as a file, whoever runs the test.
    conf = tmp_path / "nsswitch.conf"
    conf.mkdir()

    assert read_account_directory(platform="linux", user="me", nsswitch=conf) is None


def test_an_org_server_starts_no_process_to_read_the_directory(monkeypatch):
    # Every process an org pod starts is listed (tests/test_no_subprocess_static.py),
    # and only the desktop's checks read the directory.
    import subprocess

    def spawned(*_args, **_kwargs):
        raise AssertionError("an org server must start no process")

    monkeypatch.setattr(subprocess, "run", spawned)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")

    assert read_account_directory(platform="darwin", user="me") is None


@posix_only
def test_this_hosts_directory_reads_or_is_unknown():
    # The real reader, on this host: macOS reads dscl, Linux the name services.
    directory = read_account_directory()

    if directory is not None:
        assert 0 in directory.administrator_uids
        assert "root" in directory.administrators


_STAFF_WITH_A_GUEST = AccountDirectory(
    user="me",
    members={20: frozenset({"me", "guest-user"}), 701: frozenset({"me", "admin-user"}), 12: None},
    administrators=frozenset({"root", "admin-user"}),
    administrator_uids=frozenset({0, 501}),
)


@pytest.fixture
def directory_user(monkeypatch):
    # In the directory above "me" is 503. A Mac running the test can
    # otherwise be 501 or 502, the administrator or guest in this fixture.
    monkeypatch.setattr(os, "geteuid", lambda: 503)


@pytest.fixture
def staff_with_a_guest(monkeypatch, directory_user):
    monkeypatch.setattr(account_directory, "process_account_directory", lambda: _STAFF_WITH_A_GUEST)


def _entry(tmp_path: Path, mode: int, *, uid: int | None = None, gid: int = 20) -> os.stat_result:
    path = tmp_path / "entry"
    path.write_text("x", encoding="utf-8")
    path.chmod(mode)
    seen = with_gid(os.lstat(path), gid)
    return with_uid(seen, os.geteuid() if uid is None else uid)


@posix_only
@pytest.mark.usefixtures("staff_with_a_guest")
@pytest.mark.parametrize(
    ("mode", "uid", "gid", "exposure"),
    [
        (0o644, None, 20, None),
        (0o664, None, 701, None),
        (0o664, None, 20, Exposure.GROUP_WRITE),
        (0o664, None, 12, Exposure.GROUP_UNKNOWN),
        (0o664, None, 4242, Exposure.GROUP_UNKNOWN),
        (0o646, None, 701, Exposure.OTHER_WRITE),
        (0o644, 0, 20, None),
        (0o644, 501, 20, None),
        (0o600, 502, 701, Exposure.ANOTHER_OWNER),
    ],
    ids=[
        "the-users-own",
        "group-of-the-user-and-an-administrator",
        "group-with-another-member",
        "computed-group",
        "group-nobody-lists",
        "other-write",
        "roots",
        "an-administrators",
        "another-accounts",
    ],
)
def test_an_entry_is_exposed_only_when_another_account_can_write_it(tmp_path, mode, uid, gid, exposure):
    assert exposure_of(_entry(tmp_path, mode, uid=uid, gid=gid)) is exposure


@posix_only
def test_a_directory_that_cant_be_read_counts_only_root_as_an_administrator(tmp_path, monkeypatch, directory_user):
    monkeypatch.setattr(account_directory, "process_account_directory", lambda: None)

    assert exposure_of(_entry(tmp_path, 0o644, uid=0)) is None
    assert exposure_of(_entry(tmp_path, 0o644, uid=501)) is Exposure.ANOTHER_OWNER
    assert exposure_of(_entry(tmp_path, 0o664, gid=701)) is Exposure.GROUP_UNKNOWN


@posix_only
def test_a_links_own_mode_means_nothing(tmp_path, monkeypatch, directory_user):
    monkeypatch.setattr(account_directory, "process_account_directory", lambda: None)
    (tmp_path / "link").symlink_to(tmp_path / "anywhere")
    seen = with_uid(os.lstat(tmp_path / "link"), os.geteuid())
    assert stat.S_ISLNK(seen.st_mode)

    assert exposure_of(with_gid(seen, 4242)) is None
    assert exposure_of(with_uid(seen, 502)) is Exposure.ANOTHER_OWNER


@posix_only
def test_the_directory_is_read_only_when_an_entry_needs_it(tmp_path, monkeypatch):
    read: list[None] = []

    def reading():
        read.append(None)
        return _STAFF_WITH_A_GUEST

    monkeypatch.setattr(account_directory, "process_account_directory", reading)

    assert exposure_of(_entry(tmp_path, 0o644)) is None
    assert exposure_of(_entry(tmp_path, 0o646, uid=0)) is Exposure.OTHER_WRITE
    assert read == []
    exposure_of(_entry(tmp_path, 0o664))
    assert read == [None]
