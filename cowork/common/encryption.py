"""The Fernet keys the server seals stored secrets with.

Two sources, never both. With ``COWORK_KEY_FILE`` in the server's process
environment, the keys come from that file alone: one urlsafe-base64 Fernet key
per line, where the first line seals and every line opens (``MultiFernet``).
The server then never reads ``COWORK_MASTER_KEY`` or ``MASTER_KEY_PATH`` and
never makes a key. Without it, the legacy key applies: ``COWORK_MASTER_KEY``,
else the file at ``MASTER_KEY_PATH``, made on first use unless the deployment
was sealed under a key file (cowork.services.sealing.sealing_marker_present).
"""

import errno
import logging
import os
import stat
from functools import lru_cache
from pathlib import Path

from cryptography.fernet import Fernet, MultiFernet

from cowork.common.launch_environment import launch_value
from cowork.common.paths import O_NOFOLLOW, dir_open, pinned_dir

logger = logging.getLogger(__name__)

KEY_FILE_ENV = "COWORK_KEY_FILE"
# A key line is 44 bytes; a few hundred lines is far past any rotation.
MAX_KEY_FILE_BYTES = 64 * 1024


class KeyFileError(RuntimeError):
    """The key file is missing, unreadable or malformed, or sealed data exists
    while no key file is configured. The message names the cause and, for a
    malformed file, the line number. It never holds a key."""


class UnopenableSettingError(Exception):
    """A stored secret, a setting or a channel credential, that the server's
    key doesn't open. The message names its settings key, never a value."""

    def __init__(self, *, key: str) -> None:
        self.key = key
        super().__init__(f"The stored secret {key} doesn't open with the server's key.")


def key_file_path() -> Path | None:
    """The file ``COWORK_KEY_FILE`` names, read from the process environment
    only, so a line in cowork-home's ``.env`` can't set or move it. A local
    launch moves the variable out of ``os.environ`` once its settings load,
    so it is read through launch_value."""
    value = launch_value(KEY_FILE_ENV) or ""
    return Path(value) if value else None


def read_key_file(*, path: Path) -> tuple[Fernet, ...]:
    """Every key in ``path``, in order, so the first one seals. Blank lines are skipped."""
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise KeyFileError(f"{KEY_FILE_ENV} names {path}, which isn't a regular file.")
        if info.st_size > MAX_KEY_FILE_BYTES:
            raise KeyFileError(f"{KEY_FILE_ENV} names {path}, which is larger than a key file can be.")
        raw = path.read_bytes()
    except FileNotFoundError:
        raise KeyFileError(
            f"{KEY_FILE_ENV} names {path}, which doesn't exist. The host writes it before "
            "the stack starts; check that it ran and that the folder is bound into the container."
        ) from None
    except PermissionError:
        raise KeyFileError(f"{KEY_FILE_ENV} names {path}, which the server's user can't read.") from None
    except OSError as error:
        raise KeyFileError(f"{KEY_FILE_ENV} names {path}, which can't be read: {error.strerror}.") from None
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise KeyFileError(f"{path} isn't text: each line holds one Fernet key.") from None
    keys: list[Fernet] = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            keys.append(Fernet(line))
        except ValueError:
            raise KeyFileError(
                f"{path} line {number} isn't a Fernet key: each line holds 32 bytes in urlsafe base64."
            ) from None
    if not keys:
        raise KeyFileError(f"{path} holds no key.")
    return tuple(keys)


@lru_cache
def sealing_keys() -> MultiFernet | None:
    """The key file's keys when ``COWORK_KEY_FILE`` is set, else None."""
    path = key_file_path()
    return None if path is None else MultiFernet(read_key_file(path=path))


def warn_ignored_key_settings(*, master_key: str, master_key_path_set: bool, code_sandbox: str) -> None:
    """With a key file set, say which legacy key settings it overrides, and that
    agent code reads the key file while the code sandbox is off. The values
    are never logged."""
    if sealing_keys() is None:
        return
    if master_key:
        logger.warning(
            "COWORK_MASTER_KEY is ignored while COWORK_KEY_FILE is set",
            extra={"event": "key_setting_ignored"},
        )
    if master_key_path_set:
        logger.warning(
            "MASTER_KEY_PATH is ignored while COWORK_KEY_FILE is set",
            extra={"event": "key_setting_ignored"},
        )
    if code_sandbox == "off":
        logger.warning(
            "COWORK_CODE_SANDBOX is off, so agent code can read the key file COWORK_KEY_FILE names",
            extra={"event": "key_file_readable_by_agent_code"},
        )


def _load_or_create_master_key() -> bytes:
    from cowork.common.settings.app_settings import get_app_settings
    settings = get_app_settings()
    # A directly-provided key (COWORK_MASTER_KEY) wins over the file. Stateless
    # / cloud deploys set it from a Secret so the key is stable across pod
    # restarts and replicas; without it each pod would generate its own file
    # key and lose access to data encrypted by a previous pod.
    if settings.master_key:
        return settings.master_key.strip().encode()
    key_path = Path(settings.master_key_path)
    if settings.protect_desktop_project_dirs:
        key = _read_the_users_key(key_path)
        if key is not None:
            return key
    elif key_path.exists():
        return key_path.read_bytes().strip()
    # A new key beside data sealed under a key file would read every sealed
    # setting as unset, and leave a key on the disk the key file kept off it.
    from cowork.services.sealing import refuse_sealed_state_without_key_file

    refuse_sealed_state_without_key_file()
    key = Fernet.generate_key()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if not settings.protect_desktop_project_dirs:
        # A managed server keeps its operator's layout: the key is written as
        # before, through a link at the name, such as one to a volume that
        # keeps it, and then set to 0600.
        key_path.write_bytes(key)
        key_path.chmod(0o600)
        return key
    # On the desktop an exclusive 0600 create that follows no link, so a link
    # at the name, one to nothing included, never takes the new key
    # elsewhere, even one put there after _refuse_a_key_that_isnt_the_users.
    # It is made in the folder held open, and on Linux never in one on a
    # FUSE mount another account made, or whose mount can't be checked
    # (refuse_writing_on_others_fuse): that account's program would get the
    # key, whatever it answers for the name.
    from cowork.common.private_project import refuse_writing_on_others_fuse

    with pinned_dir(key_path.parent) as folder:
        refuse_writing_on_others_fuse(folder, path=key_path)
        try:
            fd = dir_open(folder, key_path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o600)
        except FileExistsError:
            # Another start made the key first: use that one, checked and
            # read as a key already there is, since another account that can
            # write the folder may have put its own key, or a link to one,
            # there after the check above.
            key = _read_the_users_key(key_path)
            if key is None:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(key_path)) from None
            return key
        with os.fdopen(fd, "wb") as stream:
            stream.write(key)
    return key


def _read_the_users_key(key_path: Path) -> bytes | None:
    """On the desktop, the key in the file at ``key_path``, read from the very file the check judged the user's own (_refuse_a_key_that_isnt_the_users); None when nothing is at the name.

    Another account that can still write the key's folder, as an older
    build left it, could rename its own key over the name between the check
    and a read by name, and the server would then seal settings with a key
    that account knows. So the key is opened, through the user's own link at
    the name as the check followed it, and read only when the opened file
    is the one the check judged (read_the_judged_file). Otherwise it raises
    PrivateFolderRefused, with reason ``changed``, and uses no key.
    """
    from cowork.common.private_project import PrivateFolderRefused, read_the_judged_file, shown_from_home

    judged = _refuse_a_key_that_isnt_the_users(key_path)
    if judged is None:
        return None
    key = read_the_judged_file(key_path, judged=judged)
    if key is None:
        raise PrivateFolderRefused(
            f"Cowork won't seal your settings with {shown_from_home(key_path)}: another file took its place while "
            "Cowork read it, as when another account replaces it. Restart Cowork to try again.",
            reason="changed",
        )
    return key.strip()


def _refuse_a_key_that_isnt_the_users(key_path: Path) -> os.stat_result | None:
    """On the desktop, raise PrivateFolderRefused for a key file at ``key_path`` that isn't the user's own; the stat of the file it judged the user's own, or None when nothing is at the name.

    An older build left the Cowork home open to other accounts where the
    umask allowed it. A key another account put there is one that account
    knows, so it could open every secret sealed with it, and a link there
    would send a new key wherever it points. A missing file passes, and the
    caller makes the key. The owners are is_the_users_file's. The user's own
    link to nothing, such as one to a key on a disk that isn't connected, is
    refused too, with reason ``link_to_nothing`` and a message that says so
    (is_the_users_link_to_nothing): a new key there would leave the settings
    sealed with the old one unreadable.
    """
    from cowork.common.private_project import (
        PrivateFolderRefused,
        is_the_users_link_to_nothing,
        shown_from_home,
        the_users_own_file,
    )

    if not os.path.lexists(key_path):
        return None
    judged = the_users_own_file(key_path)
    if judged is not None:
        return judged
    if is_the_users_link_to_nothing(key_path):
        raise PrivateFolderRefused(
            f"{shown_from_home(key_path)} is a link to nothing, so Cowork can't read the key that seals your "
            "settings. Reconnect the disk or folder that holds the key, or move the key into place, and restart "
            "Cowork. Or remove the link, and Cowork makes a new key: the settings it sealed before, such as API "
            "keys, then need to be entered again.",
            reason="link_to_nothing",
        )
    raise PrivateFolderRefused(
        f"{shown_from_home(key_path)} belongs to another account on this computer, or is a link to a file that "
        "isn't yours, so Cowork won't seal your settings with it: that account could open them. Remove it, or "
        "ask an administrator to, and restart Cowork. Cowork then makes a new key, and the settings it sealed "
        "before, such as API keys, need to be entered again.",
        reason="another_account",
    )


@lru_cache
def get_fernet() -> Fernet | MultiFernet:
    keys = sealing_keys()
    return keys if keys is not None else Fernet(_load_or_create_master_key())


def encrypt(plaintext: str) -> str:
    return get_fernet().encrypt(plaintext.encode()).decode()


def decrypt(token: str) -> str:
    return get_fernet().decrypt(token.encode()).decode()
