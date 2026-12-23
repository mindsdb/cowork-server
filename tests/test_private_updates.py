"""Failed checks and I/O must leave desktop files intact for a retry."""

import errno
import os
import stat

import pytest

from cowork.common import private_project
from tests.test_private_project import (
    _bytes_and_file_number,
    _markers,
    _mode,
    _plant,
    _protect,
    desktop,  # noqa: F401 - pytest fixture
    posix_only,
)


@posix_only
@pytest.mark.parametrize("ignored", [False, True], ids=["error", "ignored"])
def test_cutting_a_hard_link_requires_the_executables_mode(tmp_path, monkeypatch, ignored):
    project = tmp_path / "project"
    project.mkdir()
    anton = project / ".anton"
    tool = _plant(anton, "artifacts/app/bin/tool", "#!/bin/sh\n")
    tool.chmod(0o775)
    twin = project.parent / "tool"
    os.link(tool, twin)
    fchmod = os.fchmod

    def fail_on_executable_copy(fd, mode):
        if mode == 0o700 and stat.S_ISREG(os.fstat(fd).st_mode):
            if ignored:
                return
            raise OSError(errno.EIO, "chmod failed")
        fchmod(fd, mode)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fchmod", fail_on_executable_copy)
        with pytest.raises(private_project.PrivateFolderRefused, match="tool") as refusal:
            _protect(project)
        assert refusal.value.reason == "second_name_not_cut"

    assert _markers(anton) == []
    assert list(tool.parent.iterdir()) == [tool]
    assert tool.samefile(twin) and _mode(twin) == 0o775
    _protect(project)
    assert not tool.samefile(twin)
    assert _mode(tool) == 0o700 and _mode(twin) == 0o775
    assert tool.read_bytes() == twin.read_bytes() == b"#!/bin/sh\n"


@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize(
    ("failure", "status"),
    [("io", 500), ("invalid_utf8", 500), ("changed", 409), ("foreign", 409)],
)
def test_partial_settings_update_requires_a_successful_checked_read(tmp_path, monkeypatch, failure, status):
    from fastapi import HTTPException

    from cowork import migrations
    from cowork.api.v1.endpoints import settings
    from cowork.common.settings import app_settings

    path = tmp_path / "settings"
    path.write_bytes(b"OTHER_SETTING=keep\n")
    before = _bytes_and_file_number(path)
    monkeypatch.setattr(settings, "_ENV_PATH", path)
    synced = []
    monkeypatch.setattr(migrations, "sync_env_vars_to_db", lambda session, values: synced.append(values))

    def failed_read(file):
        assert file == path
        if failure == "io":
            raise OSError(errno.EIO, "read failed")
        if failure == "invalid_utf8":
            return private_project.CheckedRead(data=b"\xff")
        if failure == "foreign":
            return private_project.CheckedRead(found=private_project.UsersFile.NOT_THE_USERS)
        return private_project.CheckedRead(changed=True)

    with monkeypatch.context() as patch:
        patch.setattr(app_settings, "read_checked_file", failed_read)
        with pytest.raises(HTTPException) as refused:
            settings._merge_raw_settings(content="NEW_SETTING=next", session=None)
        assert refused.value.status_code == status
    assert synced == []
    assert _bytes_and_file_number(path) == before

    settings._merge_raw_settings(content="NEW_SETTING=next", session=None)
    expected = {"OTHER_SETTING": "keep", "NEW_SETTING": "next"}
    assert synced == [expected]
    assert settings._read_env_dict() == expected


@pytest.mark.usefixtures("desktop")
def test_publish_preserves_existing_history_on_a_read_error_and_prepends_once_on_retry(monkeypatch):
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services import publish

    previous = {"reportId": "first"}
    item = {"reportId": "next"}
    publish._save_state({"publish_history": [previous], "other": "keep"}, scope=LOCAL_SCOPE)
    path = publish._state_path(scope=LOCAL_SCOPE)
    before = _bytes_and_file_number(path)

    def failed_read(file):
        assert file == path
        raise OSError(errno.EIO, "read failed")

    with monkeypatch.context() as patch:
        patch.setattr(publish, "read_the_users_file", failed_read)
        assert publish._history_for_read(scope=LOCAL_SCOPE) == []
        with pytest.raises(OSError) as refused:
            publish._record_publish(item, scope=LOCAL_SCOPE)
        assert refused.value.errno == errno.EIO
    assert _bytes_and_file_number(path) == before

    publish._record_publish(item, scope=LOCAL_SCOPE)
    assert publish._load_state(scope=LOCAL_SCOPE) == {"publish_history": [item, previous], "other": "keep"}
