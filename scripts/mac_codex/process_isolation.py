"""Exercise the candidate runtime in an isolated Mac job, without inference or credentials."""

import subprocess
import sys
from pathlib import Path

import pytest
from openai_codex.client import CodexClient, CodexConfig
from openai_codex.generated.v2_all import CommandExecResponse

from cowork.coding.check_sandbox import CheckPolicy, sandboxed_argv
from cowork.coding.contracts import PermissionMode
from cowork.coding.engines.codex_config import permissions_profile

# Only query the disposable fixture below. Report the result without emitting
# process data. A missing process or broken probe must never count as a denial.
PROBE = """
import ctypes as c
import errno
import sys
from pathlib import Path

assert Path("input").read_text() == "fixture"
mib = (c.c_int * 3)(1, 49, int(sys.argv[1]))  # CTL_KERN, KERN_PROCARGS2, fixture pid
buffer = c.create_string_buffer(262144)
size = c.c_size_t(len(buffer))
if c.CDLL(None, use_errno=True).sysctl(mib, 3, buffer, c.byref(size), None, 0):
    if c.get_errno() not in (errno.EPERM, errno.EACCES):
        raise RuntimeError("unexpected process query failure")
    print("denied")
else:
    assert b"fixture-argument" in buffer.raw and b"FIXTURE=synthetic" in buffer.raw
    print("visible")
"""


@pytest.fixture
def fixture_command(tmp_path):
    (tmp_path / "input").write_text("fixture")
    with subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", "import sys; print('ready', flush=True); sys.stdin.read()", "fixture-argument"],
        env={"FIXTURE": "synthetic"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as child:
        try:
            assert child.stdout.readline() == b"ready\n"
            command = [sys.executable, "-I", "-S", "-c", PROBE, str(child.pid)]
            control = subprocess.check_output(command, cwd=tmp_path, text=True, timeout=15)
            assert control.strip() == "visible"
            yield command
            assert child.poll() is None
        finally:
            child.terminate()


@pytest.mark.parametrize("mode", [PermissionMode.read_only, PermissionMode.workspace])
@pytest.mark.parametrize("network", [False, True])
def test_mac_process_isolation(tmp_path: Path, fixture_command, mode, network):
    home = tmp_path / "codex-home"
    home.mkdir()
    env = {"CODEX_HOME": str(home)}
    client = CodexClient(
        config=CodexConfig(
            cwd=str(tmp_path), env=env,
            config_overrides=tuple(permissions_profile(mode, network_access=network)),
            client_name="test", client_title="test",
        ),
        approval_handler=lambda *_: {"decision": "decline"},
    )
    client.start()
    try:
        client.initialize()
        result = client.request(
            "command/exec", {"command": fixture_command, "cwd": str(tmp_path), "timeoutMs": 30000},
            response_model=CommandExecResponse,
        )
        assert result.exit_code == 0, result.stderr
        assert result.stdout.strip() == "denied"
    finally:
        client.close()

    policy = CheckPolicy.for_task(mode, network)
    check = subprocess.run(
        sandboxed_argv(fixture_command, policy, [tmp_path]),
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=True,
    )
    assert check.stdout.strip() == "denied"
