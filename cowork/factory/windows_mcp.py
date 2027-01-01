"""Account-local Windows transport for the private Factory HTTP app."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from ctypes import wintypes
from pathlib import Path

# FILE_FLAG_FIRST_PIPE_INSTANCE and PIPE_REJECT_REMOTE_CLIENTS guard the pipe
# namespace and transport independently of the DACL on every instance.
_FIRST_INSTANCE = 0x00080000
_REJECT_REMOTE = 0x00000008
_FILE_LIST_DIRECTORY = 0x0001
_FILE_READ_ATTRIBUTES = 0x0080
_OPEN_REPARSE_POINT = 0x00200000


def _pipe_name(pid: int) -> str:
    return rf"\\.\pipe\cowork-factory-mcp-{pid}"


def protect(data: bytes) -> bytes:
    import pywintypes
    import win32crypt

    try:
        return win32crypt.CryptProtectData(data, None, None, None, None, 1)  # CRYPTPROTECT_UI_FORBIDDEN
    except pywintypes.error as error:
        raise PermissionError("could not protect the Factory credential") from error


def unprotect(data: bytes) -> bytes:
    import pywintypes
    import win32crypt

    try:
        return win32crypt.CryptUnprotectData(data, None, None, None, 1)[1]
    except pywintypes.error as error:
        raise PermissionError("could not open the Factory credential") from error


@contextmanager
def session_directory(home: Path, session_id: str):
    """Hold each session path component against rename or redirection until token cleanup."""
    import win32con
    import win32file

    from cowork.common.paths import PinnedDir

    path = home.resolve(strict=True)
    directory_access = _FILE_LIST_DIRECTORY | _FILE_READ_ATTRIBUTES
    directory_flags = win32con.FILE_FLAG_BACKUP_SEMANTICS | _OPEN_REPARSE_POINT
    share = win32con.FILE_SHARE_READ
    with ExitStack() as pins:
        # Hold off reparse changes until every directory contains a pinned
        # child. Windows can only set a directory reparse point when it is empty.
        with ExitStack() as preparing:
            for name in ("factory", "sessions", session_id):
                path = path / name
                path.mkdir(exist_ok=True)
                handle = win32file.CreateFile(str(path), directory_access, share, None,
                                              win32con.OPEN_EXISTING, directory_flags, None)
                preparing.callback(handle.Close)
                attributes = win32file.GetFileInformationByHandle(handle)[0]
                if not attributes & win32con.FILE_ATTRIBUTE_DIRECTORY or attributes & win32con.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise PermissionError("expected a Factory session directory")
                # Keep the same directory pinned against rename or deletion
                # while allowing atomic replacement of its children.
                pin = win32file.CreateFile(str(path), directory_access, share | win32con.FILE_SHARE_WRITE,
                                           None, win32con.OPEN_EXISTING, directory_flags, None)
                pins.callback(pin.Close)
            guard = win32file.CreateFile(
                str(path / f".engine-{uuid.uuid4().hex}.lock"), win32con.GENERIC_READ | win32con.DELETE,
                share, None, win32con.CREATE_NEW, win32con.FILE_FLAG_DELETE_ON_CLOSE, None,
            )
            pins.callback(guard.Close)
        yield PinnedDir(None, path)


def _private_pipe(*, first: bool):
    from asyncio.windows_utils import PipeHandle

    import pywintypes
    import win32api
    import win32con
    import win32pipe
    import win32security

    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
    try:
        user, _ = win32security.GetTokenInformation(token, win32security.TokenUser)
    finally:
        token.Close()
    acl = win32security.ACL()
    acl.AddAccessAllowedAce(win32security.ACL_REVISION, win32con.GENERIC_ALL, user)
    security = pywintypes.SECURITY_ATTRIBUTES()
    security.bInheritHandle = False
    security.SECURITY_DESCRIPTOR.SetSecurityDescriptorDacl(True, acl, False)
    handle = win32pipe.CreateNamedPipe(
        _pipe_name(os.getpid()), win32pipe.PIPE_ACCESS_DUPLEX | win32con.FILE_FLAG_OVERLAPPED |
        (_FIRST_INSTANCE if first else 0),
        win32pipe.PIPE_TYPE_BYTE | _REJECT_REMOTE, win32pipe.PIPE_UNLIMITED_INSTANCES,
        65536, 65536, 0, security,
    )
    return PipeHandle(handle.Detach())


class WindowsMcpListener:
    def __init__(self, app) -> None:
        import uvicorn
        from uvicorn.protocols.http.h11_impl import H11Protocol
        from uvicorn.server import ServerState

        loop = asyncio.get_running_loop()
        # CPython's public start_serving_pipe does not accept a security
        # descriptor. Supply owner-only handles to the same Proactor transport.
        proactor = loop._proactor
        config = uvicorn.Config(app, ws="none", lifespan="off", proxy_headers=False, access_log=False, log_config=None)
        config.load()
        self.state = ServerState()
        self.pending = _private_pipe(first=True)

        async def accept():
            try:
                while True:
                    try:
                        await proactor.accept_pipe(self.pending)
                    except BrokenPipeError:
                        replacement = _private_pipe(first=False)
                        self.pending.close()
                        self.pending = replacement
                        continue
                    accepted, self.pending = self.pending, _private_pipe(first=False)
                    try:
                        protocol = H11Protocol(config=config, server_state=self.state, app_state={})
                        loop._make_duplex_pipe_transport(accepted, protocol)
                    except BaseException:
                        accepted.close()
                        raise
            finally:
                self.pending.close()

        self.task = loop.create_task(accept(), name="factory-mcp-pipe")

    async def stop(self) -> None:
        self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        finally:
            # A task cancelled before its first instruction never owned the first handle.
            self.pending.close()
            for connection in tuple(self.state.connections):
                connection.shutdown()
            for task in tuple(self.state.tasks):
                task.cancel()
            await asyncio.gather(*self.state.tasks, return_exceptions=True)


def check_listener() -> None:
    connect(pid=os.getpid(), deadline=time.monotonic() + 0.25).close()


def connect(*, pid: int, deadline: float):
    """Open the issuing sidecar's named pipe, checking its PID before sending a capability."""
    import msvcrt

    import pywintypes
    import win32con
    import win32file

    name = _pipe_name(pid)
    while True:
        try:
            handle = win32file.CreateFile(
                name, win32con.GENERIC_READ | win32con.GENERIC_WRITE, 0, None, win32con.OPEN_EXISTING,
                win32con.SECURITY_SQOS_PRESENT, None,
            )
            break
        except pywintypes.error as error:
            if error.winerror not in {2, 231} or time.monotonic() >= deadline:
                raise OSError("Factory named pipe unavailable") from error
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    try:
        peer = wintypes.ULONG()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        get_pid = kernel.GetNamedPipeServerProcessId
        get_pid.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.ULONG))
        get_pid.restype = wintypes.BOOL
        if not get_pid(int(handle), ctypes.byref(peer)) or peer.value != pid:
            raise PermissionError("unexpected Factory pipe server")
        fd = msvcrt.open_osfhandle(int(handle), os.O_BINARY | os.O_RDWR)
        handle.Detach()
        return _PipeStream(fd)
    except BaseException:
        handle.Close()
        raise


class _PipeStream:
    """The stream methods http.client uses to send and receive one HTTP message."""

    def __init__(self, fd: int) -> None:
        self.file = os.fdopen(fd, "r+b", buffering=0)

    def sendall(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            sent = self.file.write(view)
            if not sent:
                raise BrokenPipeError("Factory pipe closed")
            view = view[sent:]

    def makefile(self, mode: str):
        return os.fdopen(os.dup(self.file.fileno()), mode)

    def close(self) -> None:
        self.file.close()

def _transport(folder: Path, expected_digest: str, deadline: float):
    from cowork.factory.mcp_bridge import read_token_bytes, scoped_token

    bundle = json.loads(unprotect(read_token_bytes(folder)))
    token = scoped_token(bundle, expected_digest)
    pid = bundle["sidecar_pid"]
    if type(pid) is not int or pid <= 0:
        raise ValueError("invalid Factory pipe server")
    return token, connect(pid=pid, deadline=deadline)


if __name__ == "__main__":
    from cowork.factory.mcp_bridge import main

    if len(sys.argv) != 3:
        sys.exit("usage: windows_mcp SESSION_FOLDER ENGINE_TOKEN_SHA256")
    main(folder=Path(sys.argv[1]), expected_digest=sys.argv[2], source=sys.stdin.buffer,
         output=sys.stdout.buffer, transport=_transport)
