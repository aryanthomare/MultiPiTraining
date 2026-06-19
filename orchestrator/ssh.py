"""Thin paramiko wrapper: run commands, stream output, and sync directories.

Pure-Python SSH/SFTP so the Windows control PC needs no native OpenSSH or rsync.
Remote (Pi) paths are POSIX strings; local paths use ``pathlib``.
"""
from __future__ import annotations

import socket
import time
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Optional

import paramiko


def _ipv4_socket(host: str, port: int, timeout: int) -> Optional[socket.socket]:
    """Open a TCP socket to ``host`` over IPv4, or return None if unavailable.

    mDNS ``.local`` names commonly resolve to *both* an IPv6 link-local address
    and an IPv4 one, and on Windows ``getaddrinfo`` often returns the IPv6 entry
    first. paramiko would then try that link-local address and the handshake gets
    reset ("Error reading SSH protocol banner", WinError 10054). Connecting the
    IPv4 socket ourselves and handing it to paramiko sidesteps that. If the host
    has no IPv4 address (e.g. an IPv6 literal), we return None and let paramiko
    resolve normally.
    """
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    except socket.gaierror:
        return None
    for af, socktype, proto, _, addr in infos:
        sock = socket.socket(af, socktype, proto)
        sock.settimeout(timeout)
        try:
            sock.connect(addr)
            return sock
        except OSError:
            sock.close()
    return None


class PiConnection:
    """An SSH+SFTP session to a single Raspberry Pi."""

    def __init__(
        self,
        host: str,
        user: str,
        key_filename: Optional[str] = None,
        password: Optional[str] = None,
        port: int = 22,
        timeout: int = 15,
    ):
        self.host = host
        self.user = user
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        # Prefer IPv4: dual-stack .local names otherwise hand paramiko an IPv6
        # link-local address first, which resets mid-banner on Windows.
        sock = _ipv4_socket(host, port, timeout)
        self.client.connect(
            hostname=host,
            port=port,
            username=user,
            key_filename=key_filename,
            password=password,
            timeout=timeout,
            allow_agent=True,
            look_for_keys=key_filename is None and password is None,
            sock=sock,
        )
        self._sftp: Optional[paramiko.SFTPClient] = None

    # -- command execution -------------------------------------------------
    def run(self, command: str):
        """Run a command to completion. Returns (exit_code, stdout, stderr)."""
        _, stdout, stderr = self.client.exec_command(command)
        exit_code = stdout.channel.recv_exit_status()
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        return exit_code, out, err

    def run_stream(self, command: str, on_line: Callable[[str], None]) -> int:
        """Run a command, invoking ``on_line`` for each stdout line in real time.

        A pty is requested so the remote process flushes line-by-line; stderr is
        merged into the same stream. Returns the remote exit code.
        """
        transport = self.client.get_transport()
        channel = transport.open_session()
        channel.get_pty()
        channel.exec_command(command)
        buffer = b""
        while True:
            while channel.recv_ready():
                buffer += channel.recv(8192)
                *lines, buffer = buffer.split(b"\n")
                for line in lines:
                    on_line(line.decode("utf-8", errors="replace").rstrip("\r"))
            if channel.exit_status_ready() and not channel.recv_ready():
                break
            time.sleep(0.05)
        if buffer:
            on_line(buffer.decode("utf-8", errors="replace").rstrip("\r"))
        return channel.recv_exit_status()

    # -- file transfer -----------------------------------------------------
    @property
    def sftp(self) -> paramiko.SFTPClient:
        if self._sftp is None:
            self._sftp = self.client.open_sftp()
        return self._sftp

    def resolve(self, remote_path: str) -> str:
        """Expand a leading ``~`` to this user's home dir (SFTP has no shell).

        Needed because each Pi may log in as a different user (e.g. rpi0/rpi1),
        so home-relative paths like ``~/multipi`` must be made absolute for SFTP.
        Shell commands run via :meth:`run` expand ``~`` themselves and don't need this.
        """
        if remote_path.startswith("~"):
            home = self.sftp.normalize(".")
            rest = remote_path[1:].lstrip("/")
            return f"{home}/{rest}" if rest else home
        return remote_path

    def makedirs(self, remote_dir: str) -> None:
        """Recursively create a remote directory (mkdir -p)."""
        parts = PurePosixPath(remote_dir).parts
        current = ""
        for part in parts:
            current = f"{current}/{part}" if current else part
            if current in ("", "/"):
                continue
            try:
                self.sftp.stat(current)
            except FileNotFoundError:
                self.sftp.mkdir(current)

    def put_dir(self, local_dir, remote_dir: str, exclude: Optional[Iterable[str]] = None) -> int:
        """Upload a local directory tree to ``remote_dir`` via SFTP.

        ``exclude`` is a set of path *components* to skip (e.g. ``__pycache__``).
        Returns the number of files transferred.
        """
        exclude = set(exclude or ())
        local_dir = Path(local_dir)
        remote_dir = self.resolve(remote_dir)
        self.makedirs(remote_dir)
        count = 0
        for path in sorted(local_dir.rglob("*")):
            rel = path.relative_to(local_dir)
            if any(part in exclude for part in rel.parts):
                continue
            remote_path = str(PurePosixPath(remote_dir, *rel.parts))
            if path.is_dir():
                self.makedirs(remote_path)
            else:
                self.makedirs(str(PurePosixPath(remote_path).parent))
                self.sftp.put(str(path), remote_path)
                count += 1
        return count

    def get(self, remote_path: str, local_path) -> None:
        remote_path = self.resolve(remote_path)
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self.sftp.get(remote_path, str(local_path))

    def close(self) -> None:
        if self._sftp is not None:
            self._sftp.close()
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
