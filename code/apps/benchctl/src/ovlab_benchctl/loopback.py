"""Verify the URL from a Windows browser's side of WSL localhost forwarding."""

import os
import shutil
import subprocess
import time


def windows_reaches_session(port: int, header: str, session_id: str) -> bool | None:
    """False means another HTTP service answered. None means no verification."""
    curl = shutil.which("curl.exe")
    if not curl:
        return None
    # WSL may need a moment to forward a newly bound port. Don't send the
    # expected session ID to a possibly unrelated server or follow redirects.
    for delay in (0, 0.15, 0.45):
        if delay:
            time.sleep(delay)
        try:
            result = subprocess.run(
                [curl, "-q", "--noproxy", "*", "--silent", "--max-time", "1",
                 "--dump-header", "-", "--output", "NUL", f"http://127.0.0.1:{port}/"],
                capture_output=True, timeout=2, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.stdout.startswith(b"HTTP/"):
            return any(name.lower() == header.lower().encode() and value.strip() == session_id.encode()
                       for name, _, value in (line.partition(b":") for line in result.stdout.splitlines()))
    return None


def in_wsl() -> bool:
    return bool(os.environ.get("WSL_INTEROP") or os.environ.get("WSL_DISTRO_NAME"))
