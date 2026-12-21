"""WSL checks for both local browser applications."""

from types import SimpleNamespace

from ovlab_benchctl import loopback


def test_windows_loopback_verifies_the_current_session(monkeypatch):
    responses = iter([b"", b"HTTP/1.1 200 OK\r\nx-ovlab-playground: pg-local\r\n",
                      b"HTTP/1.1 200 OK\r\nX-OVLAB-Playground: pg-different\r\n",
                      b"HTTP/1.0 200 OK\r\nContent-Type: text/html\r\n"])

    def request(command, **kwargs):
        assert command[-1] == "http://127.0.0.1:41230/"
        assert "pg-local" not in " ".join(command)
        return SimpleNamespace(stdout=next(responses))

    monkeypatch.setattr(loopback.shutil, "which", lambda name: "/windows/curl.exe")
    monkeypatch.setattr(loopback.subprocess, "run", request)
    monkeypatch.setattr(loopback.time, "sleep", lambda seconds: None)
    assert loopback.windows_reaches_session(41230, "X-OVLAB-Playground", "pg-local") is True
    assert loopback.windows_reaches_session(41230, "X-OVLAB-Playground", "pg-local") is False
    assert loopback.windows_reaches_session(41230, "X-OVLAB-Playground", "pg-local") is False
    monkeypatch.setattr(loopback.shutil, "which", lambda name: None)
    assert loopback.windows_reaches_session(41230, "X-OVLAB-Playground", "pg-local") is None
