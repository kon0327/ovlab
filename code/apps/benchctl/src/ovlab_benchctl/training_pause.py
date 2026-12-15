"""Relay a host pause request across the training container's PID namespace."""
from contextlib import contextmanager
import os
import re
import signal

PAUSE_TOKEN = "OVLAB_TRAIN_PAUSE_TOKEN"


def _marker(root, token):
    if not re.fullmatch("[0-9a-f]{32}", token):
        raise ValueError("invalid training pause token")
    return root / "recovery" / (".pause-" + token)


def pause_probe(root):
    token = os.environ.get(PAUSE_TOKEN)
    return _marker(root, token).is_file if token else None


@contextmanager
def forward_pause(root, token):
    if not token:
        yield
        return
    marker = _marker(root, token)
    marker.parent.mkdir(exist_ok=True)

    def request_pause(*_):
        marker.touch()

    previous = {}
    try:
        for signum in (signal.SIGUSR1, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request_pause)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        marker.unlink(missing_ok=True)
