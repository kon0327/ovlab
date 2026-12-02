"""Generic service loop backed by an ordinary PolicyAdapter."""

from __future__ import annotations

import os
import socket
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

from ovlab_core.contracts import RunContext
from ovlab_policy_sdk import PolicyAdapter

from ovlab_remote_policy.errors import RemotePolicyProtocolError
from ovlab_remote_policy.protocol import (
    PROTOCOL_VERSION,
    capabilities_to_wire,
    episode_context_from_wire,
    make_error,
    make_success,
    predict_payload_to_observation,
    prediction_to_wire,
    recv_frame,
    require_exact_keys,
    run_context_from_wire,
    send_frame,
    validate_request_envelope,
)


class PolicyService:
    """Strict local policy service with health-only reconnect support."""

    def __init__(
        self,
        socket_path: str | Path,
        adapter: PolicyAdapter,
        *,
        identity_provider: Callable[[object], Mapping[str, object]],
        startup_context: RunContext | None = None,
        listen_address: tuple[str, int] | None = None,
        persistent: bool = False,
    ) -> None:
        if not isinstance(adapter, PolicyAdapter):
            raise TypeError("adapter must be a PolicyAdapter")
        if not callable(identity_provider):
            raise TypeError("identity_provider must be callable")
        self.socket_path = Path(socket_path)
        self.adapter = adapter
        self.identity_provider = identity_provider
        if startup_context is not None and not isinstance(startup_context, RunContext):
            raise TypeError("startup_context must be a RunContext or None")
        self.startup_context = startup_context
        self.listen_address = listen_address
        self.persistent = persistent
        self._seen_requests: set[str] = set()
        self._seen_steps: set[str] = set()
        self._episode_id: str | None = None
        self._episode_context = None
        self._session_lock = threading.Lock()
        self._session_owner = None
        self._shutdown = threading.Event()

    def shutdown(self) -> None:
        """Request orderly TCP listener shutdown without closing a client's socket."""
        self._shutdown.set()

    def serve(self) -> None:
        if self.listen_address is None and self.socket_path.exists():
            raise RuntimeError(f"socket path already exists: {self.socket_path}")
        server = socket.socket(socket.AF_INET if self.listen_address else socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            # Provider initialization precedes socket creation.  Existence of the
            # socket is therefore a readiness signal, never merely liveness.
            if self.startup_context is not None:
                self.adapter.initialize(self.startup_context)
            if self.listen_address:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind(self.listen_address)
            else:
                server.bind(str(self.socket_path))
                os.chmod(self.socket_path, 0o600)
            server.listen(1)
            if self.listen_address:
                server.settimeout(0.5)
            should_close = False
            while not should_close and not self._shutdown.is_set():
                try:
                    connection, _ = server.accept()
                except socket.timeout:
                    continue
                if self.listen_address:
                    threading.Thread(target=self._serve_tcp_session, args=(connection,), daemon=True).start()
                else:
                    with connection:
                        should_close = self._serve_connection(connection)
                    if self.persistent:
                        self._release_session()
        finally:
            try:
                with self._session_lock:
                    self.adapter.close()
            finally:
                server.close()
                if self.listen_address is None:
                    self.socket_path.unlink(missing_ok=True)

    def _serve_tcp_session(self, connection):
        try:
            with connection:
                should_close = self._serve_connection(connection)
            if should_close and not self.persistent:
                self._shutdown.set()
        finally:
            with self._session_lock:
                if self._session_owner is connection:
                    if self.persistent:
                        self._release_session()
                    self._session_owner = None

    def _serve_connection(self, connection: socket.socket) -> bool:
        while True:
            try:
                raw_request = recv_frame(connection)
            except RemotePolicyProtocolError:
                return False
            try:
                request = validate_request_envelope(raw_request)
            except RemotePolicyProtocolError as exc:
                request_id = raw_request.get("request_id")
                if isinstance(request_id, str) and request_id and len(request_id) <= 128:
                    send_frame(connection, make_error(request_id, "protocol_error", str(exc)))
                return True
            request_id = request["request_id"]
            if request_id in self._seen_requests:
                send_frame(connection, make_error(request_id, "duplicate_request", "request_id was already used"))
                continue
            self._seen_requests.add(request_id)
            try:
                if self.listen_address and request["operation"] != "health":
                    with self._session_lock:
                        if self._session_owner is not None and self._session_owner is not connection:
                            raise RuntimeError("model has an active client session")
                        self._session_owner = connection
                        response, should_close = self._dispatch(request["operation"], request["payload"])
                        if self.persistent and request["operation"] == "close":
                            self._session_owner = None
                else:
                    response, should_close = self._dispatch(request["operation"], request["payload"])
            except Exception as exc:
                code = "protocol_error" if isinstance(exc, RemotePolicyProtocolError) else "service_error"
                send_frame(connection, make_error(request_id, code, str(exc)))
                continue
            send_frame(connection, make_success(request_id, response))
            if should_close:
                return True

    def _dispatch(self, operation: str, payload: dict[str, object]) -> tuple[dict[str, object], bool]:
        if operation == "initialize":
            require_exact_keys(payload, required={"run_context"}, where="initialize payload")
            context = run_context_from_wire(payload["run_context"])
            capabilities = (
                self.adapter.bind_run_context(context)
                if self.adapter.state.value == "ready"
                else self.adapter.initialize(context)
            )
            identity = dict(self.identity_provider(capabilities))
            required_identity = {
                "model_identity", "normalization_identity", "prompt_template_identity",
                "action_codec_identity", "runtime_versions",
            }
            missing = required_identity - set(identity)
            optional_identity = {"method_descriptor"}
            unexpected = set(identity) - required_identity - optional_identity
            if missing or unexpected:
                raise RemotePolicyProtocolError(
                    f"service identity mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
                )
            response = {
                "protocol_version": PROTOCOL_VERSION,
                "capabilities": capabilities_to_wire(capabilities),
                **identity,
            }
            return response, False
        if operation == "health":
            require_exact_keys(payload, required=set(), where="health payload")
            return {
                "protocol_version": PROTOCOL_VERSION,
                "state": self.adapter.state.value,
                "pid": os.getpid(),
            }, False
        if operation == "reset_episode":
            require_exact_keys(payload, required={"episode_context"}, where="reset_episode payload")
            context = episode_context_from_wire(payload["episode_context"])
            self.adapter.reset_episode(context)
            self._episode_id = str(context.episode_id)
            self._episode_context = context
            self._seen_steps.clear()
            return {"episode_id": self._episode_id}, False
        if operation == "predict":
            episode_id, observation = predict_payload_to_observation(payload)
            if self._episode_id is None:
                raise RemotePolicyProtocolError("predict requires an active episode")
            if episode_id != self._episode_id:
                raise RemotePolicyProtocolError(
                    f"stale episode_id {episode_id!r}; active episode is {self._episode_id!r}"
                )
            step_id = str(observation.step_id)
            if step_id in self._seen_steps:
                raise RemotePolicyProtocolError(f"duplicate or stale step_id: {step_id!r}")
            self._seen_steps.add(step_id)
            return prediction_to_wire(self.adapter.predict(observation)), False
        if operation == "end_episode":
            require_exact_keys(payload, required={"episode_context"}, where="end_episode payload")
            context = episode_context_from_wire(payload["episode_context"])
            if str(context.episode_id) != self._episode_id:
                raise RemotePolicyProtocolError("end_episode context does not match the active episode")
            self.adapter.end_episode(context)
            episode_id = self._episode_id
            self._episode_id = None
            self._episode_context = None
            self._seen_steps.clear()
            return {"episode_id": episode_id}, False
        if operation == "close":
            require_exact_keys(payload, required=set(), where="close payload")
            if not self.persistent:
                self.adapter.close()
            else:
                self._release_session()
            self._episode_id = None
            self._seen_steps.clear()
            return {"closed": True}, not self.persistent
        raise AssertionError(f"unhandled operation {operation}")

    def _release_session(self):
        if self._episode_context is not None:
            self.adapter.end_episode(self._episode_context)
        self._episode_context = None
        self._episode_id = None
        self._seen_steps.clear()
