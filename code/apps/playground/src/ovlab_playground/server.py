"""Single-origin UI and WebSocket on a single loopback port."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
from http import HTTPStatus
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time

from PIL import Image
import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from . import criteria
from .session import Session
from .telemetry import ResourceMonitor

SESSION_HEADER = "X-OVLAB-Playground"


def _frame(index, image):
    output = BytesIO()
    output.write(bytes([index]))
    Image.fromarray(np.ascontiguousarray(image)).save(output, "JPEG", quality=83)
    return output.getvalue()


class PlaygroundServer:
    def __init__(self, session: Session, ui: Path, *, deployments=None):
        self.session = session
        self.deployments = deployments
        self.launch = None
        self.services = []
        self.files = {"/": (ui / "index.html", "text/html"),
                      "/app.js": (ui / "app.js", "text/javascript"),
                      "/gizmo.js": (ui / "gizmo.js", "text/javascript"),
                      "/connector.js": (ui / "connector.js", "text/javascript"),
                      "/criteria.js": (ui / "criteria.js", "text/javascript"),
                      "/fullscreen.js": (ui / "fullscreen.js", "text/javascript"),
                      "/styles.css": (ui / "styles.css", "text/css")}
        self.socket = None
        self.stopping = asyncio.Event()
        self.sent_sensors = None
        self.steps = deque()

    def request(self, connection, request):
        # Check both Host and Origin so an unrelated web page cannot drive the robot.
        host = f"127.0.0.1:{connection.local_address[1]}"
        if request.headers.get_all("Host") != [host]:
            return connection.respond(HTTPStatus.FORBIDDEN, "Invalid host")
        if request.path == "/session":
            if request.headers.get_all("Origin") != [f"http://{host}"]:
                return connection.respond(HTTPStatus.FORBIDDEN, "Invalid origin")
            return None
        entry = self.files.get(request.path)
        if request.path.startswith("/reports/"):
            for mission in self.session.records.document["missions"]:
                name = mission["id"] + ".html"
                if request.path == "/reports/" + name:
                    entry = (self.session.records.reports / name, "text/html")
                    break
                if mission["video"] and request.path == "/reports/" + mission["video"]:
                    entry = (self.session.records.reports / mission["video"], "video/mp4")
                    break
        if entry is None:
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found")
        path, mime = entry
        if mime == "video/mp4":
            # Browsers request byte ranges when loading metadata and seeking.
            size = path.stat().st_size
            start, end = 0, size - 1
            requested = request.headers.get("Range", "")
            match = re.fullmatch(r"bytes=([0-9]{0,18})-([0-9]{0,18})", requested)
            if match and any(match.groups()):
                left, right = match.groups()
                start = int(left) if left else max(0, size - int(right))
                if left and right:
                    end = min(end, int(right))
                if start > end:
                    response = connection.respond(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "")
                    response.headers["Content-Range"] = f"bytes */{size}"
                    return response
                response = connection.respond(HTTPStatus.PARTIAL_CONTENT, "")
                response.headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            else:
                response = connection.respond(HTTPStatus.OK, "")
            response.headers["Accept-Ranges"] = "bytes"
            with path.open("rb") as stream:
                stream.seek(start)
                response.body = stream.read(end - start + 1)
        else:
            response = connection.respond(HTTPStatus.OK, "")
            response.body = path.read_bytes()
        del response.headers["Content-Length"]
        response.headers["Content-Length"] = str(len(response.body))
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = mime if mime == "video/mp4" else mime + "; charset=utf-8"
        response.headers["Cache-Control"] = "no-store"
        response.headers[SESSION_HEADER] = self.session.records.root.name
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            f"img-src blob:; media-src 'self'; connect-src ws://{host}; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    async def discover(self):
        self.services = await asyncio.to_thread(self.deployments.discover, connected=dict(self.session.bound_containers))
        if not self.stopping.is_set():
            self.session.sync_services(self.services)

    async def prepare_model(self, message):
        if message["type"] == "model.attach":
            return await asyncio.to_thread(self.deployments.attach, message.get("id"))
        port, project = await asyncio.to_thread(self.deployments.launch, message)
        return {"port": port, "project": project}

    async def monitor(self, socket):
        monitor = ResourceMonitor()
        while not self.stopping.is_set():
            identity = self.session.identity
            container = self.session.bound_containers.get(identity["id"])
            start = time.monotonic()
            sample = await monitor.sample(identity, container)
            if identity is self.session.identity:
                await socket.send(json.dumps(sample, allow_nan=False))
            await asyncio.sleep(max(.1, 2 - (time.monotonic() - start)))

    async def publish(self, socket, *, redraw=True, picked=False, discovered=False):
        if self.stopping.is_set():
            return
        if redraw:
            frames, self.trajectory = self.session.render()
        state = self.session.state()
        if self.session.phase == "EDIT" or self.session.live_mode:
            state["view"] = self.session.simulator.view()
            state["picked"] = picked
        state["can_deploy"] = self.deployments is not None
        state["session_models"] = sorted(self.deployments.started) if self.deployments else []
        state["services"] = [{k: v for k, v in row.items() if k != "container_id"} for row in self.services]
        state["discovered"] = discovered
        state["deploying"] = (self.deployments.progress or "Starting model…") if self.launch else None
        state["deploy_step"] = self.deployments.step if self.launch else None
        now = time.monotonic()
        while self.steps and now - self.steps[0] > 1:
            self.steps.popleft()
        rate = (len(self.steps) - 1) / (self.steps[-1] - self.steps[0]) if len(self.steps) > 1 else 0
        await socket.send(json.dumps({**state, "trajectory": self.trajectory, "step_hz": round(rate, 1)},
                                     allow_nan=False))
        if redraw:
            await socket.send(_frame(0, frames[0]))
            # The two policy views are immutable until the next sample.
            if self.sent_sensors is not frames[1]:
                for index, image in enumerate(frames[1:], 1):
                    await socket.send(_frame(index, image))
                self.sent_sensors = frames[1]

    async def connect(self, socket):
        if self.stopping.is_set():
            await socket.close(1001, "Playground is shutting down")
            return
        if self.socket is not None:
            await socket.close(1008, "Another tab controls this session")
            return
        self.socket = socket
        self.sent_sensors = None
        self.steps.clear()
        session = self.session
        progress = ""
        telemetry = None
        try:
            await self.publish(socket)
            next_step = next_frame = next_sensors = time.monotonic()
            frequency = session.simulator.capabilities.action_spec.control_frequency_hz
            while not self.stopping.is_set():
                running = session.phase == "RUNNING" or session.step_once
                timeout = max(0.0001, next_step - time.monotonic()) if running else None
                if self.launch:
                    timeout = 0.25
                redraw, picked, op = True, False, None
                try:
                    try:
                        data = await asyncio.wait_for(socket.recv(), timeout)
                    except asyncio.TimeoutError:
                        if self.stopping.is_set():
                            break
                        if self.launch:
                            if not self.launch.done():
                                if progress != self.deployments.progress:
                                    progress = self.deployments.progress
                                    await self.publish(socket, redraw=False)
                                continue
                            completed, self.launch = self.launch, None
                            expected = completed.result()
                            port, project = expected["port"], expected["project"]
                            await socket.send(json.dumps({"type": "model.progress", "step": 3,
                                                          "message": f"Connecting to {project} on port {port}…"}))
                            await self.discover()
                            if self.stopping.is_set():
                                break
                            if not any(expected.items() <= row.items() for row in self.services):
                                raise ValueError("The deployment is no longer available. Refresh the service list.")
                            session.command({"type": "model.connect", "port": port, "project": project})
                            session.sync_services(self.services)
                            await self.publish(socket, redraw=False)
                            await socket.send(json.dumps({"type": "model.connected", "port": port, "project": project}))
                            continue
                        started = time.monotonic()
                        waiting = bool(session.mission.pending)
                        if not session.advance():
                            # Inference runs on a separate worker. The event loop
                            # can orbit, pause, edit instructions or stop meanwhile.
                            next_step = time.monotonic() + 0.005
                            if not waiting:
                                await self.publish(socket, redraw=False)
                            continue
                        now = time.monotonic()
                        self.steps.append(now)
                        interval = 0 if session.speed == "max" else 1 / (frequency * int(session.speed))
                        next_step = max(started, next_step) + interval
                        # The native control dt is constant. Fast modes skip
                        # viewport frames, never physics steps or video samples.
                        if session.phase == "RUNNING" and now < next_frame:
                            if session.records.video_due(session.mission):
                                session.render()  # Encode without also sending a JPEG to the UI.
                            continue
                        next_frame = now + (1 / 12 if session.speed == "max" else 1 / 30)
                    else:
                        if self.stopping.is_set():
                            break
                        if not isinstance(data, str):
                            raise ValueError("Commands must be JSON text")
                        message = json.loads(data)
                        op = message.get("type") if isinstance(message, dict) else None
                        if op == "session.shutdown":
                            if message.get("session") != session.records.root.name:
                                raise ValueError("Shutdown requires the current Playground session ID.")
                            self.stopping.set()
                            break
                        if op == "resources.watch":
                            if message.get("enabled") is True and telemetry is None:
                                telemetry = asyncio.create_task(self.monitor(socket))
                            elif message.get("enabled") is False and telemetry:
                                telemetry.cancel()
                                with suppress(asyncio.CancelledError, ConnectionClosed):
                                    await telemetry
                                telemetry = None
                            continue
                        if op == "model.discover":
                            if self.deployments and not self.launch and session.phase == "EDIT":
                                await self.discover()
                                await self.publish(socket, redraw=False, discovered=True)
                            continue
                        if self.launch:
                            raise ValueError("Wait for model startup to finish.")
                        if op == "goal.preview" and session.phase == "EDIT":
                            try:
                                goal = criteria.validate(message.get("goal"), session.simulator.goal_options())
                                status = criteria.evaluate(goal, session.simulator.measure)
                            except ValueError as exc:
                                status = {"error": str(exc)}
                            await socket.send(json.dumps({"type": "goal.preview", "revision": message.get("revision"),
                                                          "status": status}, allow_nan=False))
                            continue
                        if op == "scene.preview":
                            try:
                                frame, position = session.preview(message)
                                await socket.send(_frame(3, frame))
                                await socket.send(json.dumps({"type": "preview", "position": position}))
                            except ValueError as exc:
                                await socket.send(json.dumps({"type": "preview", "error": str(exc)}))
                            continue
                        if op in ("model.catalog", "model.launch", "model.attach"):
                            if not self.deployments or session.phase != "EDIT" or session.simulator.identity["robot"] != "Mounted Panda":
                                raise ValueError("Select Mounted Panda in Edit mode to start a model.")
                            if op == "model.catalog":
                                rows = await asyncio.to_thread(self.deployments.catalog)
                                await socket.send(json.dumps({"type": "model.catalog", "rows": rows}))
                                continue
                            if message.get("port") == socket.local_address[1]:
                                raise ValueError("Choose a model port different from the Playground port.")
                            self.deployments.step = 1
                            progress = self.deployments.progress = "Checking deployment and configuration…"
                            self.launch = asyncio.create_task(self.prepare_model(message))
                            await self.publish(socket, redraw=False)
                            continue
                        session.command(message)
                        picked = op == "pick" and "id" not in message
                        if op in ("mission.start", "mission.resume", "engine.speed"):
                            self.steps.clear()
                            next_frame = next_step = time.monotonic()
                            next_sensors = next_frame + 1
                        redraw = op not in ("pick", "session.set", "live.set", "goal.set", "engine.speed", "video.configure", "snapshot.save", "model.select",
                                            "model.connect", "mission.resume")
                except ConnectionClosed:
                    raise
                except Exception as exc:
                    if session.phase == "RUNNING" and op not in ("scene.update", "pick", "scene.preview"):
                        session.command({"type": "mission.pause"})
                    await socket.send(json.dumps({"type": "error", "message": str(exc)[:500]}))
                if self.stopping.is_set():
                    break
                if redraw and not session.identity["remote"]:
                    # Local motion and free physics consume no camera payload.
                    # Sample previews on pause, after edits and once a second
                    # during playback. Max throughput defers them until pause.
                    if session.phase != "RUNNING" or (session.speed != "max" and time.monotonic() >= next_sensors):
                        session.simulator.sample_sensors()
                        next_sensors = time.monotonic() + 1
                await self.publish(socket, redraw=redraw, picked=picked)
            # Keep the controlling tab connected until cleanup reports its result.
            await socket.wait_closed()
        except ConnectionClosed:
            pass
        finally:
            if telemetry:
                telemetry.cancel()
                with suppress(asyncio.CancelledError, ConnectionClosed):
                    await telemetry
            if session.phase == "RUNNING":
                session.command({"type": "mission.pause"})
            session.step_once = False
            self.sent_sensors = None
            self.socket = None

    async def _shutdown(self, cleanup):
        print("\nShutting down Playground…", flush=True)
        if self.deployments:
            self.deployments.closing = True
        socket = self.socket
        if socket is not None:
            with suppress(ConnectionClosed):
                await socket.send(json.dumps({"type": "session.stopping"}))
        if self.launch:
            # The worker may still be recording or rolling back a container.
            # Cancelling to_thread would leave its thread running.
            await asyncio.gather(self.launch, return_exceptions=True)
        try:
            await cleanup()
        except Exception:
            if socket is not None:
                await socket.close(1011, "Playground shutdown incomplete. Check the terminal.")
            raise
        if socket is not None:
            await socket.close(1000, "Playground stopped")

    async def run(self, port, *, cleanup, check_loopback=None):
        for _ in range(3):
            async with serve(self.connect, "127.0.0.1", port, process_request=self.request,
                             max_size=8192, max_queue=8, compression=None) as server:
                actual = server.sockets[0].getsockname()[1]
                if check_loopback:
                    # Keep this event loop free to answer the Windows request.
                    matches = await asyncio.to_thread(check_loopback, actual, SESSION_HEADER,
                                                      self.session.records.root.name)
                    if matches is False:
                        if port:
                            raise RuntimeError(f"Another Windows service answers on port {port}. "
                                               "Omit --port to choose a free port.")
                        continue
                    if matches is None:
                        print("Could not verify the URL from Windows. Check WSL localhost forwarding.",
                              file=sys.stderr, flush=True)
                print(f"OVLAB Playground  http://127.0.0.1:{actual}/\nRecords  {self.session.records.root}", flush=True)
                await self.stopping.wait()
                await self._shutdown(cleanup)
                return
        raise RuntimeError("The chosen ports reached other applications on Windows. Try a different --port.")
