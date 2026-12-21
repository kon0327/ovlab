"""Loopback-only Workflow Studio bridge. The CLI supervisor owns all jobs."""

from __future__ import annotations

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import threading
import time
from urllib.parse import unquote, urlsplit

from .application import OvlabApplication
from .experiment_workflow import ExperimentWorkflow
from .loopback import in_wsl, windows_reaches_session
from .workflow_catalog import ASSETS, EDITOR, live_catalog
from .workflow_jobs import ACTIVE, WorkflowJobs
from .workflow_plan import ExperimentSpecError, _keys, _object_pairs, _spec_hash, _validate_node, _visit
from .workflow_targets import resolve_target, target_files

SESSION_HEADER = "X-OVLAB-Studio"


def browser_document(document, catalog):
    """Only registered inputs and ordinary scientific settings cross the HTTP boundary."""
    _validate_node(document)
    reports = {item["ref"] for item in catalog["reports"]}
    references = {kind: {item["ref"] for item in items} for kind, items in catalog["components"].items()}
    profiles = {phase: {item["ref"] for item in catalog[group]}
                for phase, group in (("train", "training"), ("evaluate", "evaluation"))}

    def check_options(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if (key.lower() in {"artifact", "executable", "command", "args", "environment", "mounts",
                                    "extends", "path", "provider", "registry", "entrypoint", "action_interface",
                                    "interface_ref", "quantizer", "trainer", "endpoint", "execution_profile"}
                        or key.lower().endswith(("_path", "_root", "_dir", "_file", "_executable"))):
                    raise ExperimentSpecError(f"Studio does not accept host paths or provider overrides ({key})")
                if key == "ref" and isinstance(child, str) and re.fullmatch(r"[\w.-]+/[\w.-]+", child) and ".." not in child:
                    continue  # Logical dataset name.
                check_options(child)
        elif isinstance(value, list):
            for child in value:
                check_options(child)
        elif isinstance(value, str) and (any(c in value for c in "/\\\0") or value.startswith(("~", "file:"))):
            raise ExperimentSpecError("Studio requires catalog references, not filesystem paths")

    def check_report(settings):
        _keys(settings, ("config", "enabled", "on_task_finalize", "on_run_finalize", "failure_policy"), (), "reporting")
        if "config" in settings and settings["config"] not in reports:
            raise ExperimentSpecError("choose a catalog report")

    check_report(document["reporting"])
    for node, _, _ in _visit(document):
        for phase, config in node.get("config", {}).items():
            if "profile" in config and config["profile"] not in profiles[phase]:
                raise ExperimentSpecError(f"choose a catalog {phase} profile")
            patch = dict(config.get("patch", {}))
            check_report(patch.pop("reporting", {}))
            if phase == "evaluate":
                for kind, reference in patch.pop("components", {}).items():
                    if reference not in references.get(kind, set()):
                        raise ExperimentSpecError(f"choose a catalog {kind} component")
                if "deployment" in patch:
                    _keys(patch["deployment"], ("profile", "renderer", "offline"), (), "deployment")
            check_options(patch)
            check_options(config.get("component_patches", {}))


def _target_summary(target):
    return {"id": target["id"], "backend": target["backend"], "gpus": target.get("gpus", []),
            "roles": {name: binding.get("engine", "docker") for name, binding in target["roles"].items()},
            "vram": target.get("vram")}


class Studio(ThreadingHTTPServer):
    def __init__(self, root, *, environment=None, port=0):
        self.root = Path(root).resolve()
        self.env = dict(os.environ if environment is None else environment)
        self.token = secrets.token_urlsafe(32)
        # A public, random marker for checking WSL forwarding. Never echo the bearer token.
        self.marker = secrets.token_hex(16)
        self.key = secrets.token_bytes(32)
        self.jobs = WorkflowJobs(self.root, self.env)
        self.catalog = live_catalog(self.root, self.env)
        if not 0 <= port <= 65535:
            raise ExperimentSpecError("invalid loopback port")
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = "http://" + self.host

    def sign(self, value):
        return hmac.new(self.key, value.encode(), hashlib.sha256).hexdigest()

    def visible(self, row):
        return (row.get("studio") and row["root"] == str(self.root)
                and row.get("registry") == self.env.get("OVLAB_EXTENSION_REGISTRY"))

    def job(self, job):
        row = self.jobs.status(job)
        if not self.visible(row):
            raise ExperimentSpecError("unknown Studio job")
        return row

    def targets(self):
        rows = []
        for name in target_files(self.root):
            try:
                rows.append(_target_summary(self.target(name)))
            except (OSError, ValueError, RuntimeError) as exc:
                rows.append({"id": name, "error": str(exc)})
        return rows

    def target(self, name):
        if not isinstance(name, str) or name not in target_files(self.root):
            raise ExperimentSpecError("select a target by name from configs/targets")
        target = resolve_target(self.root, target_files(self.root)[name])
        if target["id"] != name:
            raise ExperimentSpecError("target must match its filename")
        return target

    def checkpoints(self):
        rows = OvlabApplication(self.root, environment=self.env).checkpoint_list()["checkpoints"]
        return [{"checkpoint_id": row["checkpoint_id"], "method": (row.get("planned_peft") or {}).get("method"),
                 "base": (row.get("base_checkpoint") or {}).get("resource_id")} for row in rows]

    def submit(self, payload, *, launch):
        _keys(payload, ("workflow", "target", "confirmation"), ("workflow",), "Studio request")
        document = payload["workflow"]
        browser_document(document, self.catalog)
        target = self.target(payload["target"]) if payload.get("target") is not None else None
        workflow = ExperimentWorkflow(self.root, environment=self.env, target=target)
        plan = workflow.plan(document)
        if not plan["steps"]:
            raise ExperimentSpecError("select at least one phase")
        confirmation = self.sign(_spec_hash(plan))
        if launch:
            if not hmac.compare_digest(str(payload.get("confirmation", "")), confirmation):
                raise ExperimentSpecError("the plan changed, review it again before starting")
            return self.jobs.start(plan, studio=True, document=document)
        return {"id": plan["id"], "spec_hash": plan["spec_hash"], "steps": plan["steps"],
                "execution": plan["execution"], "confirmation": confirmation,
                "compatibility": {row["path"]: row["configuration"]["evaluate"]["compatibility"]
                                  for row in plan["nodes"] if "evaluate" in row["execute"]}}

    def resume(self, job):
        row = self.job(job)
        if row["status"] not in {"failed", "interrupted", "lost"} or not row.get("experiment_id"):
            raise ExperimentSpecError("only unfinished experiments can be resumed")
        workflow = ExperimentWorkflow(self.root, environment=self.env)
        plan = workflow.resume(row["experiment_id"], dry_run=True)
        if "target" in plan and self.target(plan["target"]["id"]) != plan["target"]:
            raise ExperimentSpecError("the saved target no longer matches the target on disk")
        return self.jobs.start(plan, studio=True, resume=True)


def _reject_constant(_value):
    raise ExperimentSpecError("nonfinite number")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # URLs can contain a signed, read-only report link.

    def _headers(self, status, mime, size=None, *, report=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header(SESSION_HEADER, self.server.marker)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        csp = ("sandbox allow-scripts; default-src 'self' data: blob:; script-src 'self' 'unsafe-inline'; "
               "style-src 'self' 'unsafe-inline'; connect-src 'none'" if report else
               "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'")
        self.send_header("Content-Security-Policy", csp + "; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def _json(self, value, status=200):
        data = json.dumps(value, allow_nan=False).encode()
        self._headers(status, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def _file(self, path, *, report=False):
        if not path.is_file() or path.resolve() != path:
            return self._json({"error": "file unavailable"}, 404)
        with path.open("rb") as stream:
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self._headers(200, mime, os.fstat(stream.fileno()).st_size, report=report)
            shutil.copyfileobj(stream, self.wfile)

    def _progress(self, job):
        state = self.server.jobs.progress(job)
        if state.get("report"):
            signature = self.server.sign("report/" + job)
            state["report"] = f"/reports/{job}/{signature}/index.html"
        return state

    def _watch(self, job):
        state = self._progress(job)
        self._headers(200, "text/event-stream; charset=utf-8")
        while True:
            self.wfile.write(b"data: " + json.dumps(state, allow_nan=False).encode() + b"\n\n")
            self.wfile.flush()
            if state["job"]["status"] not in ACTIVE:
                break
            time.sleep(1)
            state = self._progress(job)

    def _report(self, match):
        job, signature, name = match.groups()
        if not hmac.compare_digest(self.server.sign("report/" + job), signature):
            return self._json({"error": "unauthorized report"}, 403)
        row = self.server.job(job)
        path = Path(unquote(name))
        if (path.is_absolute() or any(p.startswith(".") for p in path.parts)
                or path.suffix not in {".html", ".js", ".css", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".mp4", ".json", ".csv"}):
            return self._json({"error": "invalid report asset"}, 403)
        return self._file(self.server.jobs.exports / row["experiment_id"] / path, report=True)

    def _request(self):
        server = self.server
        post = self.command == "POST"
        origins = self.headers.get_all("Origin", [])
        if (self.headers.get_all("Host") != [server.host] or (origins or post) and origins != [server.origin]):
            return self._json({"error": "invalid Host or Origin"}, 403)
        path = urlsplit(self.path).path
        if not post:
            if path in {"/", "/index.html"}:
                return self._file(server.root / EDITOR / "index.html")
            if path.removeprefix("/") in (*ASSETS, "catalog.js"):
                return self._file(server.root / EDITOR / path[1:])
            report = re.fullmatch(r"/reports/([0-9a-f]{32})/([0-9a-f]{64})/(.+)", path)
            if report:
                return self._report(report)
        if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + server.token):
            return self._json({"error": "open the URL printed by ovlab editor --serve"}, 403)
        if post:
            if self.headers.get_content_type() != "application/json" or "Transfer-Encoding" in self.headers:
                return self._json({"error": "expected JSON with content length"}, 415)
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2_000_000:
                return self._json({"error": "request size must be 1–2000000 bytes"}, 413)
            data = json.loads(self.rfile.read(size), object_pairs_hook=_object_pairs, parse_constant=_reject_constant)
            if path in ("/api/plan", "/api/start"):
                return self._json(server.submit(data, launch=path == "/api/start"))
            if path in ("/api/cancel", "/api/resume"):
                _keys(data, ("job",), ("job",), "job request")
                job = data["job"]
                server.job(job)
                return self._json(server.resume(job) if path == "/api/resume" else server.jobs.cancel(job))
        elif path == "/api/catalog":
            return self._json(server.catalog)
        elif path == "/api/targets":
            return self._json(server.targets())
        elif path == "/api/checkpoints":
            return self._json(server.checkpoints())
        elif path == "/api/jobs":
            return self._json([r for r in server.jobs.list() if server.visible(r)])
        elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})(/events)?", path):
            job = match[1]
            server.job(job)
            return self._watch(job) if match[2] else self._json(self._progress(job))
        self._json({"error": "unknown operation"}, 404)

    def do_GET(self):
        try:
            self._request()
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, AttributeError) as exc:
            self._json({"error": str(exc), "node": getattr(exc, "node", None)}, 400)

    do_POST = do_GET


def serve(root, *, port=0, open_browser=True):
    from .workflow_editor import WorkflowEditorError, open_workflow_editor
    for _ in range(3):
        with Studio(root, port=port) as server:
            # The Windows probe must get an answer before we give the browser a private URL.
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                if in_wsl():
                    matches = windows_reaches_session(server.server_port, SESSION_HEADER, server.marker)
                    if matches is False:
                        if port:
                            raise WorkflowEditorError(f"Another Windows service answers on port {port}. "
                                                      "Omit --port to choose a free port.")
                        continue
                    if matches is None:
                        open_browser = False
                        print("Could not verify the Windows URL. Check WSL forwarding before opening the "
                              "private link.", file=sys.stderr)
                url = server.origin + "/#" + server.token
                print(f"Workflow Studio {url}", file=sys.stderr, flush=True)
                if open_browser:
                    try:
                        open_workflow_editor(root, url=url)
                    except WorkflowEditorError as exc:
                        print(str(exc), file=sys.stderr)
                thread.join()
            except KeyboardInterrupt:
                pass
            finally:
                server.shutdown()
                thread.join()
            return {"status": "stopped"}
    raise WorkflowEditorError("The chosen ports reached other applications on Windows. Try a different --port.")
