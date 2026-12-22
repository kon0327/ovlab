"""Local deployment choices shared by Playground CLI and browser sessions."""
from dataclasses import replace
from pathlib import Path
import socket

from .checkpointing import LatestCheckpointSelection, _hf_snapshot
from .config_bundle import ConfigBundleBuilder
from .model_deployment import DeploymentPortInUse
from .playground_runtime import playground_deployment
from .policy_plugins import plugin_for_type
from .registry import registry_scope
from .source_checks import planning_sources


def _available(port):
    # Never probe a possibly unrelated application with a policy RPC.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _alternative(port):
    for candidate in range(port + 1, min(port + 33, 65536)):
        if _available(candidate):
            return candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _port_conflict(port):
    alternative = _alternative(port)
    return DeploymentPortInUse(
        f"Port {port} is already in use. Choose {alternative} for a new model "
        f"(--deploy-port {alternative}) or connect to a running OVLAB policy via Existing service.")


class PlaygroundModels:
    def __init__(self, root, projects, *, profile=None, offline=False):
        self.root = root
        self.projects = projects
        self.profile = profile
        self.offline = offline
        self.progress = ""
        self.closing = False
        self.owner = playground_deployment(root, progress=self._progress)
        self.choices = {}

    def _progress(self, message):
        if self.closing:
            raise RuntimeError("Playground is closing")
        if message == self.progress:
            return
        self.progress = message
        print(message, flush=True)

    def _plan(self, target, **options):
        # LIBERO-Goal sends native RGB frames, before model preprocessing.
        plan = self.owner.plan(target, local_profile=self.profile, policy_input_shape=(256, 256, 3), **options)
        if plan.host != "127.0.0.1" or not plan.port:
            raise ValueError("Playground requires a published policy port on 127.0.0.1")
        return plan

    def _describe(self, plan):
        builder = ConfigBundleBuilder(self.root)
        doc = builder.load_component(plan.target, "deployment")
        policy = builder.load_component(doc["components"]["policy"], "policy")
        plugin = plugin_for_type(policy["type"], self.root, provider=policy.get("provider")).descriptor
        project = plugin["project"]
        if project not in self.projects:
            raise ValueError("Choose a registered policy plugin")
        spec, resolver, override = self.owner.checkpoint_inputs(plan)
        if isinstance(spec, LatestCheckpointSelection):
            weights = {"revision": spec.mode, "source": "Resolved at launch"}
        else:
            candidates = [("Local profile", override), ("Hugging Face cache", _hf_snapshot(resolver.global_cache, spec)),
                          ("OVLAB cache", resolver.managed_cache / spec.resource_id / spec.revision)]
            source = next((name for name, path in candidates if path and path.is_dir()), "Download required")
            weights = {"revision": spec.revision, "source": source, "bytes": sum(size for _, size, _ in spec.files)}
        return {"project": project, "target": plan.target, "id": plan.deployment_id, "port": plan.port,
                "quantization": plan.quantization, "precisions": plugin["deployment"].get("quantization", ["none"]),
                "build": plan.build, "offline": self.offline, "image": plan.image, "repo": spec.repo_id,
                "suite": plugin.get("capabilities", {}).get("checkpoints", {}).get("adaptation_suite"), **weights}

    def catalog(self):
        directory = self.root / "configs/deploy"
        targets = [(name, f"plugin://{name}/deploy/default.yaml") for name in self.projects]
        targets.extend((None, str(path.relative_to(self.root))) for path in sorted(directory.glob("*.y*ml"))
                       if path.suffix in (".yaml", ".yml") and path.is_file() and not path.is_symlink()
                       and path.resolve().is_relative_to(self.root / "configs/deploy"))
        choices, rows = {}, []
        with registry_scope(self.root, offline=True), planning_sources():
            for project, target in targets:
                try:
                    plan = self._plan(target, offline=True)
                    row = self._describe(plan)
                    choices[plan.target] = (plan, row)
                except Exception as exc:
                    row = {"project": project, "target": target, "error": str(exc)[:400]}
                rows.append(row)
        # A local YAML and its plugin default can share a port while describing
        # different precision, checkpoint or image settings. Keep them distinct.
        running = {}
        for plan, row in choices.values():
            if not (Path(plan.state_directory) / "deployment.json").is_file():
                continue
            try:
                service = self.owner.inspect(plan.target)
            except (OSError, RuntimeError, ValueError):
                continue
            if (service["state"].get("Running") and service["state"].get("Health", {}).get("Status") == "healthy"
                    and service["host"] == "127.0.0.1" and service["port"] and service["role"] == plan.role):
                running[service["port"]] = {"id": plan.deployment_id, "project": row["project"],
                                            "quantization": service["quantization"], "port": service["port"]}
        for plan, row in choices.values():
            current = next((s for s in running.values() if s["id"] == plan.deployment_id), None)
            if current:
                row["running"] = current
            elif plan.port in running or not _available(plan.port):
                row["alternative"] = _alternative(plan.port)
                row["occupied_by"] = running.get(plan.port)
        self.choices = choices
        return rows

    def launch(self, message):
        # The browser can only select a reviewed server-side recipe, never a path or command.
        target = message.get("target")
        if not isinstance(target, str) or target not in self.choices:
            raise ValueError("Choose a deployment from the model list")
        original, row = self.choices[target]
        port, precision = message.get("port"), message.get("quantization")
        download, build = message.get("download"), message.get("build")
        if type(port) is not int or not 1 <= port <= 65535 or precision not in row["precisions"]:
            raise ValueError("Choose a supported precision and port")
        if type(download) is not bool or type(build) is not bool or (download and self.offline) or (build and not original.build):
            raise ValueError("Unsupported build or download option")
        with registry_scope(self.root, offline=True), planning_sources():
            if self._plan(target, offline=True) != original:
                raise ValueError("Deployment YAML changed. Reopen the model list.")
            plan = self._plan(target, offline=not download, port=port,
                              quantization=precision if precision != original.quantization else None)
        return self.start(plan if build else replace(plan, build=False), reuse_only=bool(row.get("running"))), row["project"]

    def start_cli(self, args):
        target = args.deploy
        if target in self.projects:
            target = f"plugin://{target}/deploy/default.yaml"
        plan = self._plan(target, offline=self.offline, port=args.deploy_port, quantization=args.quantization)
        if plan.port == args.port:
            raise ValueError("Choose different ports for the Playground UI (--port) and model (--deploy-port).")
        return self.start(replace(plan, build=False) if args.no_build else plan)

    def start(self, plan, *, reuse_only=False):
        owner = self.owner
        record = Path(plan.state_directory) / "deployment.json"
        if record.is_file() and owner._container(plan.container_name, required=False) is not None:
            current = owner.inspect(plan.target)
            if any(current.get(key) != getattr(plan, key) for key in
                   ("config_hash", "bundle_sha256", "local_profile", "port", "host")):
                raise ValueError(f"{plan.deployment_id} is already deployed with different settings. "
                                 "Connect to it or stop it before redeploying.")
        else:
            if reuse_only:
                raise ValueError(f"{plan.deployment_id} is no longer running. Reopen the model list.")
            if not _available(plan.port):
                raise _port_conflict(plan.port)
            print(f"Starting {plan.deployment_id} on 127.0.0.1:{plan.port}…", flush=True)
            try:
                owner.run(plan)
            except DeploymentPortInUse as exc:
                # Another process can claim a port while the image is building.
                raise _port_conflict(plan.port) from exc
        self._progress("Verifying the service and its model port…")
        endpoint = owner.connection_endpoint(plan.target)
        if endpoint != {"host": plan.host, "port": plan.port}:
            raise ValueError("Deployment endpoint changed during startup")
        print(f"Model ready. Stop this service with ./ovlab deploy stop {plan.deployment_id}", flush=True)
        return plan.port
