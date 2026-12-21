"""Local deployment choices shared by Playground CLI and browser sessions."""
from dataclasses import replace
from pathlib import Path

from .checkpointing import LatestCheckpointSelection, _hf_snapshot
from .config_bundle import ConfigBundleBuilder
from .playground_runtime import playground_deployment
from .policy_plugins import plugin_for_type
from .registry import registry_scope
from .source_checks import planning_sources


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
        return self.start(plan if build else replace(plan, build=False)), row["project"]

    def start_cli(self, args):
        target = args.deploy
        if target in self.projects:
            target = f"plugin://{target}/deploy/default.yaml"
        plan = self._plan(target, offline=self.offline, port=args.deploy_port, quantization=args.quantization)
        return self.start(replace(plan, build=False) if args.no_build else plan)

    def start(self, plan):
        owner = self.owner
        record = Path(plan.state_directory) / "deployment.json"
        if record.is_file() and owner._container(plan.container_name, required=False) is not None:
            current = owner.inspect(plan.target)
            if any(current.get(key) != getattr(plan, key) for key in
                   ("config_hash", "bundle_sha256", "local_profile", "port", "host")):
                raise ValueError(f"{plan.deployment_id} is already deployed with different settings. "
                                 "Connect to it or stop it before redeploying.")
        else:
            print(f"Starting {plan.deployment_id} on 127.0.0.1:{plan.port}…", flush=True)
            owner.run(plan)
        self._progress("Verifying the service and its model port…")
        endpoint = owner.connection_endpoint(plan.target)
        if endpoint != {"host": plan.host, "port": plan.port}:
            raise ValueError("Deployment endpoint changed during startup")
        print(f"Model ready. Stop this service with ./ovlab deploy stop {plan.deployment_id}", flush=True)
        return plan.port
