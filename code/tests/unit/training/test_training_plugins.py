"""A standalone project can train and finalize without a built-in model import."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import textwrap
import uuid

import pytest

from ovlab_benchctl.registry import registry_scope
from ovlab_benchctl.training_plugins import (backend_for_profile, preparation_for_checkpoint,
                                            training_image, finalizer_image)
from ovlab_benchctl.training_profiles import TrainingProfile, TrainingPlanner
from ovlab_benchctl.training_runs import CheckpointBundleStore
from ovlab_policy_sdk.training_support import TrainingRunContext
from ovlab_policy_sdk.training_errors import CheckpointBundleError, TrainingProfileError
from ovlab_benchctl.training_worker import _train


def test_image_helper_uses_only_providers_whose_project_sources_are_frozen(monkeypatch):
    from types import SimpleNamespace
    import ovlab_benchctl.training_providers as extensions

    registry = {"projects": {"first": {"source_id": "plugin-first"},
                             "second": {"source_id": "plugin-second"}},
                "source_identities": {"plugin-first": {}}}
    first = SimpleNamespace(descriptor={"project": "first", "training": {
        "entrypoint": "shared:plugin", "implementations": ["first-trainer"],
        "modules": {"helper": "shared.helpers"}}}, registry=registry)
    second = SimpleNamespace(descriptor={"project": "second", "training": {
        "entrypoint": "shared:plugin", "implementations": ["second-trainer"],
        "modules": {"helper": "shared.helpers"}}}, registry=registry)
    monkeypatch.setattr(extensions, "registered_plugins", lambda root=None: [first, second])
    assert [owner for owner, _ in extensions._extensions()] == [first]
    registry["source_identities"] = {"plugin-second": {}}
    assert [owner for owner, _ in extensions._extensions()] == [second]
    registry.pop("source_identities")
    assert [owner for owner, _ in extensions._extensions()] == [first, second]


def registered_trainer(tmp_path, *, include_training=True):
    root = tmp_path / "checkout"
    project = root / "plugins" / "fixture"
    module = "ovlab_fixture_training_" + uuid.uuid4().hex
    source = project / "src" / (module + ".py")
    source.parent.mkdir(parents=True)
    source.write_text(textwrap.dedent('''
        import json
        from pathlib import Path
        from ovlab_policy_sdk.training import TrainingPlugin, CheckpointPreparationPlugin
        from ovlab_policy_sdk.training_errors import TrainingProfileError, CheckpointBundleError
        from ovlab_policy_sdk.training_support import TrainerAdapter
        from ovlab_policy_sdk.training_services import host_services

        class Trainer(TrainerAdapter):
            def capabilities(self): return {"id": "fixture-trainer"}
            def validate_profile(self, profile): pass
            def resolve_plan(self, profile, model, dataset): return {}
            def preflight(self, plan): return {"compatible": True}
            def initialize(self, plan, context): self.context = context
            def train(self, plan, context):
                weights = context.staging_checkpoint / "weights-or-adapter"
                weights.mkdir(parents=True)
                (weights / "payload.json").write_text('{"weight": 3}')
                return {"status": "checkpointing"}
            def finalize(self, context): return {"status": "checkpointing"}
            def interrupt(self, context): pass
            def close(self):
                self.context.close_count += 1
                (self.context.root / "closed.json").write_text(json.dumps({"count": self.context.close_count}))

        class Extension(TrainingPlugin):
            def validate_profile(self, document):
                if type(document.get("custom_width")) is not int:
                    raise TrainingProfileError("custom_width must be an integer")
                return dict(document)
            def estimated_vram(self, profile): return float(profile.document["custom_width"])
            def plan(self, services, profile, **options):
                assert host_services().checkpoint_store is not None
                return {"profile_id": profile.profile_id, "custom_width": profile.document["custom_width"],
                        "data_root": str(services.model_data_root), "options": options}
            def create_trainer(self): return Trainer()
            def validate_staging(self, context):
                if not (context.staging_checkpoint / "weights-or-adapter/payload.json").is_file():
                    raise CheckpointBundleError("fixture checkpoint is missing")
                return None, []
            def checkpoint_format(self, scientific): return "json"
            def expected_loader(self, scientific): return "fixture-loader"
            def verify_checkpoint(self, root, checkpoint):
                if json.loads((root / "weights-or-adapter/payload.json").read_text()) != {"weight": 3}:
                    raise CheckpointBundleError("fixture checkpoint is invalid")

        class Preparer(CheckpointPreparationPlugin):
            def prepare(self, base, checkpoint, output, *, dtype):
                output.mkdir(exist_ok=True)
                (output / "prepared.json").write_text(json.dumps({"dtype": dtype, "base": str(base)}))

        training = Extension()
        preparation = Preparer()
    '''))
    manifest = {"schema_version": "ovlab.extension/v1", "category": "plugin",
                "id": "fixture", "version": "1.0.0", "sources": {}, "builds": {},
                "providers": {"fixture_policy": {"kind": "policy", "api_version": "2",
                            "config_type": "fixture_policy", "id": "fixture", "family": "fixture",
                            "runtime_status": "unavailable", "sources": []}}}
    if include_training:
        manifest["training"] = {"entrypoint": module + ":training", "implementations": ["fixture-trainer"],
                                "expected_loaders": ["fixture-loader"], "images": {
                                    "fixture-trainer": {"role": "fixture-train", "image": "fixture-train:local", "image_env": "FIXTURE_TRAIN_IMAGE"}},
                                "finalizer": {"role": "fixture-finalize", "image": "fixture-finalize:local", "image_env": "FIXTURE_FINALIZER_IMAGE"}}
        manifest["preparation"] = {"entrypoint": module + ":preparation", "expected_loaders": ["fixture-loader"],
                                   "converter_version": "fixture-converter/v1"}
    (project / "extension.json").write_text(json.dumps(manifest))
    (root / "plugins/registry.json").write_text(json.dumps({"schema_version": "ovlab.extensions/v1",
        "projects": {"fixture": {"source": {"kind": "local", "path": "plugins/fixture"}}}}))
    (root / "configs").mkdir()
    profile = {"schema_version": "ovlab.training-profile/v1", "kind": "training", "id": "fixture-run",
               "trainer": {"id": "fixture", "implementation": "fixture-trainer"}, "custom_width": 3}
    return root, profile, module


def test_registered_project_controls_profile_plan_images_and_validation(tmp_path):
    root, document, _ = registered_trainer(tmp_path)
    before = set(sys.modules)
    with registry_scope(root, {}):
        profile = TrainingProfile.from_document(document)
        plan = TrainingPlanner(root, tmp_path / "data").plan(profile, image_identity="fixture:image")
        assert plan["custom_width"] == 3
        assert plan["options"]["image_identity"] == "fixture:image"
        assert TrainingPlanner._estimated_vram(profile) == 3.0
        assert training_image(document)["image"] == "fixture-train:local"
        assert finalizer_image(document)["image"] == "fixture-finalize:local"
        with pytest.raises(TrainingProfileError, match="custom_width"):
            TrainingProfile.from_document({**document, "custom_width": "invalid"})
    assert not any(name.startswith("ovlab_openvla") for name in set(sys.modules) - before)


def test_worker_and_finalizer_use_registered_trainer_and_artifact_hooks(tmp_path):
    root, profile, _ = registered_trainer(tmp_path)
    run = tmp_path / "runs/train/fixture-run"
    run.mkdir(parents=True)
    plan = {"scientific_training_id": "training-plan-fixture", "execution_plan_id": "execution-fixture",
            "scientific": {"profile": profile, "training": {}, "output": {"output_kind": "full"},
                           "base_checkpoint": {"resource_id": "base"}}}
    (run / "training-plan.json").write_text(json.dumps(plan))
    for filename in ("events.jsonl", "metrics.jsonl"):
        (run / filename).write_text("")
    with registry_scope(root, {}):
        assert _train(run) == 0
        assert json.loads((run / "closed.json").read_text())["count"] == 1
        context = TrainingRunContext(run.name, run, plan)
        store = CheckpointBundleStore(tmp_path / "data")
        result = store.finalize(context)
        assert result["checkpoint"]["expected_loader"] == "fixture-loader"
        assert result["checkpoint"]["output_format"] == "json"
        assert store.verify(result["checkpoint_id"])["status"] == "verified"


def test_worker_injects_frozen_quantizer_and_finalizer_records_identity(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    root, profile, module = registered_trainer(tmp_path)
    profile["training"] = {"mode": "ptq", "quantizer": {
        "provider": "module:quantization:quantization-standard/rtn-symmetric",
        "settings": {"bits": 3, "group_size": 4},
    }}
    source = root / "plugins/fixture/src" / f"{module}.py"
    with source.open("a") as stream:
        stream.write(textwrap.dedent('''
            def validate_quantizer(profile, definition, settings):
                assert definition.format == "symmetric-bf16-group/v1"
            class Quantized(Trainer):
                def train(self, plan, context):
                    import torch
                    from ovlab_policy_sdk.quantization import QuantizedLinearLayout
                    weights = torch.tensor([[0.5, 1, -0.5, -1]], dtype=torch.bfloat16)
                    layout = QuantizedLinearLayout(1, 4, 3, 4)
                    codes, scales = context.quantizer.quantize(weights, layout)
                    assert codes.tolist() == [[1, 3, -1, -3]]
                    assert scales.dtype == torch.bfloat16
                    return super().train(plan, context)
            training.validate_quantizer = validate_quantizer
            training.create_trainer = Quantized
        '''))
    _run_quantized_fixture(tmp_path, monkeypatch, root, profile)


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_registered_trainer_reloads_published_asymmetric_checkpoint(tmp_path, monkeypatch, method):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from ovlab_policy_sdk.affine_int4 import apply

    root, profile, module = registered_trainer(tmp_path)
    profile["training"] = {"mode": "ptq", "quantizer": {
        "provider": f"module:quantization:quantization-standard/{method}-asymmetric",
    }}
    source = root / "plugins/fixture/src" / f"{module}.py"
    with source.open("a") as stream:
        stream.write(textwrap.dedent('''
            def validate_quantizer(profile, definition, settings):
                assert definition.format == "int4-asym-group/v1"
                assert settings["group_size"] == 128

            class Quantized(Trainer):
                def train(self, plan, context):
                    from safetensors.torch import save_file
                    model, samples = example()
                    tensors, record = context.quantizer.calibrate(
                        model, lambda i: model(samples[i]), len(samples), targets=("0",),
                        block_of=lambda _: "block", skip_clip=(), log=lambda _: None)
                    folder = context.staging_checkpoint / "weights-or-adapter"
                    folder.mkdir(parents=True)
                    save_file(tensors, folder / "weights.safetensors")
                    (folder / "record.json").write_text(json.dumps(record))
                    save_file({"output": model(samples).detach()}, context.root / "reference.safetensors")
                    return {"status": "checkpointing"}

            def example():
                import torch
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(7)
                    model = torch.nn.Sequential(torch.nn.Linear(137, 8, dtype=torch.bfloat16))
                    return model, torch.randn(4, 9, 137, dtype=torch.bfloat16)

            def inventory(root):
                from ovlab_policy_sdk.affine_int4 import validate_merged_identity
                from ovlab_policy_sdk.training_support import inspect_safetensors
                folder = root / "weights-or-adapter"
                validate_merged_identity(json.loads((folder / "record.json").read_bytes()))
                return inspect_safetensors(folder / "weights.safetensors")

            class Asymmetric(Extension):
                validate_quantizer = staticmethod(validate_quantizer)
                def create_trainer(self): return Quantized()
                def checkpoint_format(self, scientific): return "int4-asym-group/v1"
                def validate_staging(self, context):
                    return None, inventory(context.staging_checkpoint)
                def verify_checkpoint(self, root, checkpoint):
                    assert inventory(root) == checkpoint["tensor_inventory"]

            training = Asymmetric()
        '''))
    before = set(sys.modules)
    run, folder = _run_quantized_fixture(tmp_path, monkeypatch, root, profile)
    model, samples = sys.modules[module].example()
    expected = safetensors.load_file(run / "reference.safetensors")["output"]
    assert not torch.equal(model(samples), expected)
    record = json.loads((folder / "record.json").read_bytes())
    tensors = safetensors.load_file(folder / "weights.safetensors")
    info = apply(model, tensors, record, targets=("0",), method=method, group=128)
    assert info["merged_identity"] == "ovlab.merged-linear/v1"
    assert torch.equal(model(samples), expected)
    assert not any(name.startswith(("ovlab_openvla", "ovlab_libero")) for name in set(sys.modules) - before)


def _run_quantized_fixture(tmp_path, monkeypatch, root, profile):
    from functools import partial
    from ovlab_benchctl import training_quantization
    from ovlab_benchctl.training_worker import finalize

    repository = Path(__file__).resolve().parents[4]
    with registry_scope(root, {}):
        plugin = backend_for_profile(profile)
        selection = training_quantization.plan_quantizer(repository, profile, plugin)
        artifact = training_quantization.freeze_training_quantizer(repository, selection, tmp_path / "modules")
    monkeypatch.setattr(training_quantization, "training_quantizer", partial(
        training_quantization.training_quantizer, root=artifact.path))
    run = tmp_path / "runs/train/fixture-quantized"
    run.mkdir(parents=True)
    plan = {"scientific_training_id": "training-plan-fixture", "execution_plan_id": "execution-fixture",
            "scientific": {"profile": profile, "training": profile["training"], "output": {"output_kind": "full"},
                           "base_checkpoint": {"resource_id": "base"}, "quantizer": selection},
            "execution": {"quantizer_artifact_sha256": artifact.sha256}}
    (run / "training-plan.json").write_text(json.dumps(plan))
    for filename in ("events.jsonl", "metrics.jsonl"):
        (run / filename).touch()
    data = tmp_path / "data"
    with registry_scope(root, {}):
        assert _train(run) == 0
        assert finalize(run, data) == 0
        checkpoint_id = json.loads((run / "result.json").read_text())["checkpoint_id"]
        store = CheckpointBundleStore(data)
        checkpoint = store.inspect(checkpoint_id)["checkpoint"]
        assert checkpoint["quantizer"] == {**selection, "artifact_sha256": artifact.sha256}
        verified = store.verify(checkpoint_id)
        assert verified["status"] == "verified"
        return run, Path(verified["host_path"]) / "weights-or-adapter"


@pytest.mark.parametrize("signal_name", ["SIGUSR1", "SIGTERM"])
def test_registered_trainer_recovers_after_signal_and_republishes_once(tmp_path, signal_name):
    from ovlab_benchctl.training_worker import finalize, train
    from ovlab_policy_sdk.training_errors import TrainingRuntimeError

    root, profile, module = registered_trainer(tmp_path)
    source = root / "plugins/fixture/src" / f"{module}.py"
    with source.open("a") as stream:
        stream.write(textwrap.dedent('''
            import signal
            from ovlab_policy_sdk.training_data import TrainingBatchPlan
            from ovlab_policy_sdk.training_optimization import LearningRateSchedule
            from ovlab_policy_sdk.training_support import ResumableTrainerAdapter, append_jsonl

            class Resumable(Trainer, ResumableTrainerAdapter):
                def recovery_identity(self, plan):
                    return {"fixture": 1}
                def initialize(self, plan, context):
                    super().initialize(plan, context)
                    self.samples = TrainingBatchPlan("a" * 64, 5, 2, 13)
                    self.cursor = self.samples.start()
                    self.step = 0
                def restore_training_state(self, context, path, step):
                    self.step = step
                    self.cursor = self.samples.restore(json.loads(path.read_text()))
                def train(self, plan, context):
                    schedule = LearningRateSchedule(6, "cosine", 2, 0.1)
                    for step in range(self.step + 1, 7):
                        batch = next(self.samples.batches(self.cursor))
                        self.cursor = self.samples.advance(self.cursor, 1)
                        append_jsonl(context.root / "metrics.jsonl", {
                            "optimizer_step": step, "batch": batch, "lr_factor": schedule.factor(step),
                        })
                        if step == 3 and context.run_id.startswith("split-") and not self.step:
                            signal.raise_signal(getattr(signal, context.run_id.removeprefix("split-")))
                        context.recovery.checkpoint(step, lambda path: path.write_text(json.dumps(self.cursor.document())))
                    return super().train(plan, context)

            training.create_trainer = Resumable
        '''))
    data = tmp_path / "data"
    plan = {"scientific_training_id": "training-plan-fixture", "execution_plan_id": "execution-fixture",
            "scientific": {"profile": profile, "training": {}, "base_checkpoint": {"resource_id": "base"},
                           "output": {"output_kind": "full", "save_strategy": "periodic", "every_steps": 2}}}

    def initialize(name):
        run = tmp_path / "runs/train" / name
        run.mkdir(parents=True)
        (run / "training-plan.json").write_text(json.dumps(plan))
        for filename in ("events.jsonl", "metrics.jsonl"):
            (run / filename).touch()
        return run

    continuous, split = initialize("continuous"), initialize(f"split-{signal_name}")
    with registry_scope(root, {}):
        assert train(continuous) == 0
        assert train(split) == 75
        assert json.loads((split / "result.json").read_text())["status"] == "paused"
        with pytest.raises(TrainingRuntimeError, match="before the last segment"):
            finalize(split, data)
        with (split / "metrics.jsonl").open("a") as metrics:
            metrics.write("partial metrics from a failed segment")
        assert train(split) == 0
        assert (split / "metrics.jsonl").read_bytes() == (continuous / "metrics.jsonl").read_bytes()
        assert finalize(split, data) == 0
        result = json.loads((split / "result.json").read_text())
        assert result["status"] == "completed"
        assert train(split) == finalize(split, data) == 0
        assert CheckpointBundleStore(data).verify(result["checkpoint_id"])["status"] == "verified"


def test_checkpoint_preparation_is_optional_and_loader_selected(tmp_path):
    root, _, _ = registered_trainer(tmp_path)
    with registry_scope(root, {}):
        preparer, metadata = preparation_for_checkpoint({"expected_loader": "fixture-loader"})
        output = tmp_path / "prepared"
        preparer.prepare(tmp_path / "base", tmp_path / "bundle", output, dtype="fixture-dtype")
        assert json.loads((output / "prepared.json").read_text())["dtype"] == "fixture-dtype"
        assert metadata["converter_version"] == "fixture-converter/v1"
        with pytest.raises(CheckpointBundleError, match="registered provider"):
            preparation_for_checkpoint({"expected_loader": "unregistered-loader"})
    empty, _, _ = registered_trainer(tmp_path / "without-training", include_training=False)
    with registry_scope(empty, {}):
        with pytest.raises(TrainingProfileError, match="registered provider"):
            backend_for_profile({"trainer": {"implementation": "fixture-trainer"}})


def test_planner_keeps_its_registry_after_profile_loading_scope_ends(tmp_path, monkeypatch):
    # This fixture exercises repository discovery after leaving the scope.
    # An explicit development registry would take precedence over the fixture.
    monkeypatch.delenv("OVLAB_EXTENSION_REGISTRY", raising=False)
    root, document, _ = registered_trainer(tmp_path)
    with registry_scope(root, {}):
        profile = TrainingProfile.from_document(document)
    result = TrainingPlanner(root, tmp_path / 'data').plan(profile)
    assert result['custom_width'] == 3


def test_training_profile_discovery_lists_explicit_plugin_templates_and_complete_user_overrides(tmp_path):
    from helpers.extension_projects import project_root
    from helpers.training_profiles import make_repository, training_document
    from ovlab_benchctl.application import OvlabApplication
    from ovlab_benchctl.strict_yaml import dumps

    root = make_repository(tmp_path / 'checkout')
    local = root / 'configs/train/own.yaml'
    local.parent.mkdir()
    local.write_text(dumps(training_document('lora')))
    generated = root / 'experiments/training/.generated/temporary.yaml'
    generated.parent.mkdir()
    generated.write_text('invalid internal materialization')
    result = OvlabApplication(root, environment={}).train_profiles()
    rows = {item['reference']: item for item in result['profiles']}
    # Plugin revisions can ship additional recipes alongside the two defaults.
    # Verify the full inventory, including recipes that require user overrides.
    expected = {'configs/train/own.yaml'}
    for project in ('openvla', 'openvla-quic'):
        configs = project_root(project) / 'configs'
        expected.update(f'plugin://{project}/{path.relative_to(configs).as_posix()}'
                        for path in (configs / 'train').rglob('*')
                        if path.is_file() and path.suffix in {'.yaml', '.yml', '.json'})
    assert set(rows) == expected
    for reference in ('plugin://openvla/train/default.yaml','plugin://openvla-quic/train/default.yaml'):
        assert rows[reference]['template'] is True
        assert rows[reference]['complete'] is False and rows[reference]['valid'] is None
        assert 'ref' in rows[reference]['validation_error']
    assert rows['configs/train/own.yaml']['valid'] is True
    assert rows['configs/train/own.yaml']['complete'] is True
    assert rows['configs/train/own.yaml']['template'] is False


def test_declared_training_template_does_not_hide_invalid_values_or_headers(tmp_path):
    from ovlab_benchctl.application import OvlabApplication
    from ovlab_benchctl.strict_yaml import dumps

    root, document, _ = registered_trainer(tmp_path)
    project = root / 'plugins/fixture'
    path = project / 'configs/train/default.yaml'
    path.parent.mkdir(parents=True)
    manifest = json.loads((project / 'extension.json').read_text())
    manifest['configs'] = {'root':'configs','templates':{'train':['train/default.yaml']}}
    (project / 'extension.json').write_text(json.dumps(manifest))
    document['custom_width'] = 'bad'
    path.write_text(dumps(document))
    row, = OvlabApplication(root, environment={}).train_profiles()['profiles']
    assert row['template'] is True and row['valid'] is False
    assert 'custom_width' in row['error']
    document['schema_version']='invalid'
    path.write_text(dumps(document))
    row, = OvlabApplication(root, environment={}).train_profiles()['profiles']
    assert row['valid'] is False and 'schema_version' in row['error']


def test_training_template_discovery_uses_declared_paths_outside_conventional_directory(tmp_path):
    from ovlab_benchctl.application import OvlabApplication
    from ovlab_benchctl.strict_yaml import dumps

    root, document, _ = registered_trainer(tmp_path)
    project = root / "plugins/fixture"
    path = project / "configs/recipes/adaptation.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(dumps(document))
    manifest = json.loads((project / "extension.json").read_text())
    manifest["configs"] = {"root": "configs", "templates": {"train": ["recipes/adaptation.yaml"]}}
    (project / "extension.json").write_text(json.dumps(manifest))
    row, = OvlabApplication(root, environment={}).train_profiles()["profiles"]
    assert row["reference"] == "plugin://fixture/recipes/adaptation.yaml"
    assert row["valid"] is True and row["template"] is True


def test_missing_trainer_is_rejected_without_consulting_installed_plugins(monkeypatch):
    from ovlab_benchctl import training_plugins, training_providers

    monkeypatch.setattr(training_providers, "_extensions", lambda *_: pytest.fail("guessed installed trainer"))
    with pytest.raises(CheckpointBundleError, match="trainer identity"):
        training_plugins.backend_for_plan({"scientific": {"profile": {}}})
