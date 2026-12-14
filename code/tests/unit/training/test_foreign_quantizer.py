"""Publish PTQ, consume it for QAT, then reload both with an independent trainer."""
from functools import partial
import json
from pathlib import Path
import shutil
import sys
import uuid

import pytest

from ovlab_benchctl import training_quantization
from ovlab_benchctl.training_errors import TrainingRuntimeError
from ovlab_benchctl.policy_plugins import registry_scope
from ovlab_benchctl.training_plugins import backend_for_profile
from ovlab_benchctl.training_profiles import TrainingProfile, TrainingPlanner
from ovlab_benchctl.training_runs import CheckpointBundleStore
from ovlab_benchctl.training_worker import train, finalize
from ovlab_policy_sdk.quantization import QuantizedLinearLayout, dequantize_linear
from ovlab_policy_sdk.training_identity import identity, sha256_file


def _projects(tmp_path):
    fixtures = Path(__file__).resolve().parents[2] / "helpers/foreign_quantization"
    root = tmp_path / "checkout"
    registry = root / "configs/extensions/registry.json"
    registry.parent.mkdir(parents=True)
    names = {role: f"tiny_{role}_{uuid.uuid4().hex}" for role in ("provider", "trainer")}
    manifests = {
        "provider": {"category": "module", "providers": {
            mode: {"kind": "quantization", "api_version": "1", "entrypoint": f"{names['provider']}:{mode}"}
            for mode in ("ptq", "qat")}},
        "trainer": {"category": "plugin", "providers": {"tiny": {
            "kind": "policy", "api_version": "2", "family": "tiny", "runtime_status": "unavailable"}},
            "training": {"entrypoint": names["trainer"] + ":training", "implementations": ["tiny"],
                         "expected_loaders": ["tiny-loader"]}},
    }
    projects = {}
    for role, manifest in manifests.items():
        folder = tmp_path / role
        (folder / "src").mkdir(parents=True)
        shutil.copyfile(fixtures / f"{role}.py", folder / "src" / f"{names[role]}.py")
        (folder / "pyproject.toml").write_text(f'[project]\nname = "tiny-{role}"\nversion = "1.0.0"\n')
        (folder / "extension.json").write_text(json.dumps({
            "schema_version": "ovlab.extension/v1", "version": "1.0.0", "id": role, **manifest}))
        projects[role] = {"source": {"kind": "local", "path": str(folder)}}
    registry.write_text(json.dumps({"schema_version": "ovlab.extensions/v1", "projects": projects}))
    return root, tmp_path / "provider/src" / f"{names['provider']}.py"


def test_external_provider_and_independent_trainer_round_trip(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(sys, "path", list(sys.path))
    root, source = _projects(tmp_path)
    data = tmp_path / "data"
    planner, store = TrainingPlanner(root, data), CheckpointBundleStore(data)
    before = set(sys.modules)
    checkpoint = None
    with registry_scope(root, {}, offline=True):
        for mode, expected in (("ptq", [1, 2, -2, -1]), ("qat", [0, 1, -3, -2])):
            selector = f"module:quantization:provider/{mode}"
            document = {"schema_version": "ovlab.training-profile/v1", "kind": "training", "id": mode,
                        "trainer": {"implementation": "tiny"},
                        "training": {"mode": mode, "quantizer": {"provider": selector}}}
            if checkpoint is not None:
                document = backend_for_profile(document).bind_checkpoint_input(document, checkpoint)
            plan = planner.plan(TrainingProfile.from_document(document))
            selection = plan["scientific"]["quantizer"]
            protocol = "ovlab.weight-ptq/v1" if mode == "ptq" else "ovlab.fixed-qat/v1"
            assert selection["definition"]["protocol"] == protocol
            assert selection["definition"]["layout"]["bits"] == 3
            artifact = training_quantization.freeze_training_quantizer(root, selection, tmp_path / "frozen")
            assert set(artifact.manifest["lock"]["providers"]) == {selector}
            plan["execution"]["quantizer_artifact_sha256"] = artifact.sha256
            plan["execution_plan_id"] = identity("training-execution", plan["execution"], 32)
            run = tmp_path / "runs/train" / mode
            run.mkdir(parents=True)
            (run / "training-plan.json").write_text(json.dumps(plan))
            for filename in ("events.jsonl", "metrics.jsonl"):
                (run / filename).touch()

            # An edited checkout cannot replace the frozen worker implementation.
            original = source.read_bytes()
            source.write_text("raise AssertionError('unfrozen provider loaded')\n")
            with pytest.raises(TrainingRuntimeError, match="differs from the training plan"):
                training_quantization.freeze_training_quantizer(root, selection, tmp_path / "stale")
            with monkeypatch.context() as patch:
                patch.setattr(training_quantization, "training_quantizer", partial(
                    training_quantization.training_quantizer, root=artifact.path))
                assert train(run) == 0
                assert finalize(run, data) == 0
            source.write_bytes(original)

            checkpoint_id = json.loads((run / "result.json").read_bytes())["checkpoint_id"]
            published = store.verify(checkpoint_id)
            folder = Path(published["host_path"]) / "weights-or-adapter"
            parent = json.loads((folder / "parent.json").read_bytes())
            if mode == "qat":
                assert parent == {"id": checkpoint["checkpoint_id"], "weights_sha256": ptq_digest}
                assert folder.joinpath("weights.bin").read_bytes()[-2:] == ptq_scale
            else:
                assert parent is None
                ptq_digest = sha256_file(folder / "weights.bin")
                ptq_scale = (folder / "weights.bin").read_bytes()[-2:]
            checkpoint = store.inspect(checkpoint_id)["checkpoint"]
            assert checkpoint["quantizer"] == {**selection, "artifact_sha256": artifact.sha256}

            # Read the sealed artifact with only the SDK and a fresh model.
            layout = QuantizedLinearLayout.from_document(checkpoint["tensor_inventory"][0])
            payload = (folder / "weights.bin").read_bytes()
            codes = layout.unpack(payload[:2])
            assert list(codes) == expected
            scales = torch.frombuffer(bytearray(payload[2:]), dtype=torch.bfloat16).reshape(1, 1)
            dense = dequantize_linear(torch.tensor(codes, dtype=torch.int8).reshape(1, 4), scales, layout)
            model = torch.nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                model.weight.copy_(dense)
            assert model(torch.eye(4).bfloat16()).tolist() == json.loads((run / "output.json").read_bytes())
    forbidden = ("ovlab_openvla", "ovlab_libero", "ovlab_quantization_standard")
    assert not any(name.startswith(forbidden) for name in set(sys.modules) - before)


def test_archived_v1_provider_can_only_replay_its_original_definition(tmp_path, monkeypatch):
    from ovlab_benchctl.training_errors import TrainingPlanError

    monkeypatch.setattr(sys, "path", list(sys.path))
    root, source = _projects(tmp_path)
    source.write_text(source.read_text().replace("protocol=WEIGHT_PTQ_V1", "protocol=None"))
    reference = "module:quantization:provider/ptq"
    document = {"training": {"mode": "ptq", "quantizer": {"provider": reference}}}
    with registry_scope(root, {}, offline=True):
        with pytest.raises(TrainingPlanError, match="versioned runtime protocol"):
            training_quantization.plan_quantizer(root, document, object())
        lock = training_quantization._catalog(root).snapshot(provider_refs=[reference])
        selection = {"config": {"provider": reference, "kind": "quantization", "schema_version": "0.1.0",
                                "settings": {"bits": 3, "group_size": 4}},
                     "definition": {"method": "truncate", "mode": "ptq",
                                    "format": "symmetric-bf16-group/v1", "calibration": "none"},
                     "selection_sha256": lock.sha256}
        artifact = training_quantization.freeze_training_quantizer(root, selection, tmp_path / "frozen")
        plan = {"scientific": {"quantizer": selection}, "execution": {"quantizer_artifact_sha256": artifact.sha256}}
        assert training_quantization.training_quantizer(plan, artifact.path).sha256 == artifact.sha256
        assert callable(training_quantization.training_quantizer(plan, artifact.path, create=True).quantize)
        selection["definition"]["protocol"] = "ovlab.weight-ptq/v1"
        with pytest.raises(TrainingRuntimeError, match="definition differs"):
            training_quantization.training_quantizer(plan, artifact.path)
