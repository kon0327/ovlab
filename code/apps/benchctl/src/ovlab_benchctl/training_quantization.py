"""Bind a training plan to one immutable quantization provider."""
import hashlib
from pathlib import Path

from ovlab_policy_sdk.plugin import PolicyPluginCompatibilityError
from ovlab_policy_sdk.quantization_module import QuantizationDefinition, validate_runtime
from ovlab_core.artifact_identity import canonical_json

from .errors import ConfigError
from .extensions import ExtensionCatalog
from .module_artifacts import artifact_catalog, freeze_module_artifact, verify_module_artifact
from .module_catalog import load_module, normalize_module_config
from .registry import registry_path
from ovlab_policy_sdk.training_errors import TrainingPlanError, TrainingRuntimeError

QUANTIZER_MOUNT = "/opt/ovlab/training-quantizer"
WORKFLOW_QUANTIZER = "OVLAB_WORKFLOW_QUANTIZER_SHA256"


def selection_digest(selection):
    """Include normalized settings and protocol as well as the source lock."""
    return hashlib.sha256(canonical_json(selection)).hexdigest()


def check_workflow_quantizer(environment, selection):
    expected = environment.get(WORKFLOW_QUANTIZER)
    if expected is not None and (selection is None or selection_digest(selection) != expected):
        raise TrainingRuntimeError("quantization provider or settings changed since workflow planning")


def _catalog(repository_root):
    return ExtensionCatalog(repository_root, registry_path=registry_path(repository_root), offline=True)


def plan_quantizer(repository_root, profile, backend):
    training = profile.get("training", {})
    if "quantizer" not in training:
        return None
    selector = training["quantizer"]
    if not isinstance(selector, dict) or set(selector) - {"provider", "settings"}:
        raise TrainingPlanError("training.quantizer requires provider and optional settings")
    catalog = _catalog(repository_root)
    document = {**selector, "kind": "quantization", "schema_version": "0.1.0"}
    try:
        implementation = load_module(catalog, selector.get("provider"), expected_kind="quantization")
        reference = selector["provider"]
        lock = catalog.snapshot(provider_refs=[reference])
        execution = lock.lock["providers"][reference].get("execution", {})
        if execution:
            raise TrainingPlanError("training quantization modules must use the trainer image's dependencies")
        normalized = normalize_module_config(catalog, document, "training.quantizer")
        definition = implementation.describe()
        if not isinstance(definition, QuantizationDefinition):
            raise ValueError("expected a versioned QuantizationDefinition")
        if definition.mode != training.get("mode"):
            raise TrainingPlanError(f"quantization provider requires training.mode {definition.mode!r}")
        contract = definition.document(normalized["settings"])
        backend.validate_quantizer(profile, definition, normalized["settings"])
        if catalog.snapshot(provider_refs=[reference]).sha256 != lock.sha256:
            raise TrainingPlanError("quantization provider changed while planning")
    except (ConfigError, PolicyPluginCompatibilityError, ValueError, TypeError) as exc:
        raise TrainingPlanError(f"training.quantizer: {exc}") from exc
    return {"config": normalized, "definition": contract, "selection_sha256": lock.sha256}


def freeze_training_quantizer(repository_root, selection, store):
    config = selection["config"]
    reference = config["provider"]
    artifact = freeze_module_artifact(_catalog(repository_root), [reference], store,
                                      purpose="quantization", configs={reference: config})
    _verify_selection(artifact, selection)
    return artifact


def _verify_selection(artifact, selection):
    config = selection["config"]
    manifest = artifact.manifest
    if (artifact.purpose != "quantization" or manifest["selection_sha256"] != selection["selection_sha256"]
            or canonical_json(manifest["configs"]) != canonical_json({config["provider"]: config})):
        raise TrainingRuntimeError("frozen quantization module differs from the training plan")


def training_quantizer(plan, root=QUANTIZER_MOUNT, *, create=False):
    selection = plan["scientific"].get("quantizer")
    if selection is None:
        return None
    verified = verify_module_artifact(Path(root), expected_sha256=plan["execution"]["quantizer_artifact_sha256"])
    _verify_selection(verified, selection)
    config = selection["config"]
    catalog = artifact_catalog(verified)
    try:
        implementation = load_module(catalog, config["provider"], expected_kind="quantization")
        definition = implementation.describe()
        if not isinstance(definition, QuantizationDefinition):
            raise ValueError("expected a versioned QuantizationDefinition")
        actual = definition.document(config["settings"])
        if canonical_json(actual) != canonical_json(selection["definition"]):
            raise TrainingRuntimeError("quantization module definition differs from the training plan")
        if not create:
            return verified
        runtime = implementation.create_quantizer(config["settings"])
        validate_runtime(runtime, definition.protocol)
        return runtime
    except (ConfigError, TypeError, ValueError) as exc:
        raise TrainingRuntimeError(f"invalid quantization module contract: {exc}") from exc
