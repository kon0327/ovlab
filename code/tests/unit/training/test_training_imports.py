"""Host attribute lookups are independent of installed training extensions."""
import pytest

from ovlab_benchctl import checkpoint_preparation, training_providers, training_runs
from ovlab_core import artifact_identity
from ovlab_policy_sdk import training_identity


@pytest.mark.parametrize("module, helper", [
    (training_runs, "_save_training_weights"),
    (checkpoint_preparation, "finish_snapshot"),
])
def test_missing_host_attribute_does_not_discover_plugins(monkeypatch, module, helper):
    def forbidden(*args, **kwargs):
        pytest.fail("module attribute lookup triggered plugin discovery")

    monkeypatch.setattr(training_providers, "registered_plugins", forbidden)
    with pytest.raises(AttributeError):
        getattr(module, helper)


def test_public_training_identity_helpers_share_the_core_contract():
    required = {"atomic_json", "canonical_json", "identity", "inventory", "safe_relative", "sha256_file"}
    assert required <= set(training_identity.__all__)
    for symbol in training_identity.__all__:
        assert getattr(training_identity, symbol) is getattr(artifact_identity, symbol)
