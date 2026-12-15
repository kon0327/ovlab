from dataclasses import replace

import pytest

from ovlab_core.offline_comparison import OfflinePrediction, OfflinePredictions, OfflineSample
from ovlab_policy_sdk import offline
from ovlab_policy_sdk.affine_int4 import AffineInt4Layout
from ovlab_policy_sdk.quantization import QuantizedLinearLayout


def test_measurement_does_not_change_pairing_and_accounts_for_storage(tmp_path, monkeypatch):
    weights, manifest = tmp_path / "weights", tmp_path / "manifest"
    weights.write_bytes(bytes(100))
    manifest.write_bytes(bytes(5))
    layouts = [AffineInt4Layout(2, 5, 4, True), QuantizedLinearLayout(1, 8, 3, 4, True)]
    storage = offline.packed_storage(layouts, weights_path=weights, manifest_path=manifest)
    assert storage["payload_bytes"] == 6 + 8 + 4 + 20 + 3 + 4 + 2
    assert storage["bits_per_weight"] == 8 * storage["payload_bytes"] / 18
    assert storage["weight_file_bytes"] == 100 and storage["serialized_bytes"] == 105
    pred = OfflinePredictions("a" * 64, "b" * 64,
        [OfflinePrediction(OfflineSample("episode", str(i)), i) for i in range(2)])
    monkeypatch.setattr(offline, "perf_counter_ns", iter([100, 1000100]).__next__)
    measured = offline.measure_offline(lambda: pred, storage=storage)
    assert replace(measured, resources=None) == pred
    assert measured.resources == {"device": "cpu", "sample_count": 2, "elapsed_ns": 1000000,
        "peak_allocated_bytes": None, "mean_latency_ms": .5, "storage": storage}
    for overrides in [{"peak_allocated_bytes": -1}, {"elapsed_ns": True}, {"sample_count": 1}]:
        with pytest.raises(ValueError):
            replace(measured, resources={**measured.resources, **overrides})
    with pytest.raises(ValueError):
        offline.packed_storage([], weights_path=weights, manifest_path=manifest)
