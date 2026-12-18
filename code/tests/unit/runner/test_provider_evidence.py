"""Reports use explicit metadata, including observations recorded by rollout workers."""
from ovlab_runner.historical_metadata import benchmark_family, renderer_report


def test_family_uses_explicit_identity():
    started = {"benchmark": {"name": "component"}, "metadata": {
        "benchmark_identity": {"benchmark_id": "benchmark", "metadata": {"family": "sample"}}}}
    assert benchmark_family(started) == "sample"
    del started["metadata"]["benchmark_identity"]["metadata"]["family"]
    assert benchmark_family(started) == "benchmark"
    del started["metadata"]["benchmark_identity"]
    assert benchmark_family(started) == "component"


def test_classification_requires_versioned_provider_evidence():
    renderer = {"detected_renderer": {"renderer": "llvmpipe"}}
    final = {"metadata": {"benchmark_runtime": {"renderer": renderer}}}
    assert renderer_report({}, final)["acceleration"] == "unknown"
    renderer["diagnostic"] = {"schema_version": "ovlab.renderer-diagnostic/v1",
                              "description": "verified by provider", "acceleration": "software"}
    assert renderer_report({}, final) == {
        "configuration": renderer, "description": "verified by provider", "acceleration": "software"}
    renderer["diagnostic"]["schema_version"] = "unsupported"
    assert renderer_report({}, final)["acceleration"] == "unknown"


def test_staged_reports_describe_all_workers_instead_of_the_assembler():
    def observation(index, acceleration):
        return {"renderer": {"device_id": index, "diagnostic": {
            "schema_version": "ovlab.renderer-diagnostic/v1",
            "acceleration": acceleration, "description": acceleration}}}

    runtimes = {"a": {"benchmark": observation(2, "software")},
                "b": {"benchmark": observation(5, "software")}}
    started = {"rollout_units": {"runtimes": runtimes}}
    final = {"metadata": {"benchmark_runtime": observation(0, "hardware")}}
    report = renderer_report(started, final)
    assert report["acceleration"] == "software"
    assert report["configuration"] is None
    runtimes["a"]["benchmark"] = observation(2, "hardware")
    assert renderer_report(started, final)["acceleration"] == "mixed"
