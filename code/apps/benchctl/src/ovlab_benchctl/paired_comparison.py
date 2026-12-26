"""Read-only paired comparison of verified canonical rollout evidence."""

from __future__ import annotations

from ovlab_metric_sdk import PairedSuccessModule
from ovlab_runner.errors import ArtifactError

from .rollout_evidence import read_rollout_evidence
from .errors import ConfigCompatibilityError
from .extensions import ExtensionCatalog
from .metric_selection import selected_metric_lock
from .module_catalog import load_module


def _budget(sources, pairs: int, basis: str) -> dict:
    from .rollout_budget import estimate_rollout_budget

    estimates = {
        role: estimate_rollout_budget(path, pairs=pairs, evidence=evidence)
        for role, (path, evidence) in sources.items()
    }
    sizes = {item["pairs"] for item in estimates.values()}
    if len(sizes) != 1:
        raise ArtifactError("paired budget requires the same number of episodes per policy")
    available = all(item["status"] == "estimated" for item in estimates.values())
    return {
        "basis": basis, "requested_pairs": pairs, "pairs": sizes.pop(),
        "status": "estimated" if available else "unavailable",
        "estimated_gpu_hours": sum(item["estimated_gpu_hours"] for item in estimates.values()) if available else None,
        **estimates,
    }


def compare_evaluation_runs(app, reference, variant, *, provider, settings=None, budget_pairs=None) -> dict:
    """Resolve runs and invoke a selected cross-run metric provider against their verified evidence."""
    if budget_pairs is not None and (type(budget_pairs) is not int or budget_pairs < 1):
        raise ValueError("budget_pairs requires a positive integer")
    first_path = app._benchmark_run(reference).path
    second_path = app._benchmark_run(variant).path
    first = read_rollout_evidence(first_path)
    second = read_rollout_evidence(second_path)
    if first.benchmark_plan_id != second.benchmark_plan_id or first.pairs != second.pairs:
        raise ArtifactError("paired comparison requires identical benchmark plans and pair rosters")
    if first.episode_limits != second.episode_limits:
        raise ArtifactError("paired comparison requires matching task episode step limits")
    for key, left, right in zip(first.pairs, first.outcomes, second.outcomes):
        if (left["episode_seed"], left["initial_state_id"]) != (right["episode_seed"], right["initial_state_id"]):
            raise ArtifactError(f"paired comparison found different reset evidence for task {key[0]!r}, rollout {key[1]}")
    catalog = ExtensionCatalog(app.repository_root, environment=app.environment)
    lock = selected_metric_lock(catalog, (provider,))
    implementation = load_module(catalog, provider, expected_kind="metric")
    if not isinstance(implementation, PairedSuccessModule):
        raise ConfigCompatibilityError(f"metric provider {provider} does not support paired success comparison")
    planning = (settings or {}).get("sample_size") is not None
    if planning and not implementation.supports_sample_size:
        raise ConfigCompatibilityError(f"metric provider {provider} does not support sample size planning")
    if (settings or {}).get("noninferiority_margin") is not None and not implementation.supports_noninferiority:
        raise ConfigCompatibilityError(f"metric provider {provider} does not support noninferiority")
    result = dict(implementation.compare_paired_success(
        first.metric_input(), second.metric_input(), expected_pairs=first.pairs, settings=settings or {},
    ))
    if selected_metric_lock(catalog, (provider,)) != lock:
        raise ConfigCompatibilityError("comparison metric source changed during execution")
    basis = "explicit"
    if planning:
        design = result.get("sample_size")
        if not isinstance(design, dict) or design.get("status") not in {"estimated", "insufficient_data"}:
            raise ConfigCompatibilityError("paired metric returned an invalid sample size plan")
        recommended = design.get("recommended_pairs")
        if ((design["status"] == "estimated" and (type(recommended) is not int or recommended < 1))
                or (design["status"] == "insufficient_data" and recommended is not None)):
            raise ConfigCompatibilityError("paired metric returned an invalid recommended pair count")
        if budget_pairs is None:
            budget_pairs, basis = recommended, "recommended"
    if budget_pairs is not None:
        result["budget"] = _budget({"reference": (first_path, first), "variant": (second_path, second)},
                                   budget_pairs, basis)
    return {**result, "provider": provider, "metric_source_lock": lock,
            "source_integrity_sha256": {"reference": first.integrity_sha256, "variant": second.integrity_sha256}}
