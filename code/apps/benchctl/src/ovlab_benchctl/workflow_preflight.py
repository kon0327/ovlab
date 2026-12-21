"""Static evaluation checks for an in-memory workflow node."""
from .application import OvlabApplication
from .errors import ConfigCompatibilityError
from .policy_plugins import plugin_for_type
from .schema import validate
from .strict_yaml import load


def _template_capabilities(resolved, descriptor, policy):
    """The plugin checked camera names/shapes against this peer in validate_observation.

    A future adapter has no runtime declaration yet. Negotiate the declared
    horizon range, action and selected inputs, then recheck the sealed adapter
    through the normal runtime preflight when launching the evaluation.
    """
    from ovlab_core.contracts import OVLAB_CONTRACT_VERSION, ObservationRequirements, PolicyCapabilities
    caps = descriptor["capabilities"]
    horizon = caps["action"]["prediction_horizon"]
    settings = policy["settings"]
    inputs = settings["input"]
    cameras = set(inputs.get("cameras", {}).values())
    if "camera" in inputs:
        cameras.add(inputs["camera"])
    available = resolved.benchmark_context.capabilities.observation_spec
    images = tuple(spec for spec in available.images if spec.name in cameras)
    state = tuple(spec for spec in available.proprioception if spec.name == inputs.get("proprioception"))
    if len(images) != len(cameras) or (inputs.get("proprioception") and not state):
        raise ConfigCompatibilityError("checkpoint template requires unavailable benchmark inputs")
    return PolicyCapabilities(
        policy["type"], "template", OVLAB_CONTRACT_VERSION,
        ObservationRequirements(images, state, len(images), len(images), len(state), None),
        resolved.action_spec, horizon["minimum"] == 1, horizon["maximum"] > 1,
        horizon["minimum"], horizon["maximum"],
        caps["observation"]["instruction"]["dynamic"], True, settings["raw_output"]["enabled"],
    )


def check_evaluation(root, env, configuration, components):
    app = OvlabApplication(root, environment=env)
    policy = components["policy"]
    mock = policy["type"] == "mock"
    if mock != (components["benchmark"]["type"] == "mock"):
        raise ConfigCompatibilityError("mock interfaces must be paired with each other")
    descriptor = {} if mock else plugin_for_type(policy["type"], root, provider=policy.get("provider")).descriptor
    binding = descriptor.get("capabilities", {}).get("checkpoint_binding", {})
    bound = "checkpoint_from" in configuration or "checkpoint" in configuration
    template = bool(bound and binding)
    # In the absence of an explicit profile, use the logical paths and device
    # names from the worker. Static negotiation never starts a simulator.
    profile = {"id": "workflow-preflight", "paths": {"checkpoint_root": "/checkpoints/resolved",
               "dataset_root": "/datasets", "runs_root": "/var/lib/ovlab/runs"},
               "devices": {"primary_gpu": "cuda:0" if descriptor.get("deployment", {}).get("gpu", not mock) else "cpu"}}
    if env.get("OVLAB_LOCAL_PROFILE"):
        path = app._local_profile()
        profile = load(path)
        validate(profile, str(path), "local_profile")
    resolved = app.resolver.resolve_documents(configuration["document"], components, profile,
        environment=env, declaration=True, template=template, execution_profile=env.get("OVLAB_EXECUTION_PROFILE"))
    if mock:
        policy_settings, benchmark = resolved.policy_settings, resolved.benchmark_settings
        if (policy_settings.camera_name != benchmark.camera_name or
                policy_settings.proprioception_name not in (None, benchmark.proprioception_name)):
            raise ConfigCompatibilityError("mock policy inputs differ from benchmark observations")
        tasks, conditional = benchmark.task_count, []
    else:
        from ovlab_runner.errors import RunnerError
        capabilities = _template_capabilities(resolved, descriptor, policy) if template else None
        try:
            report = app.preflight(resolved, template_capabilities=capabilities)
        except RunnerError as exc:
            raise ConfigCompatibilityError(str(exc)) from exc
        tasks, conditional = len(report.selected_tasks), list(report.potentially_unavailable_metric_ids)
    moving = "resolved_checkpoint_identity" in resolved.scientific_config
    return {"status": "template" if bound else "compatible", "tasks": tasks,
            "episodes": tasks * resolved.protocol_settings.rollouts_per_task, "conditional_metrics": conditional,
            **({} if bound or moving else {"scientific_config_hash": resolved.scientific_config_hash})}
