"""Read explicit provider evidence without inferring absent historical fields."""


def benchmark_family(started):
    identity = started.get("metadata", {}).get("benchmark_identity", {})
    return (identity.get("metadata", {}).get("family") or identity.get("benchmark_id")
            or started.get("benchmark", {}).get("name"))


def _diagnostic(renderer):
    record = renderer.get("diagnostic") if isinstance(renderer, dict) else None
    if (isinstance(record, dict) and record.get("schema_version") == "ovlab.renderer-diagnostic/v1"
            and record.get("acceleration") in ("hardware", "software", "unknown")
            and isinstance(record.get("description"), str)):
        return record["acceleration"], record["description"]
    return "unknown", "Renderer acceleration unverified"


def renderer_report(started, final):
    """Report worker evidence for staged runs, never the assembling process."""
    if "rollout_units" in started:
        runtimes = started["rollout_units"]["runtimes"]
        observations = [runtime.get("benchmark", {}).get("renderer") for runtime in runtimes.values()]
    else:
        observations = [final.get("metadata", {}).get("benchmark_runtime", {}).get("renderer")
                        or started.get("runtime", {}).get("benchmark", {}).get("renderer")]
    diagnostics = {_diagnostic(renderer) for renderer in observations} or {_diagnostic(None)}
    if len(diagnostics) == 1:
        acceleration, description = diagnostics.pop()
    else:
        classes = {item[0] for item in diagnostics}
        acceleration = classes.pop() if len(classes) == 1 else "mixed"
        description = "Worker renderer diagnostics differ"
    configuration = observations[0] if observations and all(row == observations[0] for row in observations) else None
    return {"configuration": configuration, "acceleration": acceleration, "description": description}
