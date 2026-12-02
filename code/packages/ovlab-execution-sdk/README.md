# OVLAB execution SDK

Dependency-free public contracts for plugin runtime requirements and execution
engines. Plugins describe needs; OVLAB chooses placement, resolves artifacts,
negotiates capabilities and manages processes/endpoints.

```python
from ovlab_execution_sdk import RuntimeRequirements, RuntimeMount

requirements = RuntimeRequirements(
    gpu=True, read_only_root=True, transports=("unix", "tcp"),
    mounts=(RuntimeMount("/absolute/adapter", "/model-adapter", True,
                         ("adapter.json", "adapter.safetensors")),),
)
```

Policy and benchmark SDKs expose optional `execution_requirements` hooks. Return
these immutable values, without Docker/Compose objects or engine selection.
Environment mappings are defensively copied; overlapping mount targets and
invalid paths are rejected. Mounts describe both access mode and required files.

`EngineCapabilities` and `negotiate` reject unsupported guarantees, artifact kinds
and endpoint transports. `Artifact` distinguishes OCI, SIF and local artifacts;
a SIF's SHA-256 identifies the SIF itself. `LaunchRequest` carries a literal
command, resolved environment/mounts, endpoint and explicit network selection.

See the [execution guide](../../../docs/EXECUTION_BACKENDS.md) for role support,
configuration, lifecycle ownership, endpoint identity and qualification limits.
