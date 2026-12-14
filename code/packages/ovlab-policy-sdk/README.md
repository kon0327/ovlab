# ovlab-policy-sdk

`ovlab-policy-sdk` defines the synchronous policy boundary used by local and
future remote policy implementations. A policy declares its required named
observations, output `ActionSpec`, supported action horizons, instruction
behavior, deterministic-reset support, and whether raw model output is retained.

Policies use the lifecycle `created → ready → episode_active → ready → closed`.
The runner calls `end_episode()` after benchmark termination or truncation;
`close()` is idempotent. `PolicyAdapter.predict()` validates that every returned
`ActionPrediction` matches the declared action specification and horizon.

The SDK consumes only `PolicyObservation`. Evaluation-only and privileged
signals are deliberately absent from this interface. Model loading, transport,
checkpoint selection, decoding, and benchmark-specific conversions belong to
concrete policy integrations, not this dependency-light package.

Both adapter packages depend independently on `ovlab-core`; neither adapter
package depends on the other.

## Model plugins

The versioned `ovlab_policy_sdk.plugin.PolicyPlugin` API (`"2"`) connects external model
projects to configuration, Docker builds, serving and evaluation. See the
[developer guide](../../../docs/POLICY_PLUGINS.md) and
[standalone example](../../../examples/policy-plugin/).

Start with the example README for the complete CPU service workflow. Plugin control
hooks are stateless and run on the host; model and episode state belong to the
adapter. The settings returned by `resolve_settings` must expose the structural
`PolicySettings.record_raw_output: bool` contract.

`resolve_settings` receives canonical `BenchmarkContext` with identity,
capabilities, selected task identity and explicit method claims, or `None` for
standalone serving. It never receives another project's benchmark YAML.
`describe_capabilities` declares input/action requirements before model loading;
adapter initialization reports and validates the actual contract. API v1 is no
longer supported; plugins implement the canonical API v2 contract.


Training and checkpoint preparation extensions are documented in [TRAINING.md](../../../TRAINING.md).

`ovlab_policy_sdk.strict_yaml` provides the same strict configuration parser used
by OVLAB, without importing its orchestration package. Plugins can use `load`,
`loads` and `dumps`; parsing failures raise `PolicyPluginValidationError`.

## Optional indexed PyTorch recovery

The worker calls `TrainingRecovery.restore()` and checks the run contract before
the trainer starts. A single-process `ResumableTrainerAdapter` can construct
`TorchIndexedRecovery` after building the model and optimizer. Importing the
adapter at planning time requires neither PyTorch nor NumPy. The worker image
supplies PyTorch and, by default, NumPy for tracking its global RNG.

```python
from ovlab_policy_sdk.training_data import TrainingBatchPlan
from ovlab_policy_sdk.training_torch import TorchIndexedRecovery

session = TorchIndexedRecovery(
    context.recovery,
    plan=TrainingBatchPlan(index_digest, len(dataset), batch_size, seed),
    load_batch=lambda ids: collate([dataset[i] for i in ids]),
    parameters=trainable_named_tensors,
    buffers=mutable_named_buffers,
    optimizer=optimizer,
    accumulation=accumulation,
    max_steps=max_steps,
)
for step in range(session.step + 1, max_steps + 1):
    optimizer.zero_grad(set_to_none=True)
    for _ in range(accumulation):
        (loss_for(session.next_batch()) / accumulation).backward()
    optimizer.step()
    record_metrics(step, session.batch_indices)
    session.checkpoint(step, evidence={})
```

The plugin owns the mapping from ordered sample IDs to inputs, loss, tensor
selection and extra evidence. Supply a SHA-256 digest of the ordered index,
one name per optimizer parameter and only the buffers that must survive a
restart. The SDK stores the optimizer class and parameter order per group,
the cursor, and global Python, NumPy and Torch CPU and CUDA random states.
The numerical settings in the state reflect the active training context,
including deterministic algorithms, matrix precision, cuBLAS workspace and
enabled SDPA kernels. Restoration rejects changes to recorded settings. Use
`training_torch.torch_numerics()` inside the same context to publish this
information in trainer evidence. Kernel selection by the model belongs in
the plugin's runtime record.
Set `track_numpy=False` if the trainer does not use NumPy. Store any private
generators or additional state in `evidence` using values supported by
`torch.load(weights_only=True)` and restore them from `session.evidence`.
With `context.recovery=None`, the same loop tracks order without writing files.

Use `training_resume.validate_checkpoint_schedule` when validating a profile.
For loss-based selection, `training_validation.BestValidationWeights` tracks
a named CPU snapshot. Call `start` with the initial validation loss or `restore`
with committed metrics and saved evidence, then `observe` before recording
each optimizer row. Persist `best`, `initial` and `last` in the session evidence.
The [standalone trainer tests](../../tests/unit/training/test_training_torch.py)
exercise the recovery boundary independently of model packages.
