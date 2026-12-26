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

Training plugins implement `validate_staging`, `checkpoint_format`, `expected_loader`
and `verify_checkpoint` using the supplied artifacts and plan. These hooks must
work independently of workflow services. The host binds its training services
during planning, training and cross-stage checkpoint resolution. A saved plan
must name its trainer, even with a single installed provider.

The SDK declares quantizer protocols and validates portable payloads. The
[standard module](../../../modules/quantization-standard/) supplies the
algorithms. Both planning and replay check the selected provider and protocol.
Model plugins consume the bound provider for PTQ and QAT.

A policy can publish `ovlab.policy-evidence/v1` in
`PolicyCapabilities.metadata["rollout_evidence"]`. Device and GPU model may
vary by worker. Timing and allocation counters belong to `rollout_observations`.
See [the evidence contract](../ovlab-core/src/ovlab_core/policy_evidence.py).

`ovlab_policy_sdk.strict_yaml` provides the same strict configuration parser used
by OVLAB through [ovlab-config](../ovlab-config/). Plugins can use `load`,
`loads` and `dumps`. Parsing failures raise `PolicyPluginValidationError`.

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
including deterministic algorithms, matrix precision, cuBLAS workspace,
cuDNN and cuBLASLt versions and enabled SDPA kernels. Restoration rejects
changes to recorded settings, including missing fields in older CUDA
checkpoints. Policy and training plugins can call `torch_runtime.torch_numerics()`
in the active runtime to publish the same evidence. The cuBLASLt probe
queries only the already loaded library. A null result means the version
could not be observed. Kernel selection by the model belongs in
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

### Intermediate validation and permanent exports

Use `training_milestones.TrainingMilestones.from_options(training, checkpointing)`
to validate the schedule. The plugin chooses the validation dataset, computes
its metrics and supplies a function to export the weights. At each completed
optimizer step the primary rank can populate the row before committing it.

```python
from ovlab_policy_sdk.training_milestones import TrainingMilestones, publish_milestone
from ovlab_policy_sdk.training_torch import isolated_training_rng

schedule = TrainingMilestones.from_options(training, checkpointing)
if step in schedule.exports or schedule.validate_at(step):
    with isolated_training_rng(cuda_devices=[local_rank]):
        if step in schedule.exports:
            row["milestone"] = publish_milestone(root, step, export_weights)
        if schedule.validate_at(step):
            row["validation"] = validate(stride=schedule.validation_stride)
```

The export function receives a fresh payload path. Keep its file contents
deterministic so a replay after a crash can verify an existing export.
For CPU workers pass `cuda_devices=[]`. Manage private generators separately.
Call `schedule.verify_history(root, restored_step)` after recovery to check
the committed metrics prefix and again through the last step at finalization.
For indexed validation include the ordered index digest in recovery evidence.

### Distributed indexed recovery

For replicated training, initialize the default PyTorch process group and
select the local CUDA device before constructing the recovery session. Keep
one host segment lock and one writer for `metrics.jsonl`. Rank zero supplies
the restored `TrainingRecovery`. Every rank shares the same run directory.

```python
from ovlab_policy_sdk.training_distributed import DistributedRecovery

group = DistributedRecovery(manager if rank == 0 else None)
plan = TrainingBatchPlan(index_digest, len(dataset), world_size * per_rank, seed, drop_last=True)
local = slice(rank * per_rank, (rank + 1) * per_rank)
session = TorchIndexedRecovery(
    group, plan=plan, load_batch=lambda ids: collate([dataset[i] for i in ids[local]]),
    parameters=trainable_named_tensors, buffers=mutable_named_buffers,
    optimizer=optimizer, accumulation=accumulation, max_steps=max_steps,
)
```

All ranks call `session.checkpoint` at each completed optimizer step after
the primary rank writes its metrics. A stop request on any rank triggers a
joint save. Each rank stages its own tensors, optimizer, RNG and evidence.
Rank zero combines the files into one seekable, uncompressed `step-N.state`
archive and commits the usual `latest.json` only after all ranks report
success. Budget space for both the rank files and the archive during a save.
The host verifies the archive digest before resume. Each rank reads its own
member directly. The world size and shared batch plan must remain fixed.

Every rank receives `TrainingPaused` after the joint commit. On a worker
failure, terminate the segment and restore from the latest manifest.
Configure a finite process-group timeout. Incomplete files left by a crash
are ignored and uncommitted metrics are trimmed. The
[Gloo tests](../../tests/unit/training/test_training_distributed.py) cover
exact continuation, publication failures and worker loss during a save.

## Quantization providers

A `module:quantization` project exports a
[`QuantizationModule`](src/ovlab_policy_sdk/quantization_module.py) with control
API version `1`. Its `describe()` returns a `QuantizationDefinition`. Declare a
runtime protocol separately from the algorithm name and the on-disk format.

| Protocol | Worker methods | Payload |
| --- | --- | --- |
| `ovlab.weight-ptq/v1` | `quantize` a weight with an optional input second moment | Signed codes and BF16 group scales |
| `ovlab.model-ptq/v1` | `calibrate` the model and `apply` the resulting tensors | Affine INT4 with optional channel scales |
| `ovlab.fixed-qat/v1` | `master_from_codes`, `fake_quantize`, `encode` | Fixed symmetric scales |
| `ovlab.affine-qat/v1` | `initialize`, `fake_quantize`, `encode` | Fixed affine parameters |

For example, a weight provider can expose a new algorithm using an existing
format. Its `normalize_config` must resolve `bits` and `group_size`. The latter
can be `None` for one symmetric group per row.

```python
from ovlab_policy_sdk.quantization import FORMAT
from ovlab_policy_sdk.quantization_module import QuantizationDefinition, WEIGHT_PTQ_V1

definition = QuantizationDefinition("truncate", "ptq", FORMAT, "none", protocol=WEIGHT_PTQ_V1)
spec = definition.layout({"bits": 3, "group_size": 4})
```

The trainer accepts compatible definitions in `validate_quantizer`. It owns
target selection, topology, merge order, calibration forwards, loss and
optimizer. Use `context.quantizer` to call the selected implementation.
The plan records the protocol, normalized settings and resolved layout,
including storage dtypes, packing and load format. Both worker and finalizer
compare this declaration to the frozen module. Only the worker creates the
runtime and checks its call signatures. A frozen module from before the
protocol field can replay its original four-field declaration. New plans
require an explicit protocol.

Use [QuantizedLinearLayout](src/ovlab_policy_sdk/quantization.py) with
[symmetric_bf16](src/ovlab_policy_sdk/symmetric_bf16.py) or
[AffineInt4Layout](src/ovlab_policy_sdk/affine_int4.py) with `affine_int4`.
Both codecs provide `encode_layer`, `decode_layer` and a Torch-free
`inspect_payload`. The affine format allows a partial last group and pads
odd-width rows individually. A channel scale is present only for active AWQ
layers that used scaling. Symmetric codes form a continuous bit stream.

The [independent provider and trainer](../../tests/helpers/foreign_quantization/)
and [integration test](../../tests/unit/training/test_foreign_quantizer.py)
show registration, freezing, PTQ publication, QAT initialization and reload.

## Episode selection and offline comparisons

Use `ovlab_policy_sdk.episodes` for whole-episode splits. Pass stable record
IDs, group names and source frame counts to `build_episode_manifest`. Adding
`test_fraction` reserves at least one test episode per group. It requires three
or more selected episodes in each group. Omitting it preserves the two-way
split. Use validation to select checkpoints. Keep the test split for final
measurements. Use `sample_indices` on a fixed ordered index for calibration.

Call `verify_episode_manifest` with `expected_partition` and `expected_source`
when sealing an artifact. Persist `episode_usage(manifest, stage=...)` for
every fitting stage, including the original normalization fit even when
training excludes some of those episodes. Use `validate_holdout` for each
stage and `validate_disjoint` for calibration. Matching either prepared or raw
content connects partitions. The reader must supply stable episode IDs
across preparations and trustworthy dataset digests.

Policy plugins bind the ordered samples, input bytes and preprocessing to an
`OfflineComparisonPlan`. For `ovlab.masked-action-chunks/v1`, each output
has finite `actions[H,D]`, boolean `valid_mask[H]` and optionally physical
`dataset_actions[H,D]`. The standard metric provider checks complete
pairing and matching masks and pools valid coordinates. Label coverage must
be complete or absent. Use the same action units for both policies and labels.

Wrap an already loaded evaluation returning `OfflinePredictions` in
`ovlab_policy_sdk.offline.measure_offline`. CUDA synchronizes before and
after evaluation and resets allocator peak counters. Run one policy per
worker or release it before loading the next one. `packed_storage` reports
payload, weights file and weights plus manifest sizes. Effective bits per
weight include payload overhead and use only targeted matrix weights as
the denominator. Timing and allocation observations stay outside plan IDs.

## Quantization contracts

The SDK defines versioned module protocols and portable weight layouts.
Use `validate_runtime` to check the selected worker before touching weights.
The SDK can unpack and dequantize stored weights without a provider. The
selected module supplies PTQ, QAT, gradient handling and re-encoding.
