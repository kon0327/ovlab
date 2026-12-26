# Training and checkpoint handoff

Model plugins own training implementations and defaults. OVLAB owns dataset and
checkpoint storage, scheduling, evidence and reporting. Training is selected
explicitly by an experiment; registering a model does not schedule training.

The maintained [pipeline smoke](examples/experiments/plugin-pipeline-smoke.yaml)
trains a QuIC adapter for three optimizer steps, finalizes its immutable
checkpoint, evaluates that checkpoint on one LIBERO task and publishes reports.
It is configured for a single 24 GiB GPU; actual resources and inputs are checked
by runtime preflight.

```bash
ovlab run examples/experiments/plugin-pipeline-smoke.yaml --plan
ovlab run examples/experiments/plugin-pipeline-smoke.yaml
```

## Compose your own training

Copy the workflow into ignored `experiments/` and select a model's default:

```yaml
config:
  train:
    profile: plugin://openvla-quic/train/default.yaml
    patch:
      id: my-training
      dataset:
        ref: libero/libero_10
      training:
        normalization:
          unnorm_key: libero_10
```

This fragment illustrates composition, not a complete workflow. See each
plugin's `examples/train.yaml` and the pipeline example for checkpoint choice,
partitioning, resource limits and execution. Plugin defaults deliberately leave
`dataset.ref` to the experiment. Complete composed profiles use
`ovlab.training-profile/v1` and `kind: training`.

OpenVLA supports LoRA and full fine-tuning. OpenVLA-QuIC supports its own adapter
training. OFT currently supports inference only. Quantization and adaptation
support is declared in each plugin manifest and validated by that plugin;
unsupported combinations fail rather than silently selecting another method.
See [OpenVLA](https://github.com/kon0327/ovlab-plugin-openvla/blob/main/README.md), [OFT](https://github.com/kon0327/ovlab-plugin-openvla-oft/blob/main/README.md) and
[QuIC](https://github.com/kon0327/ovlab-plugin-openvla-quic/blob/main/README.md).

Local extensions can `extends: plugin://openvla/train/default.yaml` and supply
only their changed fields. Select the extension explicitly in your workflow.
Ablations and dataset-specific recipes belong to your experiment/configuration
collection. OVLAB does not ship a matrix of historical research presets.
The generic `ovlab train ablate` commands still accept an explicitly selected
user suite; `ovlab train ablate --help` describes the commands.

## Deterministic PyTorch training

The local OpenVLA reference and QuIC trainers support this profile patch.

```yaml
training:
  seed: 42
  determinism: strict
  attention_backend: eager
```

`attention_backend` selects the language model implementation. The separate
`determinism` option also restricts scaled dot product attention in other
parts of the model, including vision layers. The [Leonardo experiment](docs/HPC_EXECUTION.md#openvla-7b-lora-training-on-leonardo-2026-12-24)
found different updates before a pause when attention kernels were selected
automatically. The shared trainer's `sdpa-math` attention mode also requests
strict execution. Otherwise omitting `determinism` keeps the worker defaults.

Strict workers start with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, require
deterministic PyTorch algorithms and math SDPA, disable cuDNN benchmarking
and TF32, and select deterministic cuDNN algorithms. Unsupported operations
can fail. Math attention can increase memory use. Compare restarts with
the same image, accelerator type, rank count, data order and batch layout.
The numerical policy participates in the scientific plan identity. The
indexed recovery adapter also checks active numerical settings at restore.

To support this option in another trainer, use
`ovlab_policy_sdk.training_determinism`. Include `determinism_contract(training)`
in the plan if present. Pass `determinism_environment(training)` to the
launcher before CUDA initialization. Wrap model construction, recovery,
forward, backward, validation and export in `with torch_determinism(training):`
inside each isolated worker. The trainer controls RNG seeding and restore.

## Periodic recovery

A resumable trainer can save a private training state at optimizer step
boundaries. The final exported checkpoint keeps its configured output format.
For example, a profile can use the following schedule.

```yaml
checkpointing:
  save_strategy: periodic
  every_steps: 100
  every_minutes: 15
  keep: 2
  save_optimizer_state: false
  output_kind: adapter
```

Set either interval or both. The first interval reached triggers a save at
the next completed optimizer step. Each save resets the elapsed time. Stop
requests also trigger a save at that boundary. The default retention is two
states. For `save_strategy: final`, omit both intervals and `keep`.

Use `ovlab train run PROFILE --resume-run RUN_ID` with the original profile,
image and runtime identity. OVLAB checks the state and committed metrics
before continuing. A newer SDK's ability to decode a previous state file
does not relax these run identity checks.

The local OpenVLA trainers require a partitioned dataset for indexed
recovery. Both QAT plugins use `output_kind: derived`, support periodic
recovery and retain the earliest minimum validation loss, including step
zero. PTQ uses final export only. See the [SDK guide](code/packages/ovlab-policy-sdk/README.md#optional-indexed-pytorch-recovery)
for implementing this lifecycle in another plugin.

Training reports show the number and fraction of steps with clipped gradients
per group. Joint clipping counts every group scaled by the joint coefficient.
Only recorded decisions contribute to the denominator. Older rows without
clipping evidence are left out.

## Intermediate validation and permanent exports

The shared OpenVLA PEFT trainer supports these optional fields for QuIC,
LoRA and head-only training. Merge the fields into a partitioned profile
with `max_steps: 10000` and an explicit `training.validation_batches` limit.

```yaml
training:
  validation_every_steps: 500
  validation_stride: 10
checkpointing:
  milestones: [2500, 5000, 7500]
```

The trainer uses every tenth validation sample starting at index zero
for intermediate checks. The stride defaults to one. Initial and final
validation use the regular loader. The final optimizer step is reserved
for final evaluation and export. Milestones must be positive, strictly
increasing and below the final step.

Each milestone stores the plugin's export in
`milestones/step-NNNNNNN/payload` under the run root. Its manifest digest
appears in that step's metrics. Recovery checkpoint rotation leaves these
exports intact. To resume, use the run ID and the periodic recovery state.
The [policy SDK guide](code/packages/ovlab-policy-sdk/README.md#intermediate-validation-and-permanent-exports)
describes how another trainer can implement the same schedule.

## Reproducing episode partitions

The policy SDK defaults to `stratified-episode-sha256/v1`. Its independent
selection and split rankings include the group name. The optional
`dataset.partition.algorithm: seeded-id-sha256/v1` ranks episodes within
each group by SHA-256 of UTF-8 `seed:episode_id`. It applies the group cap,
then takes the first episodes for validation, followed by any reserved
test episodes. The manifest verifier reconstructs the declared algorithm.
The source must preserve episode IDs, including shard identifiers.

The OpenVLA data loader implements three additional partition options.
`group_by: instruction` uses the first standardized instruction with
surrounding whitespace stripped. `index_order: episode_id` numbers indexed
training frames by lexicographic episode ID and original timestep even
when the reader interleaves shards. Streaming validation retains source
order. `action_normalization_dtype: float32` applies the stored bounds
in FP32 after fitting quantiles in FP64. Omitted options preserve the
existing loader behavior. Changing the partition requires a new run.

## Multi-GPU training on one node

The development versions of the OpenVLA reference and OpenVLA-QuIC plugins
use PyTorch DistributedDataParallel (DDP) for partitioned PEFT profiles.
This includes reference LoRA and the shared trainer's QuIC, LoRA and
action-head modes. Full fine-tuning, PTQ and QAT keep their own resource
constraints. The default profile still requests one GPU.

Select both the local plugin and its matching OpenVLA support checkout in
the [extension registry](docs/POLICY_PLUGINS.md). A registry entry with
`"manifest": "extension.local.json"` can bind a development manifest
whose `sources.openvla-support` points to the local support code. The
published Git pins may predate DDP. Use a matching training image and SDK.

For example, the following training section extends the reference defaults
in a workflow. It uses two GPUs, two examples per GPU and two accumulation
steps, giving eight examples per optimizer update.

```yaml
config:
  train:
    profile: plugin://openvla/train/default.yaml
    patch:
      id: distributed-lora
      dataset:
        ref: libero/libero_10
      resources:
        gpu_count: 2
      training:
        per_device_batch_size: 2
        gradient_accumulation_steps: 2
        determinism: strict
        attention_backend: eager
      checkpointing:
        save_strategy: periodic
        every_steps: 100
        keep: 2
```

The profile must select CUDA and include `dataset.partition`. The plugin
defaults in the development checkouts already include a partition. Leave
out the `checkpointing` patch for final export only. That path uses the
same indexed sampler without writing restart state. Studio shows the GPU
selector when the policy manifest declares `studio.<provider>.gpu_counts`.
The selector changes the training resource request only. Configure the
recovery schedule in the training profile.

Launch one OVLAB worker with all requested GPUs visible. The SDK spawns
one child per GPU and forms a local NCCL process group. Omit external
`torchrun` and per-GPU Slurm tasks. For the [Slurm launcher](docs/HPC_EXECUTION.md#bounded-slurm-chains),
request one node, enough GPUs with `--gpus` and a compatible GPU pool.
The per-device VRAM budget must accommodate the full model replica. The
worker requires writable shared run storage and local interprocess
communication inside the container.

Each rank consumes a contiguous slice of the same shuffled global batch.
The incomplete last batch of each distributed epoch is discarded. The
training partition must contain at least one full global batch. DDP
averages gradients across ranks. For action chunks the trainer weights
each rank's loss by its valid step count within the global microbatch.
Step metrics aggregate sample and token counts, mean loss and the
largest allocator counter across ranks. Rank zero writes one metrics
stream, validates the final model and exports the checkpoint.

Under periodic recovery the parent checks for pause requests after the
optimizer step. Every rank contributes state to one committed archive.
A failed attempt leaves the previous committed point available. Resume
with the original world size and batch layout. A change to either creates
a different scientific run. The same run may resume on a different node
with matching devices, software and checkpoint inputs.

## Data and execution

Use [dataset operations](DATASETS.md) to explicitly fetch/import and verify data.
The normal training pipeline is:

```text
verified dataset preparation -> complete profile validation -> offline trainer
-> checkpoint finalization -> explicit evaluation binding -> reports
```

The host model-data root defaults to `../ovlab-data` and can be changed with
`OVLAB_MODEL_DATA_ROOT`. Source code and checkpoints remain separate:

```text
ovlab-data/
├── datasets/              Imported and prepared dataset revisions
├── checkpoints/           Verified model and adapter artifacts
├── runs/<instance>/       Canonical train/evaluate evidence and experiment plan
└── exports/<instance>/    Derived reports and publication outputs
```

The trainer writes staged artifacts; the finalizer verifies them before
publishing an immutable checkpoint. Training output records the model revision,
processor, normalization, dataset split, trainable parameters and weight hashes.
A failed or incomplete checkpoint cannot satisfy an evaluation dependency.

Declare `config.evaluate.checkpoint_from` to consume a finalized output from the
same workflow. `""` selects root training; another node uses its root-relative
path. The dependency and binding are recorded in the experiment plan and evidence.
LoRA merging occurs before inference quantization; QuIC keeps its adapter and
verified dense base as separate artifacts.

```bash
ovlab checkpoint list
ovlab checkpoint list --source registry --offline
ovlab checkpoint verify CHECKPOINT_ID
ovlab run EXPERIMENT_ID_OR_HASH --verify
ovlab report EXPERIMENT_ID_OR_HASH
```

Plugin checkpoint catalogs contain pinned references and file identities, not
weight files. A user may select a plugin checkpoint, a local checkpoint override,
or a previously trained artifact. Large weights are neither committed to the
plugin project nor copied into every runtime image.
