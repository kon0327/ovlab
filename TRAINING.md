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
