[![OVLAB · OpenVLABenchmark](docs/site/ovlab.svg)](https://kon0327.github.io/ovlab/)

# Reproducible experiments for robot policies

**OpenVLABenchmark (OVLAB)** trains and evaluates vision–language–action policies.
Define an experiment once, compare policies on the same tasks, and trace each
reported result back to its configuration, checkpoint and recorded episodes.

[Open Workflow Studio](https://kon0327.github.io/ovlab/studio/) ·
[Project site](https://kon0327.github.io/ovlab/) ·
[CLI reference](code/apps/benchctl/CLI_README.md) ·
[Architecture](ARCHITECTURE.md) ·
[Contributing](CONTRIBUTING.md) ·
[Release notes](RELEASE_NOTES.md)

## Try OVLAB

| What you want to do | Start here | What you need |
| --- | --- | --- |
| Design a training and evaluation workflow | [Open the editor](https://kon0327.github.io/ovlab/studio/) and export YAML | A browser |
| Check a plan locally | [Run the example below](#check-a-plan-on-cpu) | Python and the host environment |
| Execute a complete CPU example | [Run the example policy and benchmark](examples/benchmark-plugin/README.md) | Docker with BuildKit |
| Explore a robot scene | [Start Playground](code/apps/playground/README.md) | Native LIBERO and MuJoCo |
| Evaluate OpenVLA on LIBERO | [Prepare an evaluation](RUN.md) and [inspect the example](examples/experiments/openvla-eval.yaml) | Registered plugins, images, checkpoint and suitable GPU |

### Check a plan on CPU

From the repository root in Bash, install the [host environment](ENVIRONMENT.md)
and inspect the bundled example. The installer uses Conda when available and
falls back to a virtual environment.

```bash
source ./install-ovlab-env.sh
./ovlab run examples/experiments/mock-smoke.yaml --plan
./ovlab run examples/experiments/mock-smoke.yaml --verify
```

Look for one `evaluate` phase and `status verified`. Both checks work offline
after setup. They start no containers and need no weights. The mock interfaces
are test fixtures. For three real CPU integration episodes and an HTML report,
follow the [CPU example](examples/benchmark-plugin/README.md).

To put the launcher on your PATH, run `bash ./install-ovlab-cli.sh` once.

## From a workflow to a result

[![Workflow Studio showing a training step, checkpoint handoff and LIBERO evaluation](docs/site/studio.png)](https://kon0327.github.io/ovlab/studio/)

**Design.** In [Workflow Studio](code/apps/workflow-builder/README.md), open
the [checkpoint handoff example](examples/experiments/plugin-pipeline-smoke.yaml).
Inspect **Execution plan** to see how evaluation depends on training. Change
the number of rollouts, then export YAML. The hosted editor runs entirely in
your browser. Open `code/apps/workflow-builder/index.html` for offline use.

**Run.** Use `./ovlab editor --serve` to check a plan against the local
registry and launch it after review. Local jobs continue when the browser
closes. The same [experiment format](docs/EXPERIMENT_WORKFLOW.md) drives the
CLI. For a prepared OpenVLA environment, the following commands plan and
then launch a short integration check.

```bash
./ovlab run examples/experiments/openvla-eval.yaml --plan
./ovlab run examples/experiments/openvla-eval.yaml
```

**Verify.** Substitute the experiment ID printed by the run. With a saved
ID, `--verify` checks the stored evidence. With a YAML path it checks the
source configuration. Reports are derived from the recorded results.

```bash
./ovlab run EXPERIMENT_ID --verify
./ovlab report EXPERIMENT_ID
```

The OpenVLA example uses one task and two environment steps. Use a longer
protocol and a paired comparison for a model-quality study. See the
[ablation guide](docs/ABLATIONS.md) and [reporting guide](REPORTING.md).

## Explore a scene without a model

[![Playground showing the Panda robot, object palette, task instruction and camera views](docs/site/playground.png)](code/apps/playground/README.md)

After [native runtime setup](code/apps/playground/README.md), launch
`./ovlab playground` and open the address it prints. Move objects, jog the
arm, switch between Mounted Panda, Sawyer and KUKA iiwa, or restore a snapshot.
Physics mode records the instruction and runs independently of inference.
On Mounted Panda, choose **Connect model → Start locally** to launch a plugin
or deployment YAML. The CLI equivalent is `./ovlab playground --deploy openvla-oft`.
Press **Ctrl+C** or choose **Shut down** to save an unfinished mission and stop
this session and the models it started. Use `./ovlab playground stop` for all
your local sessions and their models.

Exploratory missions and their reports stay in separate `playground/`
directories. Use a fresh benchmark run to collect evaluation evidence.
[Playground scope and roadmap](docs/PLAYGROUND.md)

## How the parts fit together

- **Policies and benchmarks** run in separate environments. The runner owns
  the episode loop and talks to a policy service over the
  [policy protocol](docs/POLICY_PLUGINS.md). The [extension registry](plugins/registry.json)
  selects Git revisions or local projects. OpenVLA, LoRA, OFT and
  [QuIC](docs/QUIC_MIGRATION.md) can keep their own dependencies.
- **Metrics and reports** are independently selected [modules](docs/MODULES.md).
  The default set selects 11 of the 13 standard methods. Runs with complete
  module locks support exact metric replay with `./ovlab report recompute RUN_ID`.
- **Execution targets** keep machine placement separate from the scientific
  configuration. Choose a [local target](examples/targets/), review
  [Docker and Apptainer support](docs/EXECUTION_BACKENDS.md), or prepare
  [Slurm jobs on Karolina and Leonardo](docs/HPC_EXECUTION.md).
- **Storage** defaults to a sibling `ovlab-data/` workspace. Canonical run
  evidence lives under `runs/`, reusable resources under `checkpoints/` and
  `datasets/`, and regenerated reports under `exports/`. See
  [storage and deployment](deploy/README.md) and [data management](DATA_MANAGEMENT.md).

## Documentation

| Area | Guides |
| --- | --- |
| Set up a machine | [Environment](ENVIRONMENT.md) · [Datasets](DATASETS.md) · [Model services](DEPLOYMENT.md) |
| Run a study | [Experiments](docs/EXPERIMENT_WORKFLOW.md) · [Training](TRAINING.md) · [Evaluation](RUN.md) · [Reporting](REPORTING.md) |
| Add a capability | [Extension architecture](docs/EXTENSION_ARCHITECTURE.md) · [Plugin development](docs/EXTENSION_DEVELOPMENT.md) · [Metric and report modules](docs/MODULES.md) |
| Work on OVLAB | [Contribution and test guide](CONTRIBUTING.md) · [System design](ARCHITECTURE.md) · [Module design](docs/MODULE_ARCHITECTURE.md) |

## Contributing

Start with the [local CPU checks](CONTRIBUTING.md#run-the-cpu-checks). They run
in a disposable checkout with bundled example projects. A GPU, a model cache
and cluster access are optional for development.

**OVLAB 0.2.0** · Jiří Konečný · VSB – Technical University of Ostrava
