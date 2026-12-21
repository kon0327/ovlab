# Contributing to OVLAB

A useful change starts with a reproducible example. For a bug, include the
smallest workflow or CLI invocation that shows the problem, what you expected,
what happened and the OVLAB revision from `./ovlab --version`. For an experiment
change, explain which comparison or measurement the change enables.

## Run the CPU checks

From the root of your checkout, use the same lightweight dependencies as CI
with Python 3.10, Git and Bash.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r deploy/locks/extension-ci.requirements.txt
bash deploy/scripts/test.sh -q
```

Alternatively, create the [ovlab-tester Conda environment](deploy/environments/ovlab-tester/README.md)
and run `conda run -n ovlab-tester bash deploy/scripts/test.sh -q`.

The default suite checks package boundaries, extension wheels, worker
isolation, recovery, offline evidence and Playground sessions. It creates a
temporary copy including uncommitted source edits, selects the bundled CPU
registry and leaves your machine profiles and runs alone. After dependency
setup it runs offline.

To narrow the suite, pass paths relative to the repository root.

```bash
bash deploy/scripts/test.sh code/tests/unit/test_architecture.py -q
bash deploy/scripts/test.sh code/tests/unit/playground/test_session.py -q
```

## Choose the right home for a change

| Change | Where to start |
| --- | --- |
| CLI, workflows or execution | [benchctl](code/apps/benchctl/) and [CLI tests](code/tests/unit/cli/) |
| Episode loop or a shared interface | [Runner](code/apps/runner/) and [packages](code/packages/) |
| Policy or benchmark | [Independent extension guide](docs/EXTENSION_DEVELOPMENT.md), [policy example](examples/policy-plugin/) and [benchmark example](examples/benchmark-plugin/) |
| Metric, quantization or presentation | [Modules](modules/) and [module developer guide](docs/MODULES.md) |
| Workflow Studio | [Browser editor](code/apps/workflow-builder/) and [browser tests](code/tests/workflow_builder/) |
| Playground | [Native app](code/apps/playground/), [browser UI](code/apps/playground-ui/) and [runtime checks](code/apps/playground/README.md) |
| Documentation or website | [README](README.md), [guides](docs/) and [Pages build](docs/site/README.md) |

Read the [architecture](ARCHITECTURE.md) before changing an interface.
Keep model dependencies inside the policy project and benchmark-specific
behavior inside the benchmark. Reports consume recorded evidence. If a
change affects configuration identity, replay or resume, test both a valid
case and an incompatible or incomplete input.

## Check the affected feature

**CLI and Studio.** The broader suites use the pinned controls. Prepare them
from the [host environment](ENVIRONMENT.md) with `./ovlab plugin sync --controls-only`
while online. The test runner never downloads missing plugins. Use Node.js
for the editor logic and the [browser environment](deploy/environments/ovlab-tester/README.md#report-browser-tests)
for Chromium tests. Check the test summary for skipped browser cases.

```bash
bash deploy/scripts/test.sh code/tests/unit/cli/ -q
node --test code/apps/workflow-builder/core.test.cjs
python deploy/scripts/build-workflow-catalog.py --check
bash deploy/scripts/test.sh code/tests/workflow_builder/ -q -rs
bash deploy/scripts/test-report-browser.sh -q
```

Regenerate the public catalog with `python deploy/scripts/build-workflow-catalog.py`
when its inputs change. Review the generated diff. Keep `--private` bundles
on your own machine.

**External projects.** Set `OVLAB_EXTENSION_REGISTRY` and pass explicit test
paths for a development registry. Relative project paths resolve from the
original checkout. Require full commit IDs when updating published Git
sources. Include the corresponding plugin checks and version compatibility
in your pull request.

**Checkpoints.** The revision matrix covers local, downloaded, remote and
pinned sources without model inference.

```bash
bash deploy/scripts/test.sh \
  code/tests/unit/training/test_revision_scenarios.py \
  code/tests/unit/cli/test_checkpointing.py \
  code/tests/unit/cli/test_revision_deployment_scenarios.py
```

**Native and cluster changes.** Run the relevant [Playground checks](code/apps/playground/README.md)
or [site qualification steps](docs/HPC_EXECUTION.md) when the environment is
available. Distinguish a dry run from an actual execution. Record outstanding
hardware checks so another contributor can reproduce them.

## Submit a pull request

1. Branch from the revision you intend to change. Check the target branch
   before opening a pull request. OVLAB development may be ahead of the
   default branch.
2. Keep behavior, regression tests and their documentation together. Separate
   unrelated changes into focused commits.
3. Review `git status --short`, `git diff --cached --stat` and
   `git diff --cached --check`. Keep credentials, private Studio links,
   local profiles, datasets, checkpoints, runs and generated reports out of Git.
4. Describe the user-visible change, how to reproduce it, the checks you ran
   and any skipped tests. Include a small sanitized screenshot for UI changes.
   Call out configuration, compatibility or evidence-format changes explicitly.
