# OVLAB Workflow Studio

Use the first command for offline editing. The second enables local execution.

```bash
ovlab editor
ovlab editor --serve
```

On WSL, the command opens the editor with the default Windows browser. It also
works from another directory. Alternatively, open [`index.html`](index.html)
directly in a modern browser. The checked-in HTML,
CSS, JavaScript and repository catalog work through `file://` without a build
step or network access. **Run** is disabled in this mode.

On WSL, `--serve` uses Windows `curl.exe` to check a public session marker
before opening the private Studio URL. If another application answers, Studio
retries automatic ports or rejects a conflicting fixed port. If the check is
unavailable, Studio prints the link without opening it. Check localhost
forwarding before using the link. Keep it private.

## Add from the canvas

Right-click a card in **Blocks** or **Builder** to open its menu. Right-click
the background or use **Add** in the toolbar to work with the current
selection. The menu shows the destination before you commit the change.
Text inputs keep their normal editing menu.

- In **Blocks**, **Add model** opens an empty slot. Pick a model to add a
  branch or cancel to keep the current experiment. To copy an existing
  branch with its training settings and checkpoint handoff, right-click
  that model and choose **Duplicate model**.
- **Group**, **Training**, **Evaluation** and **Train → evaluate** add a
  child to the indicated node. Studio opens **Builder** and brings the new
  node into view. Undo restores the previous document and selection.
- Focus a card, its heading or the canvas and press **Shift+F10** to open
  the menu. Use the arrow keys to move, Enter to add or Escape to cancel.
  On touchscreens, select the parent in **Hierarchy** and tap **Add**.

Use **Focus canvas** on a desktop to toggle the side panels. **Reset layout**
returns moved blocks to their original positions. Narrow screens stack cards
and preserve desktop positions for the next wide view.

## Blocks and runs

A fresh Studio session starts with an empty model slot. Returning sessions
restore the saved workflow. Choose **New** to start over, then click the dashed
**Choose model** field or a card in **Available models**. You can also load a
complete example from the workspace sidebar.

After choosing the first model, use **Choose benchmark** or select a suite
directly on the benchmark card. The same picker is available from the
right-click menu. The draft stays editable while the benchmark is empty.
Select a benchmark to enable YAML export and run planning.

**Choose by name** lists the tasks supplied by the selected benchmark.
You can also enter comma-separated indices or use **Select all**. Providers
with opaque task IDs get a separate text field. The episode count combines
the task selection, rollouts per task and number of models. Expand
**Execution & reporting** for the provider's renderers, metrics and report.

The public catalog offers LIBERO-10, LIBERO-Spatial, LIBERO-Object and
LIBERO-Goal. Merged LoRA and OFT require LIBERO-10. Comparisons show suites supported by
every model. Changing suites resets a partial selection to the first task.
A selection of all tasks carries over. Changing the evaluation suite leaves
the training dataset unchanged.

When policies require different camera inputs, **Observation by model**
lists each profile. QuIC uses the primary camera and OFT uses the primary
and wrist cameras. The suite, tasks, seed and rollout count remain shared.

Studio reads adapter methods and inference precision from the selected
provider. The OpenVLA LoRA policy can use merged weights or train an adapter.
QuIC requires an adapter and defaults to training one. The local server also
lists saved checkpoints with matching methods. Check the training dataset,
base checkpoint and optimizer steps before starting a run. A fixed precision
appears as a note.

**Compare model** opens another empty slot. Its selection creates a branch
with the same benchmark. **Compare precision** expands the selected modes into
sequential branches. Shared benchmark edits apply to all branches.

Click a block or press Enter on its heading to edit its properties in the
right panel. **Settings** also reveals the panel in focus mode. In **Builder**,
select a node to edit its phases and dependencies. Selecting the root edits
that node. Click empty canvas space, use **×** or press Escape outside a field
to clear the selection and return to **Experiment settings** for worker and
report settings.

Complex imports open in **Builder** to preserve dependencies and overrides.
Drag headings to reposition blocks and use **Save layout** to download a
separate `<id>.studio.json` file. The layout and target stay outside the YAML.

With `--serve`, the catalog comes from the active registry. The server accepts
registered profiles, components and report templates. Edit host paths, engine
bindings and executables on disk. A [run target](../benchctl/CLI_README.md#workflow-studio-and-detached-local-jobs)
in `configs/targets/` is optional. **Run** checks the current document with the
OVLAB planner. Review the steps, episode counts and compatibility, then choose
**Start run**. A template check covers a future or bound checkpoint. OVLAB
checks the actual weights at launch. Hardware and model availability are
separate from static planning.

**Run** also lists previous Studio jobs for this checkout and registry. Open a
job to see phase progress, saved episodes, recent training loss, logs and its
report. **Cancel run** interrupts the supervisor. **Resume** uses the saved
experiment and verifies completed phases. Keep the server URL private and
use `--no-open` to print it without opening a browser.

To try a CPU run, complete the setup and image build in the
[independent plugin example](../../../examples/benchmark-plugin/README.md).
From the same checkout, run the following in a shell with the built images available.

```bash
source configs/local/cpu-plugin-example.sh
mkdir -p configs/targets
cp -n examples/targets/cpu.yaml configs/targets/
./ovlab editor --serve
```

Choose the example policy and benchmark, select **cpu** and open **Run**. To exercise
grouped reporting with two copies, right-click the model and choose
**Duplicate model** before opening **Run**.

## Build a workflow

1. Start from a repository workflow, import an existing workflow YAML/JSON, or
   choose **New**.
2. Select a node in the outline or canvas. **Add child node** creates a group,
   training phase, evaluation phase, or a train → evaluate branch. New phases
   reuse inherited settings. Without inherited evaluation settings, a new
   evaluation selects the nearest LoRA/QuIC training source automatically.
3. Select real training/evaluation profiles in the inspector. Override task
   groups, optimizer settings, evaluation tasks, episode limits, components,
   quantization and renderer as needed.
4. Set **Execute at this node** explicitly. A group with neither phase enabled
   only passes configuration to children. The editor warns when a parent and
   its descendant execute the same evaluation, even when their display names
   differ. **Evaluate only children** removes the parent's redundant evaluation
   while keeping its training phase.
5. Select **Checkpoint source** to bind evaluation to a training phase. The
   dependency is added automatically. Renaming or moving a node updates its
   checkpoint and explicit dependency references.
6. Review **Execution plan** and **YAML**, then **Export YAML**. Save the download
   under `experiments/workflows/` and validate it with the actual resolver:

   ```bash
   ovlab run experiments/workflows/my-experiment.yaml --plan
   ovlab run experiments/workflows/my-experiment.yaml
   ```

Move nodes by dragging them onto a parent in the outline or selecting a parent
in the inspector. Duplicate/delete act on the whole subtree. Undo/redo preserve
the document and selection. The browser stores the workflow and its unapplied
editor draft when local storage is available; YAML export is the portable saved
copy. **Advanced phase
configuration** edits the local `node.config` as JSON without losing fields
that do not have a dedicated control.

YAML and advanced JSON drafts survive node selection, tab changes and reloads.
The draft banner offers **Open draft** and **Discard edits**. Apply or discard
the draft before changing other settings, undoing or exporting; merely visiting
another node never drops its text. JSON parse/structure errors stay next to the
editor. Workflow replacement requires confirmation when a draft is present;
Undo restores that draft as well as the previous workflow.

The canvas opens at a readable scale. Drag its background to pan, use the zoom
buttons, or choose **Fit** for a complete overview. Zoom keeps the viewport's
center. Keyboard arrows navigate the outline. On smaller screens, **Edit node**
jumps directly to the selected node's inspector, and **New** stays available.

Execution previews include all configured phases, even when a dependency cycle
blocks scheduling. The table shows training settings, evaluation task/episode
coverage, inference precision and checkpoint sources. Errors block export;
warnings remain visible and offer direct fixes where applicable.

The inspector distinguishes local profile selection from inheritance. Empty
override fields use the inherited/profile value. **Reset** removes a local
override; an inherited override can still apply. Mappings merge recursively and
lists replace their inherited values, matching the CLI.

## Capabilities and validation

Profiles and components come from the repository, including resolved `extends`
chains. The catalog also contains LIBERO task names from its pinned source.
Supported UI options follow those profiles: LoRA/QuIC training, Vanilla/LoRA/OFT/
QuIC evaluation, native mock evaluation, and supported inference precision modes.
Checkpoint handoff supports LoRA and QuIC training followed by evaluation.
The editor blocks export of PTQ, QAT and training `checkpoint_from` inputs.
Use `ovlab run WORKFLOW --plan` directly for those workflows.

Unchanged catalog workflows show the dependency order and training GPU requests
validated by the OVLAB planner. Editing a workflow switches the plan to a
browser preview. The worker limit controls concurrent phases. GPU placement
and availability depend on the execution environment.

Browser checks cover tree structure, inheritance, phase dependencies, cycles,
known checkpoint compatibility, quantization restrictions and common numerical
settings. They complement the Python schemas; **`ovlab run … --plan` remains the
authoritative validation**. The static editor cannot inspect GPU capacity, model
files, dataset availability or adapter hashes on disk. These are checked by the
CLI and runtime. Creating or exporting a workflow does not execute workloads.

Only workflow documents (`kind: workflow`, `ovlab.experiment/v1`) can be imported.
Select standalone training/evaluation YAMLs as profiles. Use a private export
to include personal profiles from `experiments/`. YAML
uses the same bounded subset as OVLAB: two-space indentation, mappings, sequences,
inline scalar lists and quoted/plain scalars. Comments/formatting are normalized
on export. Duplicate keys and unsupported YAML features are rejected.

## Refresh the repository catalog

The checked-in catalog uses the public examples and components listed in
`ovlab_benchctl.workflow_catalog`, the pinned `plugins/registry.json`
and declared module templates. Regeneration requires the pinned plugin
checkouts to be cached locally. After changing those inputs, run the following
commands from the repository root.

```bash
python deploy/scripts/build-workflow-catalog.py
python deploy/scripts/build-workflow-catalog.py --check
```

The generator validates examples with the Python planner before replacing
`catalog.js`. The catalog identity covers the registry and normalized catalog
contents. Local registry overrides, timestamps and absolute checkout paths
stay out of the public snapshot. The check command compares bytes without
writing files. Generation runs offline without loading models.

### Export a private editor

To include your own recipes, run one of these commands.

```bash
python deploy/scripts/build-workflow-catalog.py --private
python deploy/scripts/build-workflow-catalog.py --private ~/my-private-ovlab-editor
```

The first command creates the ignored `code/apps/workflow-builder/.generated/`
directory. The second uses a new directory outside the checkout. Both require
a fresh destination. Open its `index.html` directly and keep the bundle private.
The bundle includes the static editor and a catalog with local YAML and JSON
recipes from `experiments/`. Invalid recipes appear under **Catalog & supported
features**. Browser drafts are stored separately from public editor drafts.
The original editor opened by `ovlab editor` continues to use the public catalog.

## Checks

With Node.js installed:

```bash
node code/apps/workflow-builder/core.test.cjs
```

Browser and resolver parity tests live in
[`code/tests/workflow_builder/`](../../tests/workflow_builder/). Install pytest,
Playwright and its Chromium browser in a development environment, then run:

```bash
python -m playwright install chromium
bash deploy/scripts/test.sh code/tests/workflow_builder/
```

`OVLAB_NODE` can select a Node executable. Browser tests use only local files and
temporary downloads, and pass those downloads to the real workflow planner.

## Files

| File | Purpose |
| --- | --- |
| `index.html`, `styles.css` | Accessible, responsive editor shell and styling. |
| `app.js` | Node editing, canvas, forms, source editor and local draft history. |
| `core.js` | Pure inheritance, dependency planning, validation and YAML import/export. |
| `dom.js` | Updates live form controls without detaching the target of a click or losing focus. |
| `catalog.js` | Generated repository profiles, components, tasks and examples. |
| `core.test.cjs` | Dependency-free core regressions. |
