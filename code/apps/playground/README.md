# OVLAB Playground

Run interactive missions in the native LIBERO-Goal tabletop environment. The
local service controls one simulator, one policy episode at a time and one
browser tab. Closing the tab pauses an active mission. Reload the printed URL
to reconnect. Ctrl+C ends the foreground service.

## Run from the checkout

The host needs the registered LIBERO plugin control, its native runtime and
`metrics-standard`. The control and runtime are separate. Check the selection
with `./ovlab plugin inspect libero`. If the control is missing, acquire it
with `./ovlab plugin check libero`. The app uses the selected catalog offline.

Use a Python 3.10 environment with the benchmark project's runtime installed
(including PyTorch, LIBERO at the plugin's upstream pin, robosuite 1.4.1 and
MuJoCo 3.9.0). Point `LIBERO_CONFIG_PATH` at a directory containing LIBERO's
`config.yaml` if the default `~/.libero` is unsuitable. Its assets, BDDL and
initial states must come from that runtime. EGL is the default. Set
`MUJOCO_GL` before launch to override it.

With that native environment active, install the UI dependencies into a
local environment. The checkout launcher finds it for Playground commands.
An explicit `OVLAB_PYTHON` still takes precedence.

```bash
python -m venv --system-site-packages .ovlab-env/playground
.ovlab-env/playground/bin/python -m pip install websockets==15.0.1 'Pillow>=10' 'imageio-ffmpeg>=0.6'
./ovlab playground
```

Open the `http://127.0.0.1:PORT/` address printed for **this launch**. Playground
chooses a free port by default. Use `--port NUMBER` for a fixed port.
On WSL, Windows may serve a different application on the same loopback port.
When Windows `curl.exe` is available, Playground checks the session identifier
from Windows before printing the URL. It retries automatic ports on a mismatch
and reports a conflict for a fixed port. If no check is possible, verify that
the page header says **OVLAB Playground**.

## Robot, model and speed

- **Robot** switches between Mounted Panda, Sawyer and KUKA iiwa in the installed
  robosuite runtime. The arms share the Panda gripper, tabletop and OSC controller.
  Switching preserves scene objects and uses the new robot's own starting pose.
  Only Mounted Panda accepts the current LIBERO model services. Switching to
  another arm while attached selects physics only and keeps the connection
  available for later use.
- **Model → No model · Physics only** is the default. No policy service,
  checkpoint or inference is needed. The arm holds its pose while the scene
  evolves. Use **Robot controls** to jog X, Y, Z and operate the gripper in
  Edit. These edits also create snapshots.
- **Model → Motion preview** or `--demo` runs scripted movement. Both local
  modes record task text without interpreting its meaning.
- To follow text with a model, select a registered project under **Model** and
  enter its running service's local port. **Connect model** also accepts an
  OVLAB service directly. The handshake checks the action and sensor contracts.
  The dropdown keeps connected models for switching between runs. The CLI
  accepts an initial loopback TCP endpoint or a private Unix socket.

```bash
./ovlab playground --policy-port 8000 --video
./ovlab playground --policy-socket /path/to/policy.sock --seed 42 --initial-state 0
```

The TCP client connects to loopback. A persistent deployment can be prepared
separately with [ovlab deploy](../../../DEPLOYMENT.md). For example, inspect
the plan with `./ovlab deploy run plugin://openvla-oft/deploy/default.yaml --offline --dry-run`.
Playground never deploys a model or downloads weights. Use the same user for
a private Unix socket. A single-use Unix service exits when its client closes.

The current OFT plugin is specialized for **LIBERO-10**. Its verified repository,
auxiliary filenames, method and normalization all depend on the suite. Using
those weights here exercises a cross-suite mission. The browser shows the
negotiated checkpoint and the record keeps the service identity. Dedicated
Goal qualification requires an updated standalone plugin and weights.

**Speed** controls wall-clock pacing. At 1× the target is 20 control steps
per second. At 2× the target is 40. Max removes pacing and limits viewport
refresh to prioritize physics. All modes preserve the 20 Hz simulation clock,
controller and substeps. The rate above the viewport measures completed
control steps per wall-clock second. Video encoding adds work.

Local camera previews update on edits, on pause and once per second during
paced playback. Max defers the auxiliary previews until playback pauses or
ends. With a model attached, these views show its last input. Inference runs
on a separate worker. When the action queue empties the simulator waits for
a valid prediction. You can still orbit, pause, edit instructions or stop.

## Edit, run and compare

1. The workspace starts from the selected initial state of
   `put_the_bowl_on_the_plate` and ten settling steps. The camera can orbit
   and zoom independently of the two policy sensors.
2. Search **Assets** and click an entry or drop it directly onto the tabletop.
   Choose **Move** and drag an object or enter X and Y in metres and click
   **Set position**. **Orbit** rotates the camera even when dragging over an
   object. Original task objects stay present. Added objects can be
   removed. A failed placement restores the preceding state.
3. Choose an operator verdict or a native predicate. The bowl predicate refers
   to the original pair. The drawer predicate refers to the top drawer.
   Editing the instruction leaves the selected goal unchanged.
4. Enter a **Task instruction** above the scene. Choose **Reset to start** or
   **Keep final state**. Start the run with the button or Ctrl+Enter, pause,
   step, resume, submit a verdict or stop. On dynamic policies, **Update
   instruction** takes effect at the next prediction. **Flush queue** discards
   the remaining local actions. It leaves the model's internal state alone.
   Revising an in-flight request discards its returned actions and uses a
   new request ID at the same control step.
5. The small views show the policy inputs, refreshed at prediction time. The
   line projects the remaining OSC translation commands from the gripper.
   It omits contact dynamics. Each heatmap column is a seven-dimensional action
   in execution order. Hover for values. RPC 2.0 carries decoded actions only.
6. Each edit and mission end makes a snapshot. Restore a previous snapshot to
   try another instruction from the same state during this session. Snapshots
   include the robot, native integration state, gripper control, time and scene additions.

## Output

The launcher honors `OVLAB_RUNS_ROOT` and `OVLAB_EXPORTS_ROOT`. Otherwise it uses
`runs` under `OVLAB_DATA_ROOT` (default sibling `ovlab-data`) and `exports` beside
the selected runs root. Each output goes under `playground/pg-<uuid>/`.

- The session index tracks providers, snapshots, parents and missions. A
  mission records its own robot, policy identity, scene, requested and effective instruction steps,
  inference chunks, executed action indices, episode metrics and SHA-256 checksums.
- Physics-only traces record hold commands with empty prediction IDs and
  chunk index −1. Their instruction has no effective prediction step.
- **Lite report** opens a per-mission HTML file under exports. With `--video`,
  the viewport is recorded every fourth control step at 5 fps of simulation
  time. Keep the adjacent MP4 with the HTML file when copying a report.
- Unscored stops and timeouts have no operator verdict. Only native predicates
  supply a benchmark success signal. The standard episode methods report
  unavailable or insufficient data explicitly. Elapsed time includes pauses.

These are exploratory files. The app creates no canonical run, evidence seal,
scientific identity or ordinary report. Promotion and general-purpose scene
import are future work in the [implementation plan](../../../docs/PLAYGROUND.md).

## Verification

Run the CPU suite from the repository root in `ovlab-tester`.

```bash
bash deploy/scripts/test.sh code/tests/unit/playground code/tests/unit/test_architecture.py
```

The opt-in [native probe](../../tests/manual/playground_native.py) checks one
`MjSpec` transfer, arm switching, the asset library, rollback, predicates and camera inputs. It needs
the native runtime described above and uses no policy service.

```bash
PYTHONPATH="$(printf '%s:' "$PWD"/code/{packages,apps}/*/src)" MUJOCO_GL=egl \
  .ovlab-env/playground/bin/python code/tests/manual/playground_native.py
```

For the opt-in [Chromium test](../../tests/manual/playground_browser.py), start
a **fresh test session** with `--demo --video` or the OFT endpoint and `--video`.
Use a temporary data root to keep the test output separate. Run the following
in the [browser environment](../../../deploy/environments/ovlab-tester/README.md#report-browser-tests)
with the port printed by Playground. The test edits the scene and runs one mission.

```bash
python code/tests/manual/playground_browser.py --port PORT
```

For the model-free browser check, start a fresh `./ovlab playground` without
video and use `python code/tests/manual/playground_browser.py --port PORT --physics`.
It measures 140 steps at Max speed, jogs the robot, switches arms, restores
the initial snapshot and selects scripted motion.
