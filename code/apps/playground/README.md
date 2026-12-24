# OVLAB Playground

Run interactive missions in the native LIBERO-Goal tabletop environment. The
local service controls one simulator, one policy episode at a time and one
browser tab. Closing the tab pauses an active mission. Reload the printed URL
to reconnect.

## Shut down Playground

Press **Ctrl+C** in the terminal or choose **Shut down** beside **Local session**
and confirm. Fullscreen has the same power button in the side panel. Playground
finishes the current control step, saves a running or paused mission as
`stopped` without a verdict, finalizes the MP4 if recording and closes the
simulator and model connections. Wait for **Playground stopped** before
closing the terminal. Shutdown interrupts an image build and waits for
in-flight predictions and model cleanup. Docker allows each model up to
30 seconds to exit.

Shutdown stops the Docker instances this session created via **Start locally**
or `--deploy`. Reusing an existing deployment keeps it running. A model
started here and shared with another client stops when this session exits.
Start it separately with `./ovlab deploy run` if it should outlive the session.
Use **Stop** in the task controls to finish only the mission.

To close all your local Playground sessions and release the GPUs used by
models they started, run this from a second terminal in the same checkout.

```bash
./ovlab playground stop
```

The command stops model services created through **Start locally** or
`--deploy`, including leftovers from earlier sessions.
It preserves independently started services, even when Playground reused
them, and keeps weights, missions and reports. Use the same model data root
as at launch. Repeating the command is safe. Add `--json` for the session
count and stopped deployment IDs.

Processes and containers started before ownership tracking have no marker.
For those sessions use Ctrl+C in the original terminal and
`./ovlab deploy stop SERVICE_ID` for the associated deployment.

## Run from the checkout

The host needs the registered LIBERO plugin control, its native runtime and
`metrics-standard`. The control and runtime are separate. Check the selection
with `./ovlab plugin inspect libero`. If the control is missing, acquire it
with `./ovlab plugin check libero`. The app uses the selected catalog offline.

Use a Python 3.10 environment with the benchmark project's runtime installed
(including PyTorch, LIBERO at the plugin's upstream pin, robosuite 1.4.1 and
MuJoCo 3.9.0). Point `LIBERO_CONFIG_PATH` at a directory containing LIBERO's
`config.yaml` if the default `~/.libero` is unsuitable. Its assets, BDDL and
initial states must come from that runtime. EGL is the default.

On WSL, Playground defaults to Mesa llvmpipe for the scene cameras.
This avoids a native crash during startup that can follow
`D3D12: Removing Device`. Software rendering uses CPU time and can reduce
frame rate. GPU inference in the model service is independent of this setting.

- Use `./ovlab playground --renderer software` to request llvmpipe explicitly.
- Use `./ovlab playground --renderer system` to try the system driver on WSL.
- The default `--renderer auto` preserves explicit Mesa driver settings,
  a selected `MUJOCO_EGL_DEVICE_ID` or a non-EGL `MUJOCO_GL` backend.
  Outside WSL, auto uses the system driver.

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

- **Assets → Robot** switches between Mounted Panda, Sawyer and KUKA iiwa in the installed
  robosuite runtime. The arms share the Panda gripper, tabletop and OSC controller.
  Switching preserves scene objects and uses the new robot's own starting pose.
  Only Mounted Panda accepts the current LIBERO model services. Switching to
  another arm while attached selects physics only and keeps the connection
  available for later use.
- **No model** is the default. No policy service,
  checkpoint or inference is needed. The arm holds its pose while the scene
  evolves. Use **Robot controls** to jog X, Y, Z and operate the gripper in
  Edit. These edits also create snapshots.
- **Run settings → Motion preview** or `--demo` runs scripted movement. Both local
  modes record task text without interpreting its meaning.
- For instructions interpreted by a policy, choose **Mounted Panda**.
  **Model** lists healthy local deployments and connected policy endpoints.
  Picking a deployment connects it directly. The list refreshes in Edit mode.

### Connect a model in the browser

**Connect model → Existing** looks up OVLAB Docker deployments in the current
model data root. It checks container identity, health and the published
`127.0.0.1` binding. Select a service and click **Connect**. Use **Refresh**
to repeat discovery. For a manually managed RPC endpoint use the CLI options
below. Discovery never probes unrelated ports.

**Connect model → Start locally** lists plugin defaults and deployment files
from `configs/deploy/`. Review the weights, select an inference precision,
and choose **Start & connect**. Enable image building or missing weight
downloads when needed. A second deployment needs its own ID and sufficient
free memory. The connector tries the preferred port, then automatically
selects a free one if necessary.

The three indicators track **Handshake / config**, **Create** and **Connect**.
Playground checks the configuration, starts or verifies the selected service,
then connects to its port and negotiates policy capabilities. A successful
connection selects the model and keeps it available between missions.
Long runs and pauses can temporarily make older images report an unhealthy
Docker status. Playground keeps the established connection while the same
verified container is running on its original port. Stopping or replacing
that container retires the connection.

### Start a model from the CLI

`--deploy` accepts a registered plugin ID, a plugin deployment URI or a local
[deployment YAML](../../../DEPLOYMENT.md). For example, save this as
`configs/deploy/my-oft.yaml` and reopen the model dialog to see it.

```yaml
schema_version: ovlab.deployment/v1
kind: deployment
extends: plugin://openvla-oft/deploy/default.yaml
id: my-oft
runtime:
  quantization: 8bit
service:
  host: 127.0.0.1
  port: 8123
```

Choose one launch command. The first uses the plugin's build settings.
The second uses a previously built image and cached weights. The last two
connect to an existing endpoint.

```bash
./ovlab playground --deploy openvla-oft
./ovlab playground --deploy configs/deploy/my-oft.yaml --no-build --offline
./ovlab playground --policy-port 8000 --video
./ovlab playground --policy-socket /path/to/policy.sock --seed 42 --initial-state 0
```

`--deploy-port` and `--quantization` override YAML settings for one deployment.
If port 8000 is occupied, use `--policy-port 8000` to connect to the running
OVLAB policy or `--deploy openvla-oft --deploy-port 8001` for a separate
deployment when 8001 is free. The CLI checks the requested port before building
an image or resolving weights and reports conflicts without switching ports.
The UI port is set separately with `--port`. A matching running deployment is
verified and reused. [Shutdown](#shut-down-playground) releases newly started
services. Use `./ovlab deploy stop my-oft` to stop an existing deployment explicitly.
Use the same user for a private Unix socket. A single-use Unix service exits
when its client closes.

For pinned weights the deployment resolver checks the local profile
(`--profile` or `OVLAB_LOCAL_PROFILE`), Hugging Face cache, then the managed
`<OVLAB_MODEL_DATA_ROOT>/checkpoints/huggingface` cache. The dialog previews
directory availability. Startup verifies file sizes and hashes before mounting
the checkpoint read-only. Missing weights can be downloaded from the registry's
Hugging Face repository with explicit permission in the dialog or by default
with CLI `--deploy`. Use `--offline` to disable downloads in both paths.
Image builds can also require source and package downloads. QuIC needs a
configured adapter and its hashes in the selected policy.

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
   Click a movable object in the viewport or **Scene objects** to show its
   [transform controls](#move-and-rotate-objects). **Orbit** rotates the
   camera even when dragging over an object. Original task objects stay
   present. Added objects can be removed.
3. Use **Operator verdict** for manual scoring or
   [build conditions](#success-criterion-builder) for automatic completion.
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
6. Each change in Edit mode and each mission end makes a snapshot. Restore a previous snapshot to
   try another instruction from the same state during this session. Snapshots
   include the robot, native integration state, gripper control, time and scene additions.

## Success Criterion Builder

Select an object, then click **Run settings → Success criterion → Build**.
Choose an object or drawer, a condition and any target or threshold it needs.
The list includes objects added from Assets. Each row previews the current
result. Click **Apply criteria** to use the rules for subsequent missions.
**Edit → Use operator verdict** restores manual Success and Failure buttons.
The builder and the live checklist also work in fullscreen.

| Condition | How Playground checks it |
| --- | --- |
| On | For movable pairs, the first object contacts the second from above with their body origins less than 3 cm apart horizontally. For a fixture surface such as the wine rack, it checks contact and the projected center within the surface. |
| Inside | The object's center of mass is inside the drawer region. For bowls and mugs, Playground estimates an elliptical opening from the collision bounds and also checks the object's base. This approximation does not require the entire object to fit below the rim. |
| Touching | MuJoCo reports contact between the two objects. |
| Distance less than | The straight-line distance between centers of mass is below the threshold in cm. |
| Lifted above table | The object's lowest collision point is above the specified height in cm relative to the tabletop. |
| Is open | The selected drawer satisfies the fixture's native open predicate. |

Use **All · AND** or **Any · OR**, **NOT** on individual conditions and
**+ Group** for one level of subgroups. The builder accepts up to 12 conditions.
For example, require a second bowl on a second plate and either an open top
drawer or a lifted box. All requirements must hold on the same control step.
The first matching step ends the mission, including step one if the goal is
already met. A timeout counts as a missed goal. A manual stop stays unscored.

During a mission, Live mode can change the measured scene. Rules stay fixed.
Removing a referenced object in Edit or restoring a scene without it blocks
the next run until you repair the criteria or return to manual scoring.
Adding another copy of the same asset gives it a new ID. Restoring a
snapshot with the original instance makes the rule available again.
**Final conditions** and the Lite report preserve the last readings even
when the scene resets to its starting snapshot.

## Fullscreen and Live mode

Use the fullscreen button beside the camera controls to focus on the scene.
The same button or Esc returns to the editor. The task field, pause, step,
resume and stop controls stay available. Policies that support changing
instructions accept **Update instruction** during a mission. The side panel
shows progress, elapsed time, inference latency, predictions, live edits
and a summary of the last run.

Resource counters update roughly every two seconds in fullscreen. **model**
identifies the selected Docker container. CPU usage is its share across
the host's logical cores. **simulation** measures the local Playground
process in physics and preview modes. GPU activity and VRAM use come from
`nvidia-smi`. When the driver only supplies whole-card readings, **device**
includes other applications on the displayed GPU. A dash means unavailable.

Turn on **Live mode** to select, move or rotate objects while running or
paused. Releasing a drag records the step, object and pose in `mission.json`
under `scene_edits`. The Lite report lists each move. Playground discards
queued actions and stale inference results so the next prediction uses the
changed scene. Adding or removing objects and changing the robot require Edit.

## Move and rotate objects

Select an object in **Edit** or **Live mode**. The handles follow the camera and mark the
world axes. Red is X, green is Y and blue is Z.

| Control | Action |
| --- | --- |
| **Move** (W) | Drag an arrow to move along one axis. Drag the white center or the object to move in the XY plane. |
| **Rotate** (E) | Drag a ring to turn the object around its center of mass. |
| Shift while dragging | Snap coordinates to 1 cm or rotations to 15° increments. |
| Esc | Cancel the current drag or clear the selection. |
| **On table** | Lower the object to the tabletop in its current orientation. |

For precise changes, enter X, Y and Z in metres and click **Set position**.
These are the object's joint coordinates. Use **Axis** and **Angle (°)** to
apply a relative rotation. The table limits downward motion. Raised objects
are subject to gravity when simulation resumes.

The main camera previews a drag. Releasing it in Edit saves one snapshot. If the
placement overlaps another body, Playground keeps the previous pose. Select
a previous snapshot and choose **Restore** to undo a completed change.

## Record a mission

Before starting a run, enable **Run settings → Record video** and choose
5, 10 or 20 fps. The setting stays on for subsequent missions until you
turn it off. Recording is off by default. You can also enable it at launch.

```bash
./ovlab playground --video
./ovlab playground --demo --video-fps 10
./ovlab playground --deploy openvla-oft --record-video --video-fps 20
```

`--video` and `--record-video` select 5 fps by default. Specifying
`--video-fps` alone also enables recording. Each MP4 captures the main
camera in simulation time. Pauses and waits for inference add no footage.
At 20 fps every control step is recorded, which can slow down Max speed.

After a run ends, choose a mission under **Recordings** and use **Play video**
or **Download MP4**. This list covers the current session. The files remain
on disk after you close Playground.

## Output

The launcher honors `OVLAB_RUNS_ROOT` and `OVLAB_EXPORTS_ROOT`. Otherwise it uses
`runs` under `OVLAB_DATA_ROOT` (default sibling `ovlab-data`) and `exports` beside
the selected runs root. Each output goes under `playground/pg-<uuid>/`.

- The session index tracks providers, snapshots, parents and missions. A
  mission records its own robot, policy identity, scene, requested and effective instruction steps,
  inference chunks, executed action indices, episode metrics and SHA-256 checksums.
- Physics-only traces record hold commands with empty prediction IDs and
  chunk index −1. Their instruction has no effective prediction step.
- **Lite report** opens a per-mission HTML file under exports. Keep the adjacent
  `<mission-id>.mp4` with the HTML file when copying a recorded mission.
  The original video is in `missions/<mission-id>/video.mp4` under the session's runs directory.
- `mission.json` stores the rule tree in `goal` and final checks in
  `metrics.goal_status`. Custom conditions and operator verdicts are
  exploratory and leave `benchmark.task_success` unset. The standard episode methods report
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
`MjSpec` transfer, arm switching, the asset library, transform previews, rollback, predicates and camera inputs. It needs
the native runtime described above and uses no policy service.

```bash
PYTHONPATH="$(printf '%s:' "$PWD"/code/{packages,apps}/*/src)" MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe \
  .ovlab-env/playground/bin/python code/tests/manual/playground_native.py
```

For the opt-in [Chromium test](../../tests/manual/playground_browser.py), start
a **fresh test session** with `--demo --video` or the OFT endpoint and `--video`.
Use a temporary data root to keep the test output separate. Run the following
in the [browser environment](../../../deploy/environments/ovlab-tester/README.md#report-browser-tests)
with the port printed by Playground. The test edits the scene, checks video
playback, exercises the transform handles and scores a newly added pair.
In scripted demo mode the test ends by shutting down the session from the browser.

```bash
python code/tests/manual/playground_browser.py --port PORT
```

For the model-free browser check, start a fresh `./ovlab playground` without
video and use `python code/tests/manual/playground_browser.py --port PORT --physics`.
It measures 140 steps at Max speed, jogs the robot, switches arms, restores
the initial snapshot and selects scripted motion.
