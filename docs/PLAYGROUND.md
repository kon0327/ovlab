# OVLAB Playground

**Working local prototype on OVLAB 0.2.0** · 2026-12-18 · baseline `eb7a14f`.
The editor uses native LIBERO-Goal with optional policy connections. It
supports Mounted Panda, Sawyer and KUKA iiwa for model-free exploration.
Mounted Panda covers the interactive policy loop in section 10. OFT has been
exercised with the registered LIBERO-10 checkpoint. Dedicated Goal weights,
variant B parity and general provider composition remain open.

Start with the [runtime and controls guide](../code/apps/playground/README.md).
With the native environment ready, run `./ovlab playground` for physics alone,
`./ovlab playground --demo` for scripted
motion or `./ovlab playground --policy-port 8000 --video` for an existing RPC
service. Choose the robot under **Assets**. **Model** lists available
deployments. Use **Connect model → Existing** to discover local services
or **Start locally** to launch a plugin or deployment YAML with automatic
port selection. The CLI equivalent is `./ovlab playground --deploy openvla-oft`.
[Fullscreen and Live mode](../code/apps/playground/README.md#fullscreen-and-live-mode)
provide task controls, hardware counters and object transforms during missions.
The [Success Criterion Builder](../code/apps/playground/README.md#success-criterion-builder)
evaluates conditions on the objects and fixtures currently in the scene.
Enable **Run settings → Record video** or pass `--video-fps 10` to
[record the main camera](../code/apps/playground/README.md#record-a-mission).
Each recorded mission is available under **Recordings** for playback and download.
**Ctrl+C** and the [Shut down button](../code/apps/playground/README.md#shut-down-playground)
save an unfinished mission and stop this session and its newly launched models.
Run `./ovlab playground stop` to close all local sessions and their models.
To choose the next implementation task, see [the delivery plan](#11-phases).

The [metric and report module separation](MODULE_ARCHITECTURE.md) has shipped.
The prototype uses those interfaces and keeps its drafts inside the app.
The separate confirmation requirement for each change in section 9 still applies.
No change to `code/packages/*`, a policy container or the plugin pins is required
for this prototype.

## 1. Goal

The Playground is an interactive 3D environment for exploratory work with VLA
policies. A researcher can:

1. compose a scene from generic primitives or ready-made assets;
2. place a robot selected from a library of available embodiments;
3. attach a policy. Only models whose plugins declare compatibility with the
   selected robot are offered;
4. write missions interactively, as natural-language instructions;
5. run each mission and record lightweight metrics;
6. choose whether the scene resets after each mission or keeps its state;
7. change the mission while it is running, if the model allows it;
8. watch the model's introspection output, its "inner dialogue", if the model
   exposes it.

A promising exploratory mission can be **promoted** to a reproducible OVLAB
experiment. This is the scientific bridge:
*interactive exploration → hypothesis → reproducible benchmark*.

## 2. Accepted direction

| Topic | Decision |
| --- | --- |
| Relation to evidence | Playground output is not canonical evaluation evidence. It is kept separate from classic reports. |
| Output location | Dedicated `playground` folders (section 7). The in-app HTML renderer moves to a lite report module in P3. |
| Metrics | Use the registered standard methods now. Introduce a separate lite module for streaming in P3. |
| Promotion | A future export to a regular experiment, followed by a fresh run (P5). |
| Simulator direction | Long term: an OVLAB-owned MuJoCo 3 runtime (variant B, section 4). It must be able to reproduce LIBERO environments and to compose arbitrary new ones. |
| Architecture | Not locked. Composition is driven by what OVLAB actually has registered, through interfaces and contracts. The core stays independent of any simulator, asset library, robot or model. |
| POC | OpenVLA-OFT fine-tuned on LIBERO, in the LIBERO-Goal scene. |
| Core changes | Only the individually reconfirmed items in section 9. |

## 3. Starting point: what OVLAB already provides

| Need | Existing support |
| --- | --- |
| Change the instruction mid-episode | `Instruction(source=USER, supersedes=...)` and trace `instruction_events` (`ovlab_core/contracts/instruction.py`, `trace.py`) |
| A model declares that it accepts instruction changes | `PolicyCapabilities.supports_dynamic_instructions`. Vanilla OpenVLA and OFT declare `True`; QuIC reads it from configuration. |
| Introspection | The in-process contracts have `ActionPrediction.raw_output`. RPC 2.0 carries the decoded action array and timing. It omits raw output. |
| Policy isolation | `RemotePolicyAdapter` over `ovlab-policy-rpc/2.0.0` with a local Unix socket or loopback TCP. Each `predict` request carries the current task instruction. |
| Robot ↔ model matching | `ActionSpec` and `ObservationRequirements` against `BenchmarkCapabilities` (`ovlab_core/compatibility.py`) |
| Episode metrics | The registered `metrics-standard` default selection yields ten episode results. Missing signals have explicit statuses. |
| Extension discovery | The common `ovlab.extensions/v1` catalog with typed providers |
| UI | `code/apps/playground-ui/` uses the static, offline approach of Workflow Studio. A local session serves the files and WebSocket on one port. |

As a result, the POC needs **no changes to policy containers, `ovlab-core` or
the SDKs**.

## 4. Simulator strategy

| Variant | Description | Strengths | Weaknesses |
| --- | --- | --- | --- |
| **A, current** | Registered LIBERO backend, robosuite 1.4.1 and MuJoCo 3.9.0. Start with the BDDL task, append vetted MJCF bodies and apply pose overrides. | Native controller, sensors and original BDDL predicates | Adding or removing bodies recompiles the scene. The draft bridge needs native implementation details. |
| **B** | **OVLAB-owned MuJoCo 3 runtime with `MjSpec` scene composition** | Live editing, arbitrary scenes, embodiments and assets, no dependency on the LIBERO stack | LIBERO parity must be built and proven |

**Decision for P1** — keep A as the reference and the interactive runtime.
The registered LIBERO revision already runs on MuJoCo 3. The distinction
between A and B is who owns scene composition, sensors and control. Before
switching to B, verify the following.

- physics and solver settings including contact parameters and integrator defaults;
- the `OSC_POSE` controller: reuse a MuJoCo 3 compatible robosuite version, or
  reimplement it against a reference;
- the 20 Hz control rate and the substep count;
- camera poses, intrinsics and resolution (agentview, eye-in-hand);
- lighting, textures and materials. VLA policies are most sensitive to these.

**Parity gate (required before B replaces A for any LIBERO-profile work):**

1. Replay LIBERO-Goal initial states and recorded demonstrations in B, and
   compare object and end-effector trajectories within a stated tolerance.
2. Run the same OFT checkpoint on LIBERO-Goal in A and in B with the same seeds
   and episode counts, and compare success rates with confidence intervals.
3. Compare policy camera images (pixel and feature statistics) at matched
   states.

The first `MjSpec` probe recompiles the native XML, reapplies fixed fixture
poses and transfers one settled state. It checks positions and a short physics
rollout with held controls. Independent control, camera images, demonstration
replay and paired success rates remain prerequisites for B.

## 5. Architecture and migration

### Current implementation

| Boundary | Code | Responsibility |
| --- | --- | --- |
| Composition | [benchctl command](../code/apps/benchctl/src/ovlab_benchctl/cli_commands/playground.py) | Resolve `plugin:benchmark:libero/libero` offline, verify the benchmark contract, select `module://metrics-standard/metric-set/default.yaml`, open the policy connection and own shutdown. Heavy imports stay local to the command. |
| Simulator | [draft protocol](../code/apps/playground/src/ovlab_playground/simulator.py) and [LIBERO adapter](../code/apps/playground/src/ovlab_playground/libero_goal.py) | Use the selected plugin's native OFT observation mapper, action validation and runtime. Isolate access to robosuite internals and the local asset list here until K4 and K5. |
| Session | [session](../code/apps/playground/src/ovlab_playground/session.py) and [mission](../code/apps/playground/src/ovlab_playground/mission.py) | Negotiate capabilities before recording, own one state machine and queue per episode, and keep snapshots and instruction history. |
| Output | [records](../code/apps/playground/src/ovlab_playground/records.py) | Write exploratory JSON, NPZ, optional video and escaped HTML directly under Playground roots. |
| Interaction | [server](../code/apps/playground/src/ovlab_playground/server.py) and [UI](../code/apps/playground-ui/) | Keep all simulator calls on the EGL owner thread and serve a single local operator. |

### Target composition

After K1–K7, the common catalog will expose simulator backends, asset libraries,
robots, policies, metric modules and report modules. A resolver will match
providers through contracts and remove the app's dependency on LIBERO details.

```text
┌──────────── playground-ui (browser, static, offline) ──────────────────────┐
│ viewport │ asset palette │ robot/model picker │ mission console │ metrics │ introspection │
└──────────────┬─────────────────────────────────────────────────────────────┘
               │ localhost WebSocket: JSON control + binary frames
┌──────────────▼──────────── playground session service ─────────────────────┐
│ SessionManager · ScenePlan · CompositionResolver (catalog → compatible set) │
│ MissionRunner (state machine) · LiteMetrics host · PlaygroundRecorder       │
│      │ simulator-provider contract        │ RemotePolicyAdapter (existing)  │
└──────┼────────────────────────────────────┼────────────────────────────────┘
       ▼                                    ▼ ovlab-policy-rpc
 simulator provider (A or B)          policy container (unchanged)
 assets · robots · workspaces         OpenVLA / OFT / QuIC / future
```

### 5.1 Composition resolver

Given the catalog, the resolver computes what can be combined, and why the rest
cannot:

- simulator providers → their workspaces, asset libraries and embodiments;
- an embodiment → its `ActionSpec`, controller and camera mounts;
- policies → their compatibility with the embodiment (action specification,
  required cameras, proprioception) and their interactive capabilities;
- lite metric providers → whether the signals they need are available from the
  selected simulator and policy.

The UI shows incompatible options greyed out with the reason, for example
"requires eye-in-hand camera" or "action spec 7D OSC_POSE ≠ 8D joint velocity".

### 5.2 Scene description (draft)

The following is a design sketch for a portable scene. Today's `scene.json`
describes the selected native workspace, fixtures and object poses using
XYZ and an XYZW quaternion. Restoration uses a session-owned NPZ. The browser
accepts catalog object names and numeric coordinates only. Portable YAML import
and compilation by multiple providers are future work.

```yaml
schema_version: ovlab.scene/v0-draft
workspace: libero://workspaces/kitchen_table
robot: { embodiment: libero/mounted-panda, controller: osc_pose }
objects:
  - { id: bowl_1, asset: libero://akita_black_bowl, pose: [0.05, -0.10, 0.90, 0, 0, 0, 1] }
  - { id: cube_1, primitive: box, size: [0.04, 0.04, 0.04], rgba: [1, 0, 0, 1], mass: 0.1 }
fixtures:
  - { id: cabinet, asset: libero://wooden_cabinet, pose: [...], joints: { top_drawer: 0.0 } }
goal:   # optional automatic success detection
  match: all
  conditions:
    - { object: cube_1, predicate: distance, target: bowl_1, cm: 10 }
    - { object: cube_1, predicate: touching, target: bowl_1, not: true }
```

Asset URIs are resolved through the asset libraries that providers register.
The `libero://` namespace is only an example.

### 5.3 Missions

```text
EDIT ──start──▶ RUNNING ⇄ PAUSED ──▶ FINISHED(success | failure | timeout | stopped)
  ▲                │ update_instruction (capability-dependent)                │
  └──── after_mission: reset_to_snapshot | keep_state | reset_robot_only ─────┘
```

- **Instruction change.** Each edit creates a local `Instruction(source=USER,
  supersedes=<previous>)`. RPC 2.0 requires benchmark authority for both
  `reset_episode` and `predict`. Playground defines a separate, namespaced
  benchmark task instruction with that text and records both IDs. Only the
  latest pending text reaches the next prediction. An unused edit keeps a
  null effective step. Flushing discards pending local actions only. Policies
  with dynamic instructions disabled reject edits at the session boundary.
- **Snapshots.** Simulator state is saved cheaply, which builds a tree of
  states (S0 → M1 → S1 → M2 …). Any snapshot can become a branch point. This
  allows a second wording or another connected model from the same state.
  The POC supports `reset_to_snapshot` and `keep_state`. Robot-only reset is
  a future option.
- **Success detection.** Use an operator verdict or build a rule tree from the
  current scene. Evaluate all branches after each control step, including
  during single stepping. Record the source and final readings before reset.
- **Editing.** Live mode allows pose changes in RUNNING and PAUSED. Each
  change invalidates pending and buffered actions and records the step,
  object and pose. Structural changes and snapshot operations require EDIT.

### 5.4 Introspection

- **Available now** — a heatmap of the decoded action chunk, latency and an
  estimate projected from the remaining OSC translations. The estimate omits
  contacts and controller dynamics. Extra channels such as token probabilities
  require a policy that exposes them and a bounded transport under K2–K3.
- **True textual reasoning:** models with explicit reasoning. Embodied
  Chain-of-Thought (ECoT) is the natural candidate: it is built on OpenVLA and
  emits a plan, subtask, movement and bounding boxes. It would be added as a
  separate policy plugin.
- **Attention maps** are optional, opt-in and costly.

The proposed contract declares channels as `{id, kind: text | token_dist | scalar
| image | trajectory}`. The UI renders channels generically by kind.

### 5.5 Lite metrics module

The POC shows steps, elapsed wall time and inference p50/p95. At mission end
`MetricEvaluator` runs the registered episode methods on an in-memory trace.
Custom conditions and operator verdicts are recorded separately from
`benchmark.task_success`. Stopping an unjudged mission leaves it unscored.

A future module (working name `modules/metrics-lite`) would reuse
the method definitions of `metrics-standard` on the in-memory trace, so no
second methodology is introduced for the same quantity.

- **Live (HUD):** step and time, inference latency p50/p95, control frequency,
  collision count, gripper flicker, no-op rate, end-effector path length.
- **At mission end:** success and its source, length, time to first motion,
  action smoothness (jerk), number of instruction changes, and response latency
  after an instruction change (steps until the motion direction changes).

### 5.6 Lite reports module

The app renders a single HTML report per mission. The target report module
(working name `modules/reports-lite`) will add session summaries and comparisons.
The intended contents include

- metrics cards;
- the instruction timeline;
- introspection excerpts;
- an optional MP4 recording of the main camera;
- comparisons of missions branched from the same snapshot.

It reads only Playground records and writes only to the Playground export
folder (section 7).

## 6. Promotion to an experiment (planned)

The user selects a mission and a snapshot and chooses *Promote*. OVLAB then
exports:

1. the frozen scene document and initial state as a task definition provided by
   the simulator provider;
2. an experiment YAML with the policy profile, checkpoint identity, instruction
   (and instruction schedule, if it changed mid-mission), episode limit, seeds
   and metric selection;
3. a back-reference to the originating Playground session.

The experiment then runs through the regular `ovlab run` pipeline with full
canonical evidence and standard reports. Promotion never converts a Playground
record into canonical evidence.

## 7. Storage layout in the prototype

```text
<ovlab-data>/
├── runs/playground/<session-id>/
│   ├── session.json                  # composition: providers, versions, checkpoint identity
│   ├── snapshots/<snapshot-id>.npz
│   └── missions/<mission-id>/
│       ├── mission.json              # snapshot IDs, instruction_events, scene_edits and metrics
│       ├── scene.json
│       ├── instructions.jsonl
│       ├── trace_lite.npz
│       ├── introspection.jsonl
│       ├── metrics.json
│       ├── video.mp4                 # optional main camera at 5, 10 or 20 fps
│       └── checksums.json
└── exports/playground/<session-id>/
    ├── <mission-id>.html
    └── <mission-id>.mp4              # optional, adjacent to HTML
```

Records are checksummed but not sealed as canonical evidence. They carry no
scientific identity hash and are never read by the classic report and export
pipeline.

## 8. Local session protocol

The service chooses a free loopback port by default. On WSL it checks the
`X-OVLAB-Playground` session header from Windows when `curl.exe` is available,
since a Windows service can occupy the same port independently.
The service binds to `127.0.0.1`, checks the literal Host and same Origin at
`/session` and admits one controlling tab. Disconnecting pauses a running
mission. Each JSON command has a `type` and a maximum size of 8 KiB.

| Command | Fields |
| --- | --- |
| `robot.select`, `robot.jog` | Choose an available arm by `name`, or jog an `axis` (0, 1, 2, 6) with `direction` −1 or 1. Both require EDIT. |
| `model.select`, `model.connect` | Select a local mode or connected model by `id`, or attach a running loopback service by `port` and optional catalog `project` in EDIT. |
| `model.discover`, `model.attach` | Refresh healthy managed loopback deployments in `state.services`, then attach by deployment `id` in EDIT. The server verifies the container and pairs the port. |
| `model.catalog`, `model.launch` | List plugin defaults and local deployment YAML files. Start a listed `target` with `quantization`, `build` and `download` on Mounted Panda in EDIT. Omit `port` for automatic selection. Both launch and attach report configuration, creation or reuse, then connection. |
| `resources.watch` | Set boolean `enabled` to subscribe to periodic `resources` messages with CPU, GPU and VRAM readings and their measurement scopes. |
| `live.set` | Set boolean `enabled` to allow `pick`, `scene.preview` and `scene.update` during a mission. Include the current `mission_id` on these three commands when RUNNING or PAUSED. |
| `engine.speed` | `speed` is one of the strings `1`, `2`, `max`. The control timestep remains fixed. |
| `video.configure` | Set integer `fps` to 5, 10 or 20 in EDIT. Use 0 to disable recording. |
| `scene.add`, `scene.update`, `scene.remove` | Add with `asset`, update or remove by `id`. Add and update take `x,y` in metres or normalized viewport `u,v`. Optional `z` sets joint height. Omitting it places the object on the table. Use `axis` (x, y, z) and `degrees` for relative world rotation. Add and remove require EDIT. |
| `scene.preview` | Preview a `scene.update`. The server returns a temporary viewport JPEG (first byte 3) and a `preview` message with the projected object's world center, or an error. The preview creates no snapshot. |
| `camera.orbit`, `pick` | Camera `azimuth,elevation,distance` or object selection by normalized `x,y` or `id` in EDIT or Live mode. A null ID clears the selection. |
| `goal.preview`, `goal.set` | In EDIT, preview a `goal` with a `revision` echoed in the response or apply the goal for subsequent missions. Set `goal` to null for an operator verdict. |
| `mission.start`, `mission.update_instruction` | Start with `text` and optional `max_steps`. An explicit `goal` replaces the current rules. Update with `text` and optional boolean `flush`. |
| `mission.pause`, `mission.resume`, `mission.step`, `mission.stop` | No fields. Single stepping requires PAUSED. |
| `session.shutdown` | Pass the current `state.session` as `session` from the controlling tab. The server sends `session.stopping` and closes with code 1000 and reason `Playground stopped` after cleanup. |
| `mission.verdict`, `session.set` | Boolean `success` in operator mode or the `after_mission` reset mode |
| `snapshot.save`, `snapshot.restore` | Save the current scene or restore a known session `id` |

Use IDs from `state.goal_options`. The current `goal` and its measured
`goal_status` travel with the session. A group has `match` set to `all` or
`any` and an array of `conditions`. A condition specifies `object`, `predicate`
and optional boolean `not`. The predicates `on`, `inside`, `touching` and
`distance` take a `target`. The predicates `distance` and `lifted` take `cm`.
Use `open` with a drawer ID. The following goal requires two added shapes
to be less than 10 cm apart without touching.

```json
{"type":"goal.set","goal":{"match":"all","conditions":[
  {"object":"box_1","predicate":"distance","target":"sphere_1","cm":10},
  {"object":"box_1","predicate":"touching","target":"sphere_1","not":true}
]}}
```

Each refresh sends a JSON `state` including the scene, policy, last prediction,
projected trajectory, counters and last report link. In EDIT or Live mode, `view` includes
the camera basis and centers of mass for the [transform controls](../code/apps/playground/README.md#move-and-rotate-objects).
A redraw includes a
binary JPEG for the viewport (first byte 0). The agent view (1) and wrist
view (2) follow on first connection and when new sensor samples arrive.
Policy views refresh at prediction time. Invalid commands return `error`.

## 9. Deferred core and SDK changes (exact scope)

**The module separation prerequisite is met. Each item still requires separate
confirmation before implementation.** The guiding rule is to keep
`ovlab-core` changes minimal and to put new contracts in SDKs, or in a new peer
SDK, wherever possible.

| ID | Package | Change | Why it cannot live in a plugin or module |
| --- | --- | --- | --- |
| K1 | `ovlab-core` contracts | `EmbodimentSpec`: embodiment id/version, controller, action-spec reference, camera mounts (name, role, intrinsics). Optional field on `BenchmarkCapabilities`. Policies declare the embodiments they support. | Robot ↔ model compatibility is core-owned (`compatibility.py`) and must be neutral across simulators. |
| K2 | `ovlab-core` contracts + `ovlab-remote-policy` | `InteractiveCapabilities`: `instruction_update ∈ {episode_only, chunk_boundary, per_step}`, `interrupt_chunk: bool`, `introspection_channels`. Negotiated alongside `PolicyCapabilities`. Backward-compatible protocol minor version (`2.1.0`); when absent, it is derived from `supports_dynamic_instructions`. | Crosses the policy RPC boundary; the runner and UI must not read plugin internals. |
| K3 | `ovlab-core` contracts + `ovlab-remote-policy` | `IntrospectionRecord` (channel id, step id, kind, bounded payload) as a typed layer over `raw_output`, with wire size limits. | Same boundary as K2; must stay least-privileged and bounded. |
| K4 | New peer SDK (working name `ovlab-sandbox-sdk`) | Simulator-provider contract: list workspaces, asset libraries and embodiments; compile the scene; create a session; step; get/set state; render a free camera; pick; evaluate goal predicates. Includes the `ovlab.scene/v1` schema. | Shared by every simulator provider and by the Playground app. A separate SDK keeps `ovlab-core` and `ovlab-benchmarks` unchanged. |
| K5 | Extension catalog (`ovlab.extension/v1`) | A new provider kind `sandbox`, plus asset-library and embodiment providers. Validation is dispatched to K4. | Discovery is common-catalog-owned; there must be no second registry. |
| K6 | `ovlab-metric-sdk` | `StreamingEpisodeMetric` (`update(step)`, `finalize()`) and a descriptor flag that marks support for streaming. | Lite metrics must stay replaceable modules under the same SDK authority. |
| K7 | `ovlab-report-sdk` | Run category `playground` and a read-only input view for `ovlab.playground-mission/v1` records. | The report SDK owns which categories and schemas a report can consume. |
| K8 | `ovlab_core/storage` | `runs/playground/` and `exports/playground/` in the managed layout, with permissions. | The managed data layout is core-owned. |
| K9 | `ovlab-benchctl` resolver | Accept a task defined by a sandbox provider (scene + initial state) for promoted experiments. | The experiment schema and resolver live in the composition root. |

Explicitly **not** core: simulator runtimes, scene compilers, asset libraries,
robot models, the session service, the UI, lite metric algorithms, lite report
rendering and introspection rendering. These live in apps, plugins and modules.

Explicitly **unchanged**: `Instruction`, `InstructionSource`,
`instruction_events`, the `PolicyAdapter` lifecycle, and the existing policy
containers.

## 10. Prototype and acceptance

The native scene starts at `put_the_bowl_on_the_plate` with ten settling
steps. The mounted Panda uses seven-dimensional `OSC_POSE` at 20 Hz of
simulation time. The `native_oft` profile supplies two 256 × 256 RGB views
and eight proprioceptive values. The ten LIBERO assets and three primitives
(box, cylinder, sphere) share the table with the original objects. Adding or
removing a body transfers joint positions and velocities by name. Moving an
object only updates its pose. Success conditions can refer to any compatible
objects, including newly added instances and individual fixture regions.

### Acceptance scenario

1. Open the printed local URL and wait for the LIBERO-Goal scene.
2. Add a bowl and a plate, then move the plate. In **Success criterion → Build**,
   select the added bowl, **On** and the added plate. Apply the criteria.
3. Start "put the bowl on the plate". Check that the robot moves and the
   live view, checklist and chunk overlay update.
4. Change the instruction to "open the top drawer of the cabinet". Check
   which prediction receives the new text. Physical success on the new goal
   needs an independent verdict. Changing the instruction preserves the
   selected scoring predicate.
5. After the mission, inspect **Final conditions** and the metrics card.
   The record appears under `runs/playground/`, with a Lite report under
   `exports/playground/`.
6. With `keep_state`, the next mission continues from the final state. With
   `reset_to_snapshot`, the scene returns to the snapshot. Start another
   mission and confirm that the same running model remains selected.

### Local checks on 2026-12-18

The model-free editor ran 140 native control steps in 2.69 s with Speed set
to Max and video disabled, about 52 steps/s. A repeat took 2.7 s. Scripted
playback with video delivered 18.97 viewport frames/s in a separate run.
In Max mode the display can skip intermediate frames. Physics and the
controller still integrate every step. A separate serial worker handles policy
predictions. A pause during OFT inference was acknowledged in 70 ms in one
browser test. Replacing the instruction before the first prediction completed
applied the revised task at step zero. No superseded action was applied.

One Chromium session used WSL2, an RTX 4090, EGL on the host, a local
OpenVLA-OFT container over AF_UNIX and video enabled. It used the default
seed and state 0. The operator stopped the mission after 41 steps and six
predictions. These are local observations of responsiveness. They establish
neither a minimum speed across machines nor a policy success rate.

| Criterion | Observation |
| --- | --- |
| At least 10 viewport frames/s | 13.75 JPEG frames/s received over WebSocket during a resumed interval of at least 24 frames. |
| Under 5 s per scene addition | Bowl 2.84 s and plate 3.35 s from clicking Add to scene refresh. |
| Change within an eight-action chunk or immediately on flush | A separate OFT mission requested a change at step 3 and applied it at 8. Flush applied at 11 when requested at 11. The browser reconnect test also flushed at step 6. |
| Recorded mission and separate lite report | Checked the instruction timeline, ten episode results, per-file SHA-256 digests, snapshot digests, HTML and MP4. |
| Initial B feasibility | Recompiled the same scene with `MjSpec`. Maximum absolute differences were zero for initial body and camera positions and for joint positions after 25 physics substeps with held controls. |

Use the [CPU tests](../code/tests/unit/playground/test_session.py),
[native probe](../code/tests/manual/playground_native.py) and
[browser scenario](../code/tests/manual/playground_browser.py) as described in
the [verification guide](../code/apps/playground/README.md#verification).

### OFT checkpoint dependency

The [registry](../plugins/registry.json) selects the independent LIBERO plugin
at `23c0665` and OFT at `279cba1`. The latter verifies a specific LIBERO-10
repository and method. The runtime also selects the step-150000 action head
and proprioception projector and the service expects `libero_10_no_noops`
normalization. A Goal profile alone cannot switch these. The UI displays the
negotiated checkpoint and marks this combination as a cross-suite probe.

For dedicated Goal support, update the standalone OFT project to bind a
verified checkpoint revision and hashes, auxiliary files, normalization key,
adaptation suite and service identity as one selection. Test both profiles
against the RPC handshake and a native prediction. Then update the OVLAB pin
and run paired Goal trials on unedited scenes. Keep the existing LIBERO-10
default available and separately identified.

## 11. Phases

| Order | Work and current state | Completion check |
| --- | --- | --- |
| P0 · feasibility | EGL and shared-GPU test complete. Initial `MjSpec` transfer checked. Keep A while developing B independently. | Require all three comparisons in section 4 before replacing A. |
| P1 · interactive loop | Local prototype delivered on A. The OFT-Goal dependency in section 10 is the next model task. | Repeat the browser scenario with verified Goal weights and keep instruction delivery and task success as separate observations. |
| P2 · scene editor | In-session branches, asset palette, transform previews, overlap rejection and editable criteria are available. Next add a settling check, cross-session import and a tree view. | Round-trip a scene, reject unknown assets, restore failed placements and branch twice without changing the parent. |
| P3a · providers | Reconfirm K1, K4 and K5, extract the provider protocol, publish a versioned scene schema and move A behind a catalog entry. | Discover a second test provider without editing the UI. Reject incompatible robot, controller and sensor combinations with explicit reasons. |
| P3b · RPC | Reconfirm K2 and K3. Negotiate update modes and bounded introspection channels. | Exercise 2.0 fallback and the new handshake, reject oversized payloads and keep undeclared channels disabled. |
| P3c · modules | Reconfirm K6–K8 and extract `metrics-lite` and `reports-lite` using the existing module catalog and managed layout. | Compare streamed and batch results for shared methods. Verify classic reports cannot consume exploratory records. |
| P4 · robots and models | The local editor already switches three arms and connected models. After P3, replace the Panda restriction with a negotiated embodiment matrix, add OpenVLA channels and an optional ECoT plugin. | Offer only compatible selections and explain excluded ones before a mission starts. |
| P5 · promotion | After P2 and P3, reconfirm K9. Export a frozen sandbox task, a workflow and an origin reference. Compare branches in lite reports. | Plan and execute the exported workflow through `ovlab run`. Only the fresh run creates canonical evidence. |
| P6 · extensions | After P2–P5, evaluate a client-side three.js viewport, paused perturbations, keyboard/SpaceMouse takeover and LIBERO-compatible demonstration export. | Validate playback and dataset ingestion with explicit takeover provenance. |

## 12. Risks

| # | Risk | Mitigation |
| --- | --- | --- |
| R1 | **Domain shift.** LIBERO-fine-tuned policies, OFT included, often fail in new layouts and with primitives. | The POC uses the LIBERO-Goal scene. Out-of-distribution scenes are framed as generalization probes, not failures. |
| R2 | **LIBERO parity in B.** Differences in physics/solver, controller, control rate, cameras and rendering cause visual and dynamic shift. | Parity gate (section 4) before B is used for LIBERO-profile work; A is kept as the reference. |
| R3 | **Dynamic composition.** Discovering and matching what OVLAB really has (simulators, assets, robots, models, metrics) through contracts is the hardest part. | Architecture not locked; the composition resolver is driven by the catalog; draft interfaces are validated in the POC before K1–K9. |
| R4 | **Rebuild cost in A.** Body additions and removals rebuild the environment. | Restrict edits to EDIT, transfer state by joint name, reuse sensor callbacks and allocate the viewport at compilation. |
| R5 | **Rendering.** EGL under WSL2/Docker; render contexts tied to the simulation thread; viewport and policy cameras competing for GPU time. | P0 spike; server-side rendering at bounded resolution and fps; three.js client viewport later. |
| R6 | **Stateful and chunked policies.** The meaning of a mid-mission instruction change (finish the chunk or flush it; does internal history need a reset?). | Declared per model (K2); the UI exposes only what the model declares. |
| R7 | **Reproducibility principles.** Exploratory runs could blur the line with evidence. | Separate `playground` storage, lite reports only, no scientific identity, explicit promotion. |
| R8 | **Success detection** for free-form missions. | Goal predicates, operator verdict, later a VLM judge; every result records its success source. |
| R9 | **Core coupling.** The app depends on native simulator details. | Keep these in the draft adapter until the provider contract is approved and tested. |
| R10 | **Latency.** A 7B policy and simulator rendering share one GPU, and responsiveness suffers. | OFT chunking; real-time pacing optional ("as fast as the policy"); latency shown live. |
| R11 | **Security.** The interactive service accepts commands. | Binds to localhost only; no remote access without an explicit, separate design. |
| R12 | **Checkpoint availability.** The OFT plugin is specialized for LIBERO-10. | Display the actual checkpoint, label cross-suite use and follow the standalone plugin work in section 10. |

## 13. Open questions

- Which trajectory, camera and paired success tolerances qualify variant B?
- Where the scene contract lives: a new peer SDK (preferred) or an existing one.
- Whether the lite metrics module reuses `metrics-standard` implementations
  directly, or only their method definitions.
- How a VLM judge would be qualified and identified, if it is adopted.
- When ECoT enters the plan; it is the strongest demonstration of introspection.
