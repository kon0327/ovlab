# OVLAB Playground: interactive sandbox plan

Status: **design accepted in principle; nothing implemented.** The architecture
is deliberately not locked. Baseline: `6fcc59107902631404d2b5069528c6434a03d168`,
2026-11-26.

Core and SDK changes are deferred until the metric/report module separation in
[MODULE_ARCHITECTURE.md](MODULE_ARCHITECTURE.md) is complete. Section 9 lists
the required changes precisely. Until then, Playground work must not modify
`code/packages/*`.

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

## 2. Accepted decisions

| Topic | Decision |
| --- | --- |
| Relation to evidence | Playground output is not canonical evaluation evidence. It is kept separate from classic reports. |
| Output location | Dedicated `playground` folders (section 7). Only lite reports are produced, by a new lite report module. |
| Metrics | A new lite metrics module, separate from `metrics-standard`. |
| Promotion | Supported: an exploratory mission can be exported to a regular experiment. |
| Simulator direction | Long term: an OVLAB-owned MuJoCo 3 runtime (variant B, section 4). It must be able to reproduce LIBERO environments and to compose arbitrary new ones. |
| Architecture | Not locked. Composition is driven by what OVLAB actually has registered, through interfaces and contracts. The core stays independent of any simulator, asset library, robot or model. |
| POC | OpenVLA-OFT fine-tuned on LIBERO, in the LIBERO-Goal scene. |
| Core changes | Only after the current modularization is finished, and only from the list in section 9. |

## 3. Starting point: what OVLAB already provides

| Need | Existing support |
| --- | --- |
| Change the instruction mid-episode | `Instruction(source=USER, supersedes=...)` and trace `instruction_events` (`ovlab_core/contracts/instruction.py`, `trace.py`) |
| A model declares that it accepts instruction changes | `PolicyCapabilities.supports_dynamic_instructions`. Vanilla OpenVLA and OFT declare `True`; QuIC reads it from configuration. |
| Introspection | `PolicyCapabilities.exposes_raw_policy_output` and `ActionPrediction.raw_output`. Vanilla and OFT already populate `raw_output` when it is enabled. |
| Policy isolation | Policy containers over `ovlab-policy-rpc/2.0.0` (AF_UNIX). Each `predict` request carries the current instruction. |
| Robot ↔ model matching | `ActionSpec` and `ObservationRequirements` against `BenchmarkCapabilities` (`ovlab_core/compatibility.py`) |
| Episode metrics | `metrics-standard`: 13 metrics, including success, latency, gripper flicker, collision and no-op rate |
| Extension discovery | The common `ovlab.extensions/v1` catalog with typed providers |
| UI precedent | `code/apps/workflow-builder` (static, offline, no build step). `code/apps/playground-ui/` is an empty placeholder. |

As a result, the POC needs **no changes to policy containers, `ovlab-core` or
the SDKs**.

## 4. Simulator strategy

| Variant | Description | Strengths | Weaknesses |
| --- | --- | --- | --- |
| A | LIBERO/robosuite. The scene is compiled to BDDL. | Exact LIBERO distribution and assets, BDDL goal predicates | Pinned old MuJoCo without `MjSpec`: every edit rebuilds the environment (~2–5 s). Composition is limited to what LIBERO can express. |
| **B** | **OVLAB-owned MuJoCo 3 runtime with `MjSpec` scene composition** | Live editing, arbitrary scenes, embodiments and assets, no dependency on the LIBERO stack | LIBERO parity must be built and proven |

**Direction: B.** LIBERO assets are MJCF and meshes on top of robosuite, which
MuJoCo 3 can load. Parity still has to be engineered for:

- MuJoCo 2.3 → 3.x changes in physics and the solver (contact parameters,
  integrator defaults);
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

Variant A remains a reference backend, and it is a possible POC backend if B is
not ready. Both sit behind the same simulator-provider contract, so the UI →
mission → policy → metrics loop does not depend on the choice.

## 5. Architecture (provisional)

The hard part is not one simulator. It is **assembling the environment
dynamically from what OVLAB actually has available**: registered simulator
backends, asset libraries, robots, policies, metric modules and report modules.
Every one of these is a provider discovered through the common catalog and
matched through contracts. The Playground application composes them; it never
imports a concrete implementation.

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

The scene is a portable, simulator-neutral document. Each provider compiles it
into its native form (`MjSpec` in B, BDDL plus a pose override in A).

```yaml
schema_version: ovlab.scene/v0-draft
workspace: libero://workspaces/kitchen_table
robot: { embodiment: libero/mounted-panda, controller: osc_pose }
objects:
  - { id: bowl_1, asset: libero://akita_black_bowl, pose: [0.05, -0.10, 0.90, 0, 0, 0, 1] }
  - { id: cube_1, primitive: box, size: [0.04, 0.04, 0.04], rgba: [1, 0, 0, 1], mass: 0.1 }
fixtures:
  - { id: cabinet, asset: libero://wooden_cabinet, pose: [...], joints: { top_drawer: 0.0 } }
goals:   # optional; enables automatic success detection
  - { predicate: on, args: [bowl_1, plate_1] }
```

Asset URIs are resolved through the asset libraries that providers register.
The `libero://` namespace is only an example.

### 5.3 Missions

```text
EDIT ──start──▶ RUNNING ⇄ PAUSED ──▶ FINISHED(success | failure | timeout | stopped)
  ▲                │ update_instruction (capability-dependent)                │
  └──── after_mission: reset_to_snapshot | keep_state | reset_robot_only ─────┘
```

- **Instruction change.** The new `Instruction(source=USER, supersedes=<previous>)`
  is sent with the next `predict`. For action-chunk policies the declared mode
  applies: finish the current chunk, or flush the queued actions. Every change
  is recorded in `instruction_events`.
- **Snapshots.** Simulator state is saved cheaply, which builds a tree of
  states (S0 → M1 → S1 → M2 …). Any snapshot can become a branch point. This
  allows A/B comparison: the same state with a different model or a different
  instruction wording.
- **Success detection** for free-form missions comes from one of: goal
  predicates (the UI suggests them from scene objects), an operator verdict
  (✓/✗), or later a VLM judge. Every success result records its source.
- **Editing.** Scene edits happen in EDIT. Editing while PAUSED (perturbation
  experiments) is a later feature.

### 5.4 Introspection

- **OpenVLA / OFT today:** action tokens, per-dimension probabilities and
  entropy, decoded bins and the predicted chunk. The chunk can be drawn as a
  future end-effector trajectory in the viewport.
- **True textual reasoning:** models with explicit reasoning. Embodied
  Chain-of-Thought (ECoT) is the natural candidate: it is built on OpenVLA and
  emits a plan, subtask, movement and bounding boxes. It would be added as a
  separate policy plugin.
- **Attention maps** are optional, opt-in and costly.

Models declare introspection channels as `{id, kind: text | token_dist | scalar
| image | trajectory}`. The UI renders channels generically by kind.

### 5.5 Lite metrics module

A new module (working name `modules/metrics-lite`). Where possible it reuses
the method definitions of `metrics-standard` on the in-memory trace, so no
second methodology is introduced for the same quantity.

- **Live (HUD):** step and time, inference latency p50/p95, control frequency,
  collision count, gripper flicker, no-op rate, end-effector path length.
- **At mission end:** success and its source, length, time to first motion,
  action smoothness (jerk), number of instruction changes, and response latency
  after an instruction change (steps until the motion direction changes).

### 5.6 Lite reports module

A new report module (working name `modules/reports-lite`). It renders
per-mission and per-session summaries:

- metrics cards;
- the instruction timeline;
- introspection excerpts;
- a low-fps video;
- comparisons of missions branched from the same snapshot.

It reads only Playground records and writes only to the Playground export
folder (section 7).

## 6. Promotion to an experiment

The user selects a mission and a snapshot and chooses *Promote*. OVLAB then
exports:

1. the frozen scene document and initial state as a task definition provided by
   the simulator provider;
2. an experiment YAML with the policy profile, checkpoint identity, instruction
   (and instruction schedule, if it changed mid-mission), episode limit, seeds
   and metric selection;
3. a back-reference to the originating Playground session.

The experiment then runs through the regular `ovlab evaluate` pipeline with full
canonical evidence and standard reports. Promotion never converts a Playground
record into canonical evidence.

## 7. Storage layout (provisional)

```text
<ovlab-data>/
├── runs/playground/<session-id>/
│   ├── session.json                  # composition: providers, versions, checkpoint identity
│   ├── snapshots/<snapshot-id>.npz
│   └── missions/<mission-id>/
│       ├── scene.json
│       ├── instructions.jsonl
│       ├── trace_lite.npz
│       ├── introspection.jsonl
│       ├── metrics.json
│       ├── video.mp4                 # reduced fps
│       └── checksums.json
└── exports/playground/<session-id>/  # lite reports only
```

Records are checksummed but not sealed as canonical evidence. They carry no
scientific identity hash and are never read by the classic report and export
pipeline.

## 8. Session protocol (draft)

Client → server: `scene.add | update | remove | apply`, `camera.orbit`,
`pick{x, y}`, `mission.start{text, max_steps, goals?}`,
`mission.update_instruction{text}`, `mission.pause | resume | step | stop`,
`mission.verdict{success}`, `session.set{after_mission}`,
`snapshot.save | restore`.

Server → client: `frame` (binary JPEG per camera), `state`,
`prediction{actions, introspection}`, `metrics.live`,
`mission.finished{metrics}`, `error`.

The service binds to localhost only.

## 9. Deferred core and SDK changes (exact scope)

**None of these are made before the module separation is complete.** Each item
is to be confirmed again before implementation. The guiding rule is to keep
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

## 10. POC

**Goal:** demonstrate the full loop: edit the scene → write a mission → run the
policy with a live view → change the mission while it runs → collect lite
metrics → reset or keep the state.

**Scope:**

- Policy: OpenVLA-OFT fine-tuned on LIBERO, using the existing OFT container.
  OFT declares 8-step chunks, `supports_dynamic_instructions=True`, two images
  (agentview + eye-in-hand) and proprioception. The default profile points at
  the libero-10 checkpoint, so a **LIBERO-Goal (or combined) checkpoint entry
  must be added to the OFT plugin registry**. This is plugin configuration, not
  a core change.
- Scene: LIBERO-Goal workspace with its fixtures, about 10 LIBERO objects and 3
  primitives (box, cylinder, sphere).
- Robot: mounted Panda, `OSC_POSE`.
- Viewport: rendered on the server. A free MuJoCo camera is streamed as JPEG,
  the mouse orbits the camera, and clicking picks an object through MuJoCo
  selection. Objects are dragged in the table plane. The policy camera views
  are always shown next to the viewport.
- Instruction change: applied at the chunk boundary. Flushing the queue is an
  option in the UI.
- Introspection: the OFT `raw_output` (predicted chunk; chunk trajectory
  overlay).
- Lite metrics: existing episode metrics are computed at mission end, plus
  three live counters.
- Lite report: a minimal per-mission HTML summary in `exports/playground/`.

**Freeze compliance:** the POC is a self-contained app, for example
`code/apps/playground/` plus `code/apps/playground-ui/`. Its provisional
simulator, scene and metric interfaces live inside the app and are marked as
drafts. After the module separation is complete, they become the input to
K1–K9. The POC changes no `code/packages/*` package and no policy container.

**Backend:** decided at POC start. B is preferred if the parity spike
(section 4) is promising; otherwise A, behind the same draft provider
interface.

**Acceptance scenario:**

1. Open the UI; the LIBERO-Goal scene loads.
2. Add a bowl and a plate, then move the plate.
3. Mission "put the bowl on the plate": the robot moves, and the live view and
   the chunk overlay update.
4. Mid-mission, change the instruction to "open the top drawer of the
   cabinet": the robot switches task at the next chunk boundary.
5. After the mission, a metrics card is shown and the record is written under
   `runs/playground/`, with a lite report under `exports/playground/`.
6. With `keep_state`, the next mission continues from the final state; with
   `reset_to_snapshot`, the scene returns to the snapshot.

**Measurable criteria:**

- viewport at 10 fps or more;
- scene apply/rebuild under 5 s;
- an instruction change takes effect within one chunk (8 steps), or
  immediately with flush;
- the record contains lite metrics, `instruction_events` and checksums.

## 11. Phases

| Phase | Content | Depends on |
| --- | --- | --- |
| P0: spikes | B parity spike (LIBERO-Goal workspace in MuJoCo 3, replay initial states, OFT success A vs B on a small sample); EGL rendering under WSL2/Docker; latency budget for OFT plus rendering on one GPU | Nothing; kept outside `code/packages` |
| P1: POC | Section 10 | P0 |
| P2: scene editor | Asset library browser, placement gizmo, collision check with a short settle, save/load, goal predicate editor, snapshot tree | P1 |
| P3: contracts | Implement K1–K9 after re-confirmation; move the POC draft interfaces onto them; `metrics-lite` and `reports-lite` as proper modules | Module separation complete |
| P4: robots and models | Embodiment library (additional robosuite arms as zero-shot cross-embodiment cases), compatibility matrix in the UI, introspection channels for OpenVLA, ECoT plugin | P3 |
| P5: promotion | Promote → experiment (K9); same-snapshot A/B comparisons in lite reports | P3 |
| P6: extensions | Client-side three.js viewport, perturbation while paused, teleoperation takeover (keyboard/SpaceMouse) recording demonstrations in a LIBERO-compatible dataset format for training | P2–P5 |

## 12. Risks

| # | Risk | Mitigation |
| --- | --- | --- |
| R1 | **Domain shift.** LIBERO-fine-tuned policies, OFT included, often fail in new layouts and with primitives. | The POC uses the LIBERO-Goal scene. Out-of-distribution scenes are framed as generalization probes, not failures. |
| R2 | **LIBERO parity in B.** Differences in physics/solver, controller, control rate, cameras and rendering cause visual and dynamic shift. | Parity gate (section 4) before B is used for LIBERO-profile work; A is kept as the reference. |
| R3 | **Dynamic composition.** Discovering and matching what OVLAB really has (simulators, assets, robots, models, metrics) through contracts is the hardest part. | Architecture not locked; the composition resolver is driven by the catalog; draft interfaces are validated in the POC before K1–K9. |
| R4 | **Rebuild cost in A.** Every edit rebuilds the environment. | Edits only in EDIT mode; state carried over by body-name mapping; B removes this limit. |
| R5 | **Rendering.** EGL under WSL2/Docker; render contexts tied to the simulation thread; viewport and policy cameras competing for GPU time. | P0 spike; server-side rendering at bounded resolution and fps; three.js client viewport later. |
| R6 | **Stateful and chunked policies.** The meaning of a mid-mission instruction change (finish the chunk or flush it; does internal history need a reset?). | Declared per model (K2); the UI exposes only what the model declares. |
| R7 | **Reproducibility principles.** Exploratory runs could blur the line with evidence. | Separate `playground` storage, lite reports only, no scientific identity, explicit promotion. |
| R8 | **Success detection** for free-form missions. | Goal predicates, operator verdict, later a VLM judge; every result records its success source. |
| R9 | **Core coupling** during the ongoing modularization. | Freeze until it is complete; exact change list (section 9); the POC is self-contained. |
| R10 | **Latency.** A 7B policy and simulator rendering share one GPU, and responsiveness suffers. | OFT chunking; real-time pacing optional ("as fast as the policy"); latency shown live. |
| R11 | **Security.** The interactive service accepts commands. | Binds to localhost only; no remote access without an explicit, separate design. |
| R12 | **Checkpoint availability.** The OFT default profile targets libero-10, not LIBERO-Goal. | Add a LIBERO-Goal or combined checkpoint entry to the OFT plugin registry before the POC. |

## 13. Open questions

- The POC backend (A or B) depends on the P0 parity spike.
- Where the scene contract lives: a new peer SDK (preferred) or an existing one.
- Whether the lite metrics module reuses `metrics-standard` implementations
  directly, or only their method definitions.
- How a VLM judge would be qualified and identified, if it is adopted.
- When ECoT enters the plan; it is the strongest demonstration of introspection.
