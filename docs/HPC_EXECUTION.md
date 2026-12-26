# HPC execution: Karolina and Leonardo Booster

The model, benchmark and module selection can stay the same. A container engine
is only one part of HPC execution: a site profile must also describe the Slurm
allocation, runtime features, GPU visibility, storage and endpoint placement.
The current implementation launches Docker/Apptainer jobs, including inside an
existing Slurm allocation. A shared checkout also supports bounded Slurm chains.

## Bounded Slurm chains

Run from the shared checkout on a submission host. The compute nodes must
see the same absolute paths for OVLAB, Python, data, runs, exports, plugins
and the prepared execution artifacts. Use a filesystem with cross-node file
locks and atomic rename. Rebuild training and benchmark images with the
matching worker code before qualification. The adapter assumes a single node
per segment and permission to run `sbatch` and `scancel` on compute nodes.

```bash
./ovlab slurm submit configs/workflows/my-workflow.yaml \
  --account "$ACCOUNT" --partition "$PARTITION" --time 04:00:00 \
  --gpus 2 --cpus-per-task 16 --max-segments 4 --warning-seconds 600 \
  --gpu-pool 0,1 --dry-run --json

./ovlab slurm submit --resume EXPERIMENT_ID \
  --account "$ACCOUNT" --partition "$PARTITION" --time 04:00:00 \
  --gpus 2 --cpus-per-task 16 --max-segments 2 --dry-run --json
```

Review the resolved submission, then remove `--dry-run` to submit. Set
`--qos` when required by the site. GPU work inside a Slurm allocation requires
the Apptainer binding. Indices in `--gpu-pool` refer to positions in the
current `CUDA_VISIBLE_DEVICES`. Before calling `sbatch`, the scheduler checks
that each pending GPU training phase fits both `--gpus` and the selected
pool. Independent phases can share devices through leases. A verified
training receipt that only needs reporting consumes no training GPUs.
Changing the allocation keeps the training
image, scientific inputs and device count fixed. For independent policy
replicas see [rollout workers](../code/apps/benchctl/CLI_README.md#resume-a-workflow-and-distribute-evaluation).
The launcher does not enable DDP in a single-rank trainer.

The submission returns the job ID and a chain directory below
`$OVLAB_RUNS_ROOT/.slurm/`. The immutable `chain.json` pins the planned graph,
roots and options. The batch script replaces the shell with OVLAB, so the
[Slurm batch warning](https://slurm.schedmd.com/sbatch.html) reaches the
foreground driver directly. Each segment validates the expected job and
ordinal under a lock, submits at most one `afterany` successor before work
and records its ID in `state.json`. The file also records the experiment ID.
Inspect `segments.jsonl` for start, finish, recovery, host and device records.

* SIGUSR1 or SIGTERM requests a pause. A periodic trainer checks a per-attempt
  signal file on the mounted run directory at optimizer boundaries. Keep enough
  warning time for the current step and checkpoint write. A paused segment
  exits 75. After a sudden loss of the process the queued successor recovers
  from the last durable state. Unfinished rollout units run again.
* Create `STOP` in the chain directory or the experiment root to stop after
  the current segment. A segment that sees it on entry launches no workload.
  Completion, STOP and fatal errors end the chain and cancel its successor.
  A terminal chain is inert even if cancellation fails.
* At the limit an interrupted chain records `exhausted`. Use a new submission
  with `--resume` and the saved experiment ID to continue. Remove an experiment
  STOP file first if it was intentionally set.

The local qualification uses a scheduler double and real process signals.
The Leonardo tests below also cover scheduler warnings and GPU/EGL assignment.
Verify cancellation and recovery from abrupt node loss before a long
experiment. Remote staging and monitoring remain site operations.

## Reducing startup and recovery I/O

* The [node-local staging guide](HPC_STAGING.md) covers the optional
  `OVLAB_SIF_CACHE=job` setting and an example for staging Python packages.
  Keep the canonical run, unit store, recovery state and locks on shared storage.
* On Slurm, OVLAB writes each new rollout unit as a manifest and an uncompressed
  ZIP containing JSON, JSONL and NPY entries. Outside Slurm, separate files
  remain the default. Set `OVLAB_ROLLOUT_STORAGE=files` or `packed` to choose
  explicitly. A store can contain both formats. The canonical evaluation
  layout stays the same. Upgrade all readers before enabling packed units.
* On resume, the independent engine asks the benchmark worker to verify and
  assemble the store before starting policy services. It starts services
  only if units are missing. Corrupt evidence or a changed execution identity
  stops the operation. Native TCP can assemble a complete store without
  endpoints. Custom launch scripts that start models in advance must defer
  that step to benefit. The managed path still reserves its requested GPUs,
  checks the execution artifacts and runs the benchmark container.
* For multi-GPU EGL, LIBERO plugin `392fd06` and the matching benchmark SDK
  use the worker allocation even with a fixed renderer default. The
  [local registry](../plugins/README.md) can select this checkout. See the
  [CLI guide](../code/apps/benchctl/CLI_README.md#resume-a-workflow-and-distribute-evaluation)
  for compatibility with the earlier plugin.

The [Leonardo I/O measurements](HPC_STAGING.md#leonardo-booster-io-measurements-2026-12-16)
cover the four saved units, host imports and a managed LIBERO image.
Packing reduced the temporary file count from 316 to 8. All six offline
assemblies reproduced all 304 canonical NPY files byte for byte. The largest
time savings occurred during temporary publication. Final assembly still
writes the canonical files individually. No new episodes were executed.

## Native indexed DDP on Leonardo, 2026-12-24

The [development PEFT profiles](../TRAINING.md#multi-gpu-training-on-one-node)
support one training process per GPU on a single node. The same
`OpenVlaTrainerAdapter` ran the four-step reference LoRA recipe described
below with one or two A100-SXM-64GB devices. A private Slurm launch script
mounted the site SIF and source snapshot. It selected
`training.determinism: strict` and `attention_backend: eager` and invoked
the adapter directly.
The SDK spawned the NCCL workers inside the training container.
The final training packet used SDK revision `e77be4d` and OpenVLA
support revision `7276a3c`.
A controlled stop at the second step tested recovery
across different allocations.

| Path | Start and pause | Resume | Independent state check |
| --- | --- | --- | --- |
| One GPU | `294032` | `294358` | `294464` |
| Two GPUs | `293740` | `294098` | `294464` |
| Two GPUs with pause reporting | `294583` | `294673` | `294876` |
| Two GPUs with worker log forwarding and per-device maxima | `295379` | `295575` | `295582` |
| Two GPUs with per-rank completion checks and validated labels | `297384` | `297412` | `297646` |
| Two GPUs with numerical library version checks | `298349` | `298441` | `298458` |

The [per-step results and packet hashes](measurements/leonardo-native-ddp-20261224.json)
include comparison results for each rank at steps two and four. Rank zero published
one recovery manifest for a single archive containing both rank states.
The CPU audits checked the committed digest, metrics, cursor, trainable
parameters, optimizer, RNG states and validation against uninterrupted
runs. They excluded telemetry from the state comparison. Each exported
adapter matched its continuous reference byte for byte. All five native
DDP exports also matched the earlier two-rank script below. The final DDP
run moved from `lrdn1394` to `lrdn0744`, peaked at 18.62 GB allocated per
device (maximum) and reached training loss 7.7312 and held-out token
cross-entropy 8.04368. The final audit also verified cuBLASLt 12.1.0,
cuDNN 8.9.2 and matching strict numerical settings on both ranks at
both recovery points. The global batch size differed between one and two
GPUs. The four steps serve as an integration check.

A separate two-process CPU/Gloo regression killed a worker during staging
and verified recovery from the previous committed state. This failure test
has not been repeated on NCCL. The A100 runs covered the reference LoRA
trainer. The QuIC chunk trainer shares the launcher but still needs a
multi-GPU run with a real chunk policy. The tests did not exercise
multi-node scheduling or the complete workflow CLI.

## OpenVLA-7B LoRA training on Leonardo, 2026-12-24

The smoke used four genuine demonstrations of one LIBERO-10 task from
`libero/libero_10/1.0.0`. Records 1, 4, 5 and 11 (zero-based) from
`liber_o10-train.tfrecord-00000-of-00032` were copied without changing
the TFRecord payloads. A single-shard TFDS descriptor selected the
`libero_10_no_noops` OpenVLA transform. Seed 42 and a 25% holdout split
gave three training episodes and one held-out episode. The frame stride
was five with a limit of eight frames per episode. Only the 24 training
frames contributed to the fitted action statistics. Validation used two
of the eight held-out frames. This checks the training path.

* The checkpoint was `openvla/openvla-7b` revision
  `47a0ec7fc4ec123775a391911046cf33cf9ed83f`. The launcher verified the
  three model shards and metadata against the site download manifest.
  The site snapshot omits three Hub Python files. The launcher removed
  `auto_map` in a private copy of the metadata and used OpenVLA
  `c8f03f4` via local AutoClass registration. Original weights stayed read-only.
* The existing OVLAB OpenVLA SIF had SHA-256
  `e25758f924f51de93f631ab5efe769d361ecb491b77cb4f5554be9347dc1a0be`.
  Source mounts supplied SDK `603672a` and the corrected OpenVLA support
  package `0fdf3c1`. The image used PyTorch 2.2.0, Transformers 4.40.1 and PEFT 0.11.1.
  The container ran offline with no Hub downloads.
* The recipe used BF16, LoRA rank 4, alpha 4, all linear layers, zero
  dropout, seed 42, AdamW, one example per rank and no accumulation or
  activation checkpointing. Of 7,555,090,720 parameters, 13,853,536 were
  trainable. Gradient norms were measured before clipping at 1.0.
  A one-step warmup and cosine decay gave learning rates 0.0002, 0.000155,
  0.000065 and 0.00002.
* Each pair ran an uninterrupted four-step reference, started a second
  training run, requested a controlled pause at optimizer step two and
  restored in a fresh Slurm allocation on a different node. The stopping
  condition was set by the test. Actual Slurm delivery of SIGUSR1 was
  tested separately in the CPU workflow below.

### Recovery and numerical settings

The single-GPU job invoked the production `OpenVlaTrainerAdapter` directly.
For two ranks a separate site script used torchrun, NCCL, real OpenVLA
forward and backward passes, the plugin's data pipeline and LoRA export,
and the SDK's batch plan, optimizer schedule, gradient clipping and
`TorchIndexedRecovery`. Both ranks checked the same global batch cursor
and identical updated weights. Each rank owned its recovery directory.
This earlier script predates the native distributed implementation and
the atomic recovery checks above.

| Path | SDPA kernels | Start and pause | Resume |
| --- | --- | --- | --- |
| Native | Automatic | `282221` | `282230` |
| Two-rank harness | Automatic | `282248` | `282263` |
| Native | Math only | `282476` | `282781` |
| Two-rank harness | Math only | `282519` | `282902` |

All runs used eager Llama attention, deterministic PyTorch algorithms,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, disabled cuDNN benchmarking and disabled
TF32 for matmul. With automatic SDPA kernel selection, the runs diverged
before the pause. The first step had equal loss, but the second step already
had different losses. Job `282397` confirmed different parameters and
AdamW state in the native step-two snapshots. Matching seeds and an eager
language backbone alone did not guarantee deterministic training.

The second pair of jobs for each world size also applied these settings in each
training worker before loading the model and kept them through backward.

```python
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
```

The site launcher set these options for the test only. The single-rank
loss fell from 14.6320 to 10.4277. Both native runs produced identical
`adapter_model.safetensors` bytes with SHA-256
`b7033464888be434b3f12fbac86b052ed182e985c2729c4cab5b5f2884843ebf`.
OVLAB's checkpoint store finalized a private local copy after binding the
verified site inventory. Checkpoint `checkpoint-c47581fcc8812d0cf25ecbfdc2a2d002`
passed verification, including normalization and episode usage. The site
inventory differs from the public full snapshot. This is a private test
artifact outside the default model registry.

PEFT's default export of a nested `language_model.lm_head` included its
frozen base weight. The strict bundle validator rejected that export in
job `282105`. The support package explicitly excludes frozen embedding weights
during saving and during the loader's comparison against the adapter. Both
LoRA factors for the head are retained. The final adapter held 878 tensors,
852 of which changed from initialization on the single-GPU run.

| Training input | SHA-256 |
| --- | --- |
| Original TFRecord shard | `40e014ad56148f3268fc19299f311265a16373186f22304293304a0911331af3` |
| Four-record TFRecord | `c80fafe49ffdb8c23d0d565509980328a39e76b7a6eab801cfa6c56f20e51cd3` |
| Prepared subset inventory | `75a985fc9cfb003f7fa957df7acd135c3a1abdd93121b12ccdff71f45565fccf` |
| Site base manifest | `ddb759b6bc9b471b8fa2a2f480fcb6c011a7c7e5230d6625fccb0ffffa5f536c` |
| Native math-only test packet | `37d7149bb5d3fa6b4f3397c104b5fc652c6e84fc5758b209ebbd1fed90ab550e` |
| Two-rank math-only test packet | `a9cf0701a23d2097a8e481aca8189be74a862d5aed5d3a976960eb86d92e2bfe` |

### Results with math SDPA on A100-SXM-64GB

| Path | Node before pause | Resume node | Mean training loss at steps 1, 2, 3, 4 | Peak allocated on rank 0 |
| --- | --- | --- | --- | --- |
| Native, one GPU | `lrdn1469` | `lrdn1283` | 14.6320, 14.2140, 10.7596, 10.4277 | 18.58 GB |
| DDP, two GPUs on one node | `lrdn1729` | `lrdn2665` | 15.4762, 11.7805, 7.7472, 7.7312 | 18.77 GB |

The [per-rank measurements](measurements/leonardo-20261224-lora.csv)
include the automatic SDPA controls. Compare resumed and uninterrupted
runs within each row. The global batch size changes with the number of ranks.

Independent CPU job `282987` compared both snapshots at steps two and
four for each rank. All numerical state matched byte for byte, including
trainable weights, AdamW and RNG states. Cursors, sample order, LR, norms,
clipping and losses matched. The comparison excluded telemetry. In each
run 852 adapter tensors changed between steps two and four. The two
DDP ranks consumed different samples and agreed on the parameter digest
after every step. Both DDP adapter files had SHA-256
`d254454ed0731c7072aff139bb3c1acc117224c2725242421949fc4fe997a4c6`.
The two native jobs had identical teacher-forced validation cross-entropy
of 10.80194 on 14 action tokens from the held-out episode. These short
checks provide no estimate of closed-loop LIBERO success.

### Merging the native adapter and reloading the policy

The first merge exhausted temporary storage on the node. Job `282923`
used private scratch for the output and merged the resumed native adapter
with the BF16 base. The output inventory matched all 982 expected tensor
names. Recomputing the merged `lm_head`, layer 0 `q_proj` and layer 31
`down_proj` from the LoRA factors yielded zero mismatches. The merged
model index had SHA-256
`9440e4e79c07490fc6d3704038a0ca79ed7567f507a6b3de44ecf8e75400908b`.

Job `283463` exposed a mismatch in eager inference. Pinned OpenVLA appends
token 29871 when the prompt lacks its suffix, leaving an explicit attention
mask one token short. Job `283617` aligned the two inputs and produced
a finite seven-component action twice with identical bytes on the first
held-out image. The plugin now shares suffix handling with offline scoring
and leaves calibration inputs unchanged.

Job `283710` loaded the merged checkpoint through the patched plugin
(`6a691cc`) on another A100. Both calls to `HuggingFaceOpenVlaRuntime.predict`
used 38 token IDs and a matching mask. They reproduced the direct
`predict_action` result exactly. The RGB frame SHA-256 was
`9445bb2796bf202173c677557a43e6424f00568ee5ec03999ea571276f2da871`.
This check used the newly trained BF16 policy. The separate
[affine INT4 comparison](QUANTIZATION_MODULES_PLAN.md) used an existing
H3-Q artifact.

## Leonardo Slurm regression, 2026-12-24

These Booster debug jobs used OVLAB packages from `a9f67fe`, read-only
SIFs and checkpoint mounts, and a private scratch directory. Each allocation
used one node. The two recovery tests moved to a different node between jobs.

| Slurm jobs | Nodes | Result |
| --- | --- | --- |
| `280141` → `280142` | `lrdn0828` | Two A100s, two distinct UUIDs, conflicting lease rejected, DDP recovery passed |
| `280286` → `280291` | `lrdn0022` | Slurm warning, pause and automatic workflow recovery without GPUs |
| `280304` | `lrdn0983` | Two BF16 OpenVLA services and two LIBERO workers, 4 episodes in 156 seconds |
| `280411` → `280419` | `lrdn0948` → `lrdn1362` | Four A100s per job, DDP recovery passed |
| `280518` → `280521` | `lrdn1038` → `lrdn1781` | Two A100s per job, default DDP launcher retested |

### DDP and workflow recovery

The last two pairs used the same updated [smoke launcher](../deploy/scripts/leonardo-training-smoke.py)
and source manifest SHA-256 `bc8de279ae925fe793d9b37fd282452544af7d893402de249df4d80e9222c24e`.
Each pair compared eight uninterrupted steps with a rank-zero SIGUSR1
after step four followed by an `afterok` allocation. For each world size,
the metric streams matched byte for byte, including sample order, losses,
warmup, cosine decay, group norms, clipping and weight digests.
Independent checks of the step-six checkpoints matched model and AdamW
tensors, Python and CUDA RNG state on every rank, step and data cursor.
The comparison used decoded state because the serialized files can differ.

Both two-rank tests reproduced the December 16 digests below. The four-rank
metrics SHA-256 was `7aecf49a7c1b18e78cdd253aa633ef5c609fcd05bbd4ddf1e8d38a3d804f6a57`
and the final weight digest was `f9661696603de6e1472c57a39168c38918126dd31fd0fe1dc18db9f792891745`.
This exercises synthetic training with one process per GPU.

The CPU example used two loopback services and the December 16 warning
settings. Slurm delivered the actual batch SIGUSR1 before the first episode.
OVLAB recorded `workflow_paused` and Slurm reported `FAILED 75:0` as expected.
The pre-submitted `afterany` segment completed the same experiment and
published seven SVG figures without Matplotlib. Verification covered 57
files and three episodes. All eight other jobs exited zero.

### OpenVLA and LIBERO

The site launcher used the two inference SIFs listed below with source
mounts for OpenVLA `b93371f`, support `3516e92` and LIBERO `195db49`.
The native Slurm workflow used two GPUs, two workers, packed storage and
one episode per unit. With no fixed EGL override, each worker rendered on
the A100 selected for its policy. Each completed two episodes.
`ovlab run --verify` verified 630 files. The SHA-256 of `integrity.json`
was `375cbf1a5d502f2d7d11ca338a5f4658e793665a3e8e1b363d3af5a2e4d49c95`.

The four 16-action episodes used LIBERO-10 tasks 0 and 1, two resets each
and base seed 42. All reached the configured limit. Matching by task, reset,
seed and array field within each trace, all 592 NPY payloads matched the
corresponding prefixes of BF16 job `92568`. File numbering depends on episode
length. Local offline assembly from the four packed units reproduced all
592 arrays without policy services. This test measures reproducibility at
a short horizon and does not estimate task success.

## Leonardo orchestration checks

These debug jobs on 2026-12-16 used OVLAB `f49910f` in a private scratch directory on
Leonardo Booster. Existing OVLAB SIFs and checkpoint files were read-only.
Each GPU allocation supplied two A100-SXM 64 GB cards on one node.

### Two-rank recovery across allocations

The [DDP smoke](../deploy/scripts/leonardo-training-smoke.py) used the
training SIF from the December 8 test and source manifest SHA-256
`1f0fec702f3d3828595db6916849640a84a2ca132818fad9bbacb64409bf592a`.
Before training, a probe leased both allocation slots, checked for distinct
GPU UUIDs and confirmed that a second lease under the same data root timed
out. Both Slurm jobs completed with exit code zero.

| Job | Node | Work |
| --- | --- | --- |
| `85754` | `lrdn0518` | Eight uninterrupted steps, then a second run with rank zero raising SIGUSR1 after step four |
| `85756` | `lrdn0082` | An `afterok` successor restored both ranks on different GPUs and ran steps five through eight |

Both metric streams had SHA-256
`aa47f3ca39a72c29344ce478c6ed6d721abac6eca9976c551b4af48972b44276`,
matching the earlier Leonardo reference. This covers batch indices by rank,
losses, both learning rates with warmup and cosine decay, group norms,
clipping and parameter digests. Both final weight digests were
`940c7abd5dc3382ee0fa5a9e93cc14be8a336380dfcf0ad14129040be5a5f45c`.
An independent comparison of the step-six checkpoints found equal model,
optimizer, Python and CUDA RNG state for both ranks, step and data cursor.
This trainer uses synthetic data. The [OpenVLA training experiment](#openvla-7b-lora-training-on-leonardo-2026-12-24)
above covers real LIBERO records and the scope of the two-rank test.

### Slurm warning and workflow recovery

The CPU example used two persistent loopback TCP services and two workers.
The first invocation deliberately waited at the entry to evaluation so
the scheduler could interrupt it. The CLI submitted a three-minute allocation
with `--warning-seconds 95 --max-segments 2` and no GPU request.

* `86485` recorded `paused` on Slurm's SIGUSR1. Slurm reported `FAILED 75:0`,
  the expected pause exit code. The pre-submitted `afterany` job was eligible.
* `86533` resumed the same experiment and completed all three episodes.
  Host report publication then failed because Matplotlib was missing.
* `86866` used `slurm submit --resume` with the same experiment ID and
  private Python 3.11 reporting dependencies. It completed the graph on
  another node using the existing evaluation receipt. A local
  `ovlab run --verify` checked 57 files and three episodes in one run.

The native workflow publishes an isolated export even with automatic HTML
reports disabled. The updated [standard module](../REPORTING.md) supports
compact SVG output when Matplotlib is absent. The scheduler test exercised
a clean pause before the first episode. The separate DDP test raised its
signal inside the trainer.

### Two OpenVLA services and two LIBERO workers

The test used the native TCP workflow with `--gpus 2 --gpu-pool 0,1
--rollout-workers 2` and one episode per unit. A site-specific test launcher
leased both slots, started one persistent loopback service per GPU and passed
both endpoints to the benchmark. It used OVLAB's managed Singularity API
with read-only source mounts for the current CLI, OpenVLA plugin `4be0eb1`,
support `bd27256` and LIBERO plugin `6f77bac` over existing SIFs. This
qualifies that combination. Rebuilt images and a complete managed deployment
profile still need testing.

| Role | SIF SHA-256 from the OVLAB catalog |
| --- | --- |
| OpenVLA | `e25758f924f51de93f631ab5efe769d361ecb491b77cb4f5554be9347dc1a0be` |
| LIBERO | `ab810e445ef84a48353cf993b113a800ce5673742bf4d26f7c90df08425a5d80` |

Two setup errors were caught during qualification. Job `86739` rejected a
catalog object key supplied as the SIF digest. Read the `sha256` field of
the catalog entry. Job `86852` rejected a fixed EGL device 0 for worker 1.
Leave `execution.libero.renderer.device_id` unset for this configuration.
The plugin derives the EGL device from the worker placement.

Job `87134` ran merged LoRA in BF16 with eager attention on LIBERO-10 tasks
0 and 1, two resets per task, base seed 42, ten settling steps and a limit
of eight actions. Each worker completed two units. In all four units the
selected policy GPU matched the EGL device, and NVIDIA reported an A100
renderer. The Slurm warning interrupted assembly after all units had been
saved. The one-segment chain recorded `exhausted` and exited 75.

Job `87565` resumed the experiment on the same node with a longer wall
time. Both policy services loaded again. Assembly checks the active
runtime identity against the saved units. All four original unit manifest
digests, directory inodes and modification times were unchanged after
assembly. The job completed with exit code zero. A local `ovlab run --verify`
checked 342 files across four episodes. The final manifest referenced the
four original unit hashes and all 304 NPY files were byte-identical to the
copies saved before resuming. The canonical `integrity.json` SHA-256 was
`0658c0e3d5f100a6f6c45a9b811f2e3650c2281935b6e32f4d449bebc82e6ab5`.

For rollout 0 of each task, the reset metadata matched job `66767906`'s
BF16 reference. All 152 compared NPY files were byte-identical across the
two eight-action prefixes, including 16 predictions, 32 action bounds,
16 requested and 16 applied actions and 72 signal arrays. The reference
has no second reset for either task. All four short episodes reached the
configured limit. They cannot establish full-horizon success rates.

### Paired full-horizon pilot on two A100s

Job `92568` on `lrdn0119` used OVLAB `06dcf67`, LIBERO `392fd06`,
OpenVLA `4be0eb1` and support `bd27256`. A site launcher mounted the
current packages over the two verified SIFs listed above. It started one
persistent OpenVLA TCP service per GPU. Both services used the same
node-local policy SIF. The benchmark SIF stayed on WORK. The local profile
retained `device_id: 0` to exercise the worker placement override. Work
directories on tmpfs were archived to shared scratch after each variant.
This pilot did not test recovery after node loss.

The merged LoRA checkpoint was `openvla/openvla-7b-finetuned-libero-10`
at `80970322773f81baa2e22fe495d0487b93a05cfa` with eager attention.
All four variants used BF16 computation. The three historical overlays
from job `66767906` each replace **one** linear layer,
`vision_backbone.featurizer.blocks.0.mlp.fc1`, with group size 128.
The policy verifies the overlay against the base checkpoint and restores
dequantized BF16 weights. These results do not establish whole-model
quantization quality, low-bit kernel speed or memory use.

Each variant ran LIBERO-10 tasks 0 and 1, initial states 0 and 1,
base seed 42, ten settling steps, one action per inference and a limit of
520 actions. The [episode records](measurements/leonardo-92568-episodes.csv)
include GPU, seed, reset identity, terminal status, action count and NPY
comparison counts. The earlier reference used initial state 0 only.

| Method | Successes | Actions on task 0 | Actions on task 1 | NPY matches against the two archived episodes |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 4/4 | 278, 323 | 223, 254 | 4,517/4,517 |
| GPTQ 3-bit | 4/4 | 255, 236 | 251, 253 | 4,562/4,562 |
| QAT 3-bit from GPTQ | 4/4 | 257, 281 | 239, 360 | 4,472/4,472 |
| RTN 4-bit | 4/4 | 273, 305 | 285, 272 | 5,030/5,030 |

Slurm reported `COMPLETED 0:0` in 18 min 12 s. Both workers rendered on
their assigned A100. All four `run --verify` checks passed. The host
published nine SVG figures per variant. Across the 16 episodes all
39,169 NPY payloads in packed units matched their canonical copies.
For the eight episodes shared with the archive, all 18,581 payloads
matched the corresponding earlier variant. The scope of bitwise comparison
is the saved NPY arrays. Timing metadata and run IDs differ.
The [run identities](measurements/leonardo-92568-identities.csv) list
overlay manifest digests and SHA-256 of each canonical `integrity.json`.

Each of the [six paired comparisons](measurements/leonardo-92568-comparisons.csv)
used the same four seeds and reset fingerprints. All had zero discordant
pairs, zero success-rate difference and exact McNemar p = 1. The 10,000
task-stratified bootstrap replicates gave a degenerate [0, 0] interval.
The sample-size planner returned `insufficient_data`. The two tasks and
two resets each cannot establish equivalence or rank the methods.

## Documented site differences

| Property | Karolina A100 partition | Leonardo Booster |
| --- | --- | --- |
| GPU node | 8 × NVIDIA A100, 40 GB each | 4 × NVIDIA A100, 64 GB each |
| GPU partition | `qgpu` and related queues | `boost_usr_prod` and related QoS |
| Container runtime | IT4I documents Apptainer | CINECA documents Singularity PRO 4.3.0 |
| Allocation/profile inputs | IT4I project, queue and resource limits | CINECA account, partition, QoS and resource limits |

Sources checked on 2026-12-04: [Karolina hardware](https://docs.it4i.cz/en/docs/clusters/karolina/hardware-overview),
[Karolina Slurm](https://docs.it4i.cz/en/docs/general/run-jobs/job-sub-exec/karolina-slurm),
[IT4I Apptainer](https://docs.it4i.cz/en/docs/software/tools/apptainer),
[Leonardo hardware/queues](https://docs.hpc.cineca.it/hpc/leonardo.html),
[CINECA containers](https://docs.hpc.cineca.it/services/singularity.html).
Karolina NG is a separate target and needs a separate profile. Installed runtime
and driver versions must be checked on the actual allocated compute node;
documentation values are not a live attestation.

## Proposed integration boundary

```text
experiment → scheduler allocation → container engine → plugin/module jobs
                     ↑                    ↑
                site profile       portable launch requests
```

A site profile should own:

- Slurm account, partition, QoS, walltime, CPU/RAM/GPU allocation and job-step policy.
- Executable/module setup and probed support for the exact container flags used.
- Shared checkpoint/dataset storage, scratch/cache roots and durable exports.
- Scheduler-provided GPU visibility. Do not overwrite an allocation's
  `CUDA_VISIBLE_DEVICES` with the local workstation default or select GPUs outside
  that allocation. Record the allocation and effective mapping in execution provenance.
- Permitted user/network namespaces and required input/root isolation. A runtime
  installed with setuid support can have different permissions from a host-side
  `unshare` probe; qualification must test the actual runtime path. Do not weaken
  a plugin's isolation requirements to make a site pass.
- Endpoint scope. Loopback works when policy and benchmark share the same node.
  Multi-node execution needs allocated-node addressing and a separate network,
  MPI/NCCL and service-lifecycle qualification.

The first qualification should run the entire coordinator inside **one Slurm
allocation and one node**. Its child SIF jobs then share the allocated resources.
Separate concurrent `srun` steps require explicit placement/sharing rules; they
must not accidentally wait for resources held by a persistent policy step.

Prepare SIFs, checkpoint files and datasets before the workload. Use the
default `--compression gzip` on Leonardo. SingularityPRO 4.3.1-1.el8
rejected a locally verified zstd SIF with `unknown compression algorithm
value 6`. When changing compression, choose a fresh `--output` directory
for `ovlab deploy prepare`. The cache is keyed by OCI image ID and reuses a
verified SIF even if the requested compression has changed. Check available
space before staging a checkpoint in node-local temporary storage. The
[H3-Q qualification](H3_Q_QUALIFICATION.md) kept the large weight shards
on a read-only mount.

Check host-driver/container-CUDA compatibility and execute small
CUDA, attention/quantization and EGL probes on a compute node before a real
training → checkpoint → evaluation → metric replay → report smoke. Record actual
renderer/vendor information; local WSL Mesa/llvmpipe qualification does not attest
NVIDIA OpenGL support on a cluster.

A shared SIF is a reasonable target for these two A100 systems, provided its
native CPU code and CUDA kernels support both targets. A site-specific rebuild
may still be required by a dependency or runtime constraint. This is a deployment
compatibility decision, not a reason to fork the model plugin or its scientific
configuration.

## Site configuration and Slurm GPU allocation

GPU jobs launched with Apptainer inside a Slurm allocation interpret
`OVLAB_GPU_DEVICE` or `LaunchRequest.gpu_device` as an ordered, comma-separated
list of logical indices or allocated GPU UUIDs. A request for `0,1` selects two
entries from Slurm's `CUDA_VISIBLE_DEVICES` list. OVLAB passes the selected
entries to the container and records the allocation and selection in the
execution receipt. A missing allocation, duplicate selection or index outside
the allocation fails before launch. The default remains `0`. A distributed
entry point manages ranks and collectives inside a job. Each policy or trainer
determines its own support for distributed execution. The managed GPU engine
inside a Slurm allocation is Apptainer or Singularity.

Site-specific GPU files can be declared in the local profile, for example:

```yaml
execution:
  ovlab:
    apptainer:
      mounts:
        - source: /usr/share/glvnd/egl_vendor.d/10_nvidia.json
          target: /site/nvidia-egl.json
          sha256: "<sha256 of the host file>"
      environment:
        __EGL_VENDOR_LIBRARY_FILENAMES: /site/nvidia-egl.json
```

Supply the site's actual hash from `sha256sum`. These read-only file mounts and
variables are applied to GPU jobs using Apptainer, checked before and after the
job, and recorded in its receipt and execution provenance. They cannot override
OVLAB controls, GPU visibility, or other job mounts and variables. The file must
be present on each compute node. This configuration does not submit Slurm jobs;
launch OVLAB within an allocation using the site's normal scheduler procedure.

The host-side coordinator also needs its Python dependencies, including NumPy
for policy RPC health checks; the image dependencies do not provide them to the
host. Provision the Python environment before entering the compute allocation.
For an offline site, stage verified wheels and use, for example,
`python -m pip install --no-index --find-links /path/to/verified-wheels numpy==1.26.4`.
Select that interpreter with `OVLAB_PYTHON`. Use a wheel compatible with the
site Python and architecture, and keep it in the site's dependency lock.

Checkpoint cache reuse compares the complete snapshot, including files beyond
the required registry manifest. Different contents at the same pinned revision
receive separately content-addressed managed snapshots. This prevents a local
checkpoint with matching required files from silently being replaced by a cached
snapshot with different additional files. An explicitly configured local
checkpoint takes precedence over the global Hugging Face cache; plugin-specific
identity checks still apply.

## Leonardo qualification — 2026-12-04 and 2026-12-07

Using OVLAB revision `bfc969ee15e74a8acbce0f42d18ed5c63e94fc91`,
SingularityPRO 4.3.1 and Python 3.11.7, the following independent Slurm debug
jobs ran inside `/leonardo_work/AIFAC_P02_1601/jkonecny/tests/ovlab-execution-20261204-z5nJgXFI`:

| Job | Result |
| --- | --- |
| `66178349` | OVLAB managed engine launched a pinned SIF with `--nv`, preserved the allocated GPU visibility and saw one NVIDIA A100 64 GB. `COMPLETED`, `0:0`. |
| `66178418` | OVLAB managed engine launched a pinned SIF with network `none`; only loopback was visible. `COMPLETED`, `0:0`. |
| `66178883` | PyTorch CUDA calculation and NVIDIA A100 EGL context succeeded in two pinned existing pilot SIFs, launched independently through the OVLAB execution API. The NVIDIA GLVND vendor JSON was bound read-only. `COMPLETED`, `0:0`. |
| `66180874` | A prepared, pinned CPU example policy → benchmark → metric modules → HTML/isolated report ran using Singularity jobs through `ovlab deploy execute`; three episodes completed. `COMPLETED`, `0:0`. |
| `66181038` | The canonical run passed `ovlab eval verify`; `ovlab report recompute` agreed with all recorded metric results. `COMPLETED`, `0:0`. |
| `66584937` | The current LIBERO benchmark SIF created an NVIDIA EGL context on an A100 using a site-specific read-only GLVND vendor bind. `COMPLETED`, `0:0`. |
| `66586583` | OpenVLA QuIC with a trained adapter evaluated one LIBERO-10 episode and published HTML and isolated reports via the prepared Singularity bundle. `COMPLETED`, `0:0`. |
| `66586614` | The GPU evaluation passed `ovlab eval verify`; `ovlab report recompute` agreed with all recorded metric results. `COMPLETED`, `0:0`. |

The packet run was `cpu-plugin-example_2026-12-04_13-30-59_7ff89510`;
scientific hash `ecde63594d53b4bfac483287b0cf2bca1621e7bc90f0c7e30f178c689dc7584b`
matches the local reference. Policy, benchmark, compatibility and reporting
receipts recorded exit code 0; a guard in the test job recorded no Docker calls.
The canonical run was downloaded and verified again locally. The copied evidence
and job logs live under `/tmp/ovlab-leonardo-qual-20261204/evidence`, while the
remote packet and outputs remain in the dedicated test directory above.

The first packet attempt (`66180549`) correctly exposed an additional host-side
requirement: the site Python module has no NumPy, which OVLAB's policy health
client imports. A hash-verified `numpy==1.26.4` wheel was installed **only** into
that test directory and supplied via `PYTHONPATH` for the successful retry.
Use the host environment instructions above for subsequent runs; a fully
self-contained coordinator remains future work. The transfer-time SIF pin verification
and `--dry-run` also caught a missing lock file before any workload; the copy
filter was corrected and the packet repinned/verified.

The December 7 real-model run was
`execution-backend-gpu-smoke-eval_2026-12-07_11-51-39_c3e98f28`, with
scientific hash `77df87e9195ffe950625099eb84df7fb9cb33b112cfa11b9dafb0f01ddb10c5d`.
It completed one short LIBERO task with
`compatible: true` and episode status `time_limit`; this verifies execution, not
task success. The test job explicitly refused allocations unless
`CUDA_VISIBLE_DEVICES=0` and supplied a test-specific site wrapper. The adapter
was previously trained elsewhere and was staged under a fixed compute-node
`/tmp` path because the prepared configuration contained that path. These tests do not establish training on
Leonardo, distributed execution, generic Slurm-aware GPU mapping, or scheduler
integration. The other running and pending experiments were not changed.

The December 7 benchmark image probe used a test-only `singularity` wrapper to
bind the host's NVIDIA GLVND vendor JSON and set
`__EGL_VENDOR_LIBRARY_FILENAMES`. This injected bind and environment are not
represented in the OVLAB execution receipt. A production integration needs an
explicit site configuration whose effective mounts and environment are recorded.

The first QuIC evaluation attempt (`66585681`) failed closed on adapter host
identity. The original Leonardo checkpoint directory contains an additional
`dataset_statistics.json`; QuIC hashes all JSON, model and safetensors files in
the checkpoint directory, so its aggregate identity differed from the 13-file
checkpoint used to train the adapter. The registered six required files alone
were insufficient to establish the adapter's full checkpoint identity. A retry
used a separate test directory containing hardlinks to the matching 13 files,
mounted read-only; the existing checkpoint and adapter were not modified. The
retry (`66586137`) still used the first attempt's managed snapshot because the
cache comparison checks only the six registered files. The test-specific cached
snapshot was then set aside before a further retry. This demonstrated why cache
reuse must account for the complete identity required by the plugin.

After the fixes described above, Leonardo job `66593667` exercised the current
LIBERO SIF using a pinned site profile and the normal Singularity executable,
without the test wrapper. It produced an NVIDIA A100 EGL context and recorded
the mount, environment and Slurm GPU allocation. Job `66593881` then ran QuIC,
LIBERO, metrics and reports with the original 14-file snapshot in the managed
cache and an explicit matching 13-file local snapshot. OVLAB selected a separate
full-content-addressed variant; the short episode ended at its time limit and
the job completed `0:0`. Job `66594298` verified the resulting run and replayed
the metrics with full agreement (`COMPLETED`, `0:0`). The host coordinator was
updated for this test; the previously prepared SIF images were reused.

## Leonardo two-GPU training smoke — 2026-12-08

The OVLAB managed engine launched a pinned Singularity SIF on two A100-SXM-64GB
GPUs on one Booster node. Two PyTorch ranks used NCCL, each on one GPU. The smoke
uses a small synthetic model and data, plus the same OVLAB SDK sampler, recovery
checkpoint, LR schedule and gradient clipping available to training plugins.
The existing SIF supplied Python 3.10, PyTorch 2.2.0, CUDA 12.1 and NCCL 2.19.3.
The host used Singularity 4.3.1 and Python 3.11.7. The launch used explicit host
networking and a loopback rendezvous within the node.

| Slurm job | Result |
| --- | --- |
| `66713823` | Two A100 GPUs visible in the SIF, NCCL available. `COMPLETED 0:0`. |
| `66714080` | NCCL collective succeeded. The first periodic save exposed a PyTorch incompatibility with a dot-prefixed temporary basename. The SDK now supplies a conventional temporary path and retains atomic publication. |
| `66714147` | Eight-step uninterrupted reference followed by a run paused after step 4 via an in-process `SIGUSR1`. `COMPLETED 0:0`. |
| `66714149` | Slurm `afterok` successor resumed the paused run at step 5 and finished at step 8 on the same node. `COMPLETED 0:0`. |

The two completed runs had identical metrics bytes and identical final model
weights. The trace verifies disjoint rank batches across the epoch boundary,
two-step warmup and cosine decay for separate body/head LRs, and pre-clipping
norms and clipping decisions by group. The resumed worker truncated a deliberately
appended uncommitted metrics row. A local audit of both step-6 checkpoints
verified bitwise model and optimizer state plus Python and CUDA RNG state for
both ranks. The receipts record both GPUs selected from the Slurm allocation.

The qualification covers the modular execution backend and training SDK on one
node. Production OpenVLA DDP and resume through `ovlab train run --resume-run`
on Leonardo still need their own qualification. The test trainer generates
`SIGUSR1` at a known step. Delivery of a scheduler warning through the
production worker launcher is a separate check.

The jobs and evidence are under
`$WORK/jkonecny/ovlab-leonardo-smoke-20261208.dDMuvX9H/retry`. The SIF SHA-256
is `92ef01b8ff4fe9bb1ddb10f2c896937ffe5fe5a4703139dd6983d7d802c2ec45` and
the bound source manifest SHA-256 is
`df9760c4090bf01d70cdc8c7de335132e6e68a2e573c2526d148dc79d817bd9d`.
The identical metrics SHA-256 is
`aa47f3ca39a72c29344ce478c6ed6d721abac6eca9976c551b4af48972b44276`.

To repeat the smoke, stage [the Python entry point](../deploy/scripts/leonardo-training-smoke.py),
[the batch script](../deploy/scripts/leonardo-training-smoke.sbatch), and the
OVLAB source trees in an empty `source/` directory. Copy each package directory
from its `src/` into `benchctl/`, `core/`, `execution-sdk/` or `policy-sdk/` in
that directory, respectively. Create a sibling `evidence/` directory and
generate `source/source.sha256` with `sha256sum` over the staged files, excluding
the manifest itself. From `source/` on Leonardo, submit against an existing
verified SIF with PyTorch and NCCL.

```bash
job=$(sbatch --parsable --account="$account" --partition=boost_usr_prod \
  --qos=boost_qos_dbg leonardo-training-smoke.sbatch start "$image" "$digest")
sbatch --account="$account" --partition=boost_usr_prod --qos=boost_qos_dbg \
  --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes \
  leonardo-training-smoke.sbatch finish "$image" "$digest"
```

For four ranks, add `--gres=gpu:4 --cpus-per-task=12 --mem=48G` to **both**
`sbatch` commands and pass `4` after `"$digest"` in both script invocations.
Use a fresh evidence directory for each pair. The default is two ranks.

## Karolina two-GPU training smoke

The [Karolina batch launcher](../deploy/scripts/karolina-training-smoke.sbatch)
uses the same fixture, resume sequence and verification as the Leonardo
smoke. Stage it alongside the Python entry point before generating
`source.sha256`. Use a project scratch directory with the source bundle,
a verified PyTorch/NCCL SIF and a writable sibling `evidence/` directory.
The host launcher uses Apptainer and requires Python 3.10 or later. Set
`OVLAB_PYTHON_MODULE` or `OVLAB_PYTHON` for the installed interpreter and
`OVLAB_APPTAINER_MODULE` if the installation uses a versioned module name.

From the staged `source/` directory, check the project and any required QoS
against the GPU partition first. Then submit the two phases with the same
account, configuration and SIF digest.

```bash
sbatch --test-only --account="$account" karolina-training-smoke.sbatch start "$image" "$digest"
job=$(sbatch --parsable --account="$account" karolina-training-smoke.sbatch start "$image" "$digest")
next=$(sbatch --parsable --account="$account" --dependency="afterok:${job%%;*}" \
  --kill-on-invalid-dep=yes karolina-training-smoke.sbatch finish "$image" "$digest")
sacct -j "${job%%;*},${next%%;*}" --format=JobID,State,ExitCode,Elapsed,AllocTRES
```

The separate Slurm allocations test recovery across job boundaries. They may
land on different nodes with the same GPU model. The recorded receipts show
the effective GPU mapping for each node and `evidence/summary.json` captures the
comparison of weights, learning rates, sampler order and gradient norms.

On 2026-12-10, the staged source archive and a pinned PyTorch SIF were prepared
locally. The OVLAB Apptainer backend launched the SIF with the staged SDK as a
read-only mount. A separate GPU probe on the local RTX 4090 under WSL used the
WSL device and driver mounts and verified CUDA 12.1, NCCL 2.19.3 and a BF16
matrix multiplication. SSH attempts to the Karolina access address and all
four login nodes timed out before authentication. The Slurm preflight and
two-GPU jobs await a reachable cluster connection.
[Local qualification evidence](measurements/local-qualification-20261210.json)
