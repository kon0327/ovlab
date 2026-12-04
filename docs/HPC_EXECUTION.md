# HPC execution: Karolina and Leonardo Booster

The model, benchmark and module selection can stay the same. A container engine
is only one part of HPC execution: a site profile must also describe the Slurm
allocation, runtime features, GPU visibility, storage and endpoint placement.
The current implementation launches local Docker/Apptainer jobs. It does not
submit Slurm jobs or claim qualification on either cluster.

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

Prepare SIFs, checkpoint files and datasets before the workload. Prefer the
existing gzip SIF default until the target site's support for other compression
is verified. Check host-driver/container-CUDA compatibility and execute small
CUDA, attention/quantization and EGL probes on a compute node before a real
training → checkpoint → evaluation → metric replay → report smoke. Record actual
renderer/vendor information; local WSL Mesa/llvmpipe qualification does not attest
NVIDIA OpenGL support on a cluster.

A shared SIF is a reasonable target for these two A100 systems, provided its
native CPU code and CUDA kernels support both targets. A site-specific rebuild
may still be required by a dependency or runtime constraint. This is a deployment
compatibility decision, not a reason to fork the model plugin or its scientific
configuration.
