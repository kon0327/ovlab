# Manual model validation

These tests load real model weights or run LIBERO/GPU inference. They require an
explicit prepared model environment, datasets, checkpoints and opt-in flags from
the selected test module. They are separate from the automated CPU/RPC suite.

Historical research presets are no longer shipped. Supply a complete standalone
evaluation document through `OVLAB_MANUAL_EVALUATION_CONFIG` and machine paths
through `OVLAB_LOCAL_PROFILE`. The evaluation must select the method and input
contract expected by the selected test: merged LoRA, native OFT, or the LIBERO
mock policy as documented by that module. Local files belong under ignored
`configs/` or `experiments/`; extend plugin defaults and select compatible OVLAB
components explicitly. The maintained workflow examples illustrate composition,
but a low-level resolver test needs a standalone `kind: experiment` document.

Use `ovlab run TARGET --plan` first. Run these files individually with their
required environment and flags; they deliberately reuse descriptive test module
names. See [plugin configuration](../../../docs/POLICY_PLUGINS.md) and
[training](../../../TRAINING.md) for the current architecture.

## Quantization parity across revisions

Run the same script twice in a local PyTorch environment with NumPy and
the SDK dependencies installed. Set `BASE` to a checkout or extracted archive
of the reference revision. Run from the current OVLAB root with each
revision's module and SDK first on the Python path.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
for tree in "$BASE" "$PWD"; do
    PYTHONPATH="$tree/code/packages/ovlab-config/src:$tree/code/packages/ovlab-policy-sdk/src:$tree/modules/quantization-standard/src:$PWD/code/packages/ovlab-core/src" \
        python code/tests/manual/quantization_parity.py cuda "$tree/quantization-parity.json"
done
cmp "$BASE/quantization-parity.json" quantization-parity.json
```

Use `cpu` in both calls for a CPU comparison. Keep hardware, libraries and
execution settings identical between revisions. The script hashes packed
codes, scales, affine parameters, reconstructions, QAT masters and model
outputs on seeded synthetic tensors. It also checks fake quantization
against reload. Full-model calibration and environment rollouts are separate
experiments.

## QuIC offline holdout smoke

Use a local OpenVLA training environment with TFDS, PyTorch CUDA, the
OpenVLA support library, the QuIC plugin, the policy SDK and the standard
metrics provider on the Python path. Use the H3-Q example's six-episode
LIBERO-10 partition, trained PEFT directory and a derived variant containing
the same adapter plus an overlay. Supply the verified local OpenVLA-7B
snapshot, TFDS root and original training partition. Pick an unused output
directory on each run.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
python code/tests/manual/quic_offline.py \
    --base "$BASE" --tfds "$TFDS" --partition "$RUN/data-partition.json" \
    --peft "$PEFT" --variant "$VARIANT" --output "$OUT"
```

The test reads four chunks from one held-out episode, including two
truncated tails, and checks predictions against a warm-up pass. Compare
`peft.json` and `variant.json` separately across repeated runs. The
`report.json` file also includes timing and memory observations that can
vary across runs. This fixture checks the pipeline and masking. A larger
test set and closed-loop trials are needed for quality claims.
