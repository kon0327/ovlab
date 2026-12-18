# Standard quantization module

The module declares its format and calibration protocol without importing
PyTorch. The trainer explicitly accepts a compatible protocol and runs the
provider in its model image using the PyTorch installed there.

The symmetric providers retain the OVLAB grouped layout with signed values and
BF16 scales. This module owns rounding, GPTQ compensation, fake quantization
and the straight-through estimator. The SDK reads the stored format without
importing these algorithms. Select one provider in a compatible training profile.

```yaml
training:
  mode: ptq
  # Other training fields come from the trainer profile.
  quantizer:
    provider: module:quantization:quantization-standard/gptq-symmetric
    settings:
      bits: 3
      group_size: 128
```

`rtn-symmetric` uses weights directly. `gptq-symmetric` takes the corresponding
input second moment. `qat-fixed-symmetric` reconstructs FP32 master weights
from the packed initializer, performs the straight-through forward pass and
encodes the selected trained master weights.

The Leonardo INT4 providers are `rtn-asymmetric` (q4r), `gptq-asymmetric`
(q4g) and `awq-asymmetric` (q4a). They use 128-column groups with a ragged
last group, FP16 scales, unsigned zero points, and low-nibble-first codes.
AWQ also stores FP32 input-channel scales.

The PyTorch calibration interface accepts a working model, target names, a
block membership callback, clip exclusions and an ordered batch-one forward
callback. GPTQ changes each completed input group before the next calibration
forward. AWQ records all groups from the dense model before replacing weights.
Targets unused by calibration use RTN. An executed AWQ group with exclusively
zero inputs also uses RTN.

`qat-fixed-asymmetric` initializes from GPTQ or AWQ codes and preserves their
FP16 scales, zero points and optional FP32 channel scales. It exposes FP32
master weights in the quantized domain, an export-equivalent forward with a
straight-through gradient and an encoder for the same INT4 format. The model
trainer owns the optimizer, data cursor and master weights saved for recovery.

## Integration with a trainer

The [SDK contracts](../../code/packages/ovlab-policy-sdk/README.md#quantization-providers)
define the call signatures and shared tensor layouts. Symmetric PTQ uses
`WEIGHT_PTQ_V1` and symmetric QAT uses `FIXED_QAT_V1`. Each weight must match
the planned bit width and group size. The asymmetric providers use
`MODEL_PTQ_V1` and `AFFINE_QAT_V1`. Both formats load dense BF16 weights on
the standard BF16 hosts. The packed file size measures storage. Runtime
memory and latency require separate measurements.
