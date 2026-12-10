# Standard quantization module

The module declares its format and calibration protocol without importing
PyTorch. The trainer explicitly accepts a compatible protocol and runs the
provider in its model image using the PyTorch installed there.

The symmetric providers retain the OVLAB grouped layout with signed values and
BF16 scales. Select one in a compatible training profile.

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
