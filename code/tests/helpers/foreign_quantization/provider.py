"""Third-party quantizer fixture, copied into a separate module checkout."""
from ovlab_policy_sdk.quantization_module import (
    FIXED_QAT_V1, WEIGHT_PTQ_V1, QuantizationDefinition, QuantizationModule,
)


class Truncate:
    def quantize(self, weight, layout, second_moment=None):
        import torch

        # A known lattice deliberately differs from RTN absmax scaling.
        assert second_moment is None and layout.bits == 3 and layout.group_size == 4
        scales = torch.full((1, 1), 0.25, dtype=torch.bfloat16)
        codes = (weight.detach().float() / scales).trunc().clamp(-3, 3)
        return codes.to(torch.int8), scales


class Fixed:
    def master_from_codes(self, codes, scales, layout):
        return codes.float() * scales.float()

    def fake_quantize(self, master, scales, layout):
        dense = self.encode(master, scales, layout).float() * scales.float()
        return (master + (dense - master).detach()).bfloat16()

    def encode(self, master, scales, layout):
        import torch

        return (master.detach() / scales.float()).round().clamp(-3, 3).to(torch.int8)


class Module(QuantizationModule):
    def __init__(self, mode):
        self.mode = mode

    def describe(self):
        if self.mode == "ptq":
            return QuantizationDefinition("truncate", "ptq", "symmetric-bf16-group/v1", "none",
                                          protocol=WEIGHT_PTQ_V1)
        return QuantizationDefinition("qat", "qat", "symmetric-bf16-group/v1",
                                      "fixed-scales-from-checkpoint/v1", protocol=FIXED_QAT_V1)

    def normalize_config(self, settings, path):
        if settings:
            raise ValueError(f"{path} takes no options")
        return {"bits": 3, "group_size": 4}

    def create_quantizer(self, settings):
        return Truncate() if self.mode == "ptq" else Fixed()


ptq = Module("ptq")
qat = Module("qat")
