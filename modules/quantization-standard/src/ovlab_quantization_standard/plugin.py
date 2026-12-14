"""PTQ and QAT providers using the SDK's symmetric grouped weight format."""
import math

from ovlab_policy_sdk.quantization import FORMAT, validate_group_settings
from ovlab_policy_sdk.quantization_module import FIXED_QAT_V1, WEIGHT_PTQ_V1, QuantizationDefinition, QuantizationModule


class SymmetricModule(QuantizationModule):
    def __init__(self, method, mode, calibration):
        protocol = FIXED_QAT_V1 if mode == "qat" else WEIGHT_PTQ_V1
        self.definition = QuantizationDefinition(method, mode, FORMAT, calibration, protocol=protocol)

    def describe(self):
        return self.definition

    def normalize_config(self, settings, path):
        normalized = {"bits": 4, "group_size": 128}
        if self.definition.method == "gptq":
            normalized.update(block_size=128, damp_fraction=0.01)
        if set(settings) - normalized.keys():
            raise ValueError(f"{path} contains unsupported settings")
        normalized.update(settings)
        group_size = normalized["group_size"]
        validate_group_settings(normalized["bits"], group_size)
        if group_size is not None and group_size > 32768:
            raise ValueError(f"{path}.group_size must be null or an integer in [1, 32768]")
        if self.definition.method == "gptq":
            block_size = normalized["block_size"]
            damping = normalized["damp_fraction"]
            if type(block_size) is not int or not 1 <= block_size <= 32768:
                raise ValueError(f"{path}.block_size must be an integer in [1, 32768]")
            if type(damping) not in {float, int} or not math.isfinite(damping) or not 0 <= damping <= 1:
                raise ValueError(f"{path}.damp_fraction must be between zero and one")
        return normalized

    def create_quantizer(self, settings):
        if self.definition.mode == "qat":
            return FixedScaleQuantizer(settings)
        return SymmetricPTQ(self.definition.method, settings)


class _PlannedLayout:
    def __init__(self, settings):
        self.bits = settings["bits"]
        self.group_size = settings["group_size"]

    def check_layout(self, layout):
        if (layout.bits, layout.group_size) != (self.bits, self.group_size):
            raise ValueError("weight layout differs from the planned quantizer settings")


class SymmetricPTQ(_PlannedLayout):
    def __init__(self, method, settings):
        super().__init__(settings)
        self.method = method
        self.settings = settings

    def quantize(self, weight, layout, second_moment=None):
        from ovlab_policy_sdk.quantization import gptq_quantize, rtn_quantize

        self.check_layout(layout)
        if self.method == "rtn":
            if second_moment is not None:
                raise ValueError("RTN does not consume second moments")
            return rtn_quantize(weight, layout)
        if second_moment is None:
            raise ValueError("GPTQ requires an input second moment")
        return gptq_quantize(weight, second_moment, layout, block_size=self.settings["block_size"],
                             damp_fraction=self.settings["damp_fraction"])


class FixedScaleQuantizer(_PlannedLayout):
    def master_from_codes(self, codes, scales, layout):
        from ovlab_policy_sdk.qat import master_from_codes

        self.check_layout(layout)
        return master_from_codes(codes, scales, layout)

    def fake_quantize(self, master, scales, layout):
        from ovlab_policy_sdk.qat import fake_quantize_fixed

        self.check_layout(layout)
        return fake_quantize_fixed(master, scales, layout)

    def encode(self, master, scales, layout):
        from ovlab_policy_sdk.qat import fixed_scale_codes

        self.check_layout(layout)
        return fixed_scale_codes(master, scales, layout)


rtn_symmetric = SymmetricModule("rtn", "ptq", "none")
gptq_symmetric = SymmetricModule("gptq", "ptq", "input-second-moment/v1")
qat_fixed_symmetric = SymmetricModule("qat", "qat", "fixed-scales-from-checkpoint/v1")
