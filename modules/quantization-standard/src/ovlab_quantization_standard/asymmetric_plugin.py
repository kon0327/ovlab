"""Host control and lazy runtime entry points for the Leonardo INT4 format."""
from ovlab_policy_sdk.affine_int4 import FORMAT, GROUP_SIZE
from ovlab_policy_sdk.quantization_module import AFFINE_QAT_V1, MODEL_PTQ_V1, QuantizationDefinition, QuantizationModule


class AsymmetricModule(QuantizationModule):
    def __init__(self, method, mode, calibration):
        protocol = AFFINE_QAT_V1 if mode == "qat" else MODEL_PTQ_V1
        self.definition = QuantizationDefinition(
            method, mode, FORMAT, calibration, protocol=protocol,
            per_channel_scales=mode == "qat" or method == "awq",
        )

    def describe(self):
        return self.definition

    def normalize_config(self, settings, path):
        defaults = {"format": self.definition.format, "group_size": GROUP_SIZE, "calibration": self.definition.calibration}
        if self.definition.method == "awq":
            defaults.update(seed=0, tokens_per_sample=32)
        if set(settings) - defaults.keys():
            raise ValueError(f"{path} contains unsupported settings")
        normalized = {**defaults, **settings}
        for field in ("format", "group_size", "calibration"):
            if type(normalized[field]) is not type(defaults[field]) or normalized[field] != defaults[field]:
                raise ValueError(f"{path}.{field} must be {defaults[field]!r}")
        if self.definition.method == "awq":
            seed, tokens = normalized["seed"], normalized["tokens_per_sample"]
            if type(seed) is not int or not 0 <= seed < 2**63:
                raise ValueError(f"{path}.seed must be a nonnegative 63-bit integer")
            if type(tokens) is not int or not 1 <= tokens <= 4096:
                raise ValueError(f"{path}.tokens_per_sample must be an integer in [1, 4096]")
        return normalized

    def create_quantizer(self, settings):
        if self.definition.mode == "qat":
            from .asymmetric_qat import FixedAsymmetricQAT

            return FixedAsymmetricQAT(settings["group_size"])
        return AsymmetricPTQ(self.definition.method, settings)


class AsymmetricPTQ:
    def __init__(self, method, settings):
        self.method = method
        self.settings = settings

    def calibrate(self, model, forward, samples, *, targets, block_of, skip_clip=(), log=print):
        from .asymmetric import calibrate

        return calibrate(model, forward, samples, self.method, targets=targets, block_of=block_of, skip_clip=skip_clip,
                         group=self.settings["group_size"], tokens_per_sample=self.settings.get("tokens_per_sample", 32),
                         seed=self.settings.get("seed", 0), log=log)

    def apply(self, model, tensors, record, *, targets):
        from .asymmetric import apply

        return apply(model, tensors, record, targets=targets, method=self.method, group=self.settings["group_size"])


rtn_asymmetric = AsymmetricModule("rtn", "ptq", "none")
gptq_asymmetric = AsymmetricModule("gptq", "ptq", "sequential")
awq_asymmetric = AsymmetricModule("awq", "ptq", "shared-dense-inputs")
qat_fixed_asymmetric = AsymmetricModule("qat", "qat", "fixed-affine-from-checkpoint/v1")
