"""Single-layer training plugin fixture with no provider package dependency."""
import json
from pathlib import Path

from ovlab_policy_sdk.quantization import QuantizedLinearLayout, dequantize_linear
from ovlab_policy_sdk.quantization_module import FIXED_QAT_V1, WEIGHT_PTQ_V1
from ovlab_policy_sdk.training import TrainingPlugin
from ovlab_policy_sdk.training_identity import sha256_file
from ovlab_policy_sdk.training_support import TrainerAdapter

LAYOUT = QuantizedLinearLayout(1, 4, bits=3, group_size=4)
FORMAT = "symmetric-bf16-group/v1"


def inspect(root):
    folder = root / "weights-or-adapter"
    payload = (folder / "weights.bin").read_bytes()
    sizes = LAYOUT.byte_accounting()
    assert len(payload) == sizes["payload_bytes"]
    codes = LAYOUT.unpack(payload[:sizes["code_bytes"]])
    return codes, payload[sizes["code_bytes"]:]


def load(root):
    import torch

    codes, scale_bytes = inspect(root)
    return (torch.tensor(codes, dtype=torch.int8).reshape(1, 4),
            torch.frombuffer(bytearray(scale_bytes), dtype=torch.bfloat16).reshape(1, 1))


class Worker(TrainerAdapter):
    def capabilities(self): return {"id": "tiny"}
    def validate_profile(self, profile): pass
    def resolve_plan(self, profile, model, dataset): return {}
    def preflight(self, plan): return {"compatible": True}
    def initialize(self, plan, context): self.context = context
    def finalize(self, context): return {"status": "checkpointing"}
    def interrupt(self, context): pass
    def close(self): self.context.close_count += 1

    def train(self, plan, context):
        import torch

        model = torch.nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
        runtime = context.quantizer
        inputs = torch.eye(4).bfloat16()
        parent = plan["scientific"].get("parent")
        if parent is None:
            model.weight.data.copy_(torch.tensor([[0.35, 0.65, -0.65, -0.35]]))
            codes, scales = runtime.quantize(model.weight, LAYOUT)
            model.weight.data.copy_(dequantize_linear(codes, scales, LAYOUT))
            output = model(inputs)
        else:
            path = Path(plan["execution"]["initial_path"])
            assert sha256_file(path / "weights-or-adapter/weights.bin") == parent["weights_sha256"]
            codes, scales = load(path)
            master = runtime.master_from_codes(codes, scales, LAYOUT).requires_grad_()
            optimizer = torch.optim.SGD([master], lr=0.25)
            output = torch.nn.functional.linear(inputs, runtime.fake_quantize(master, scales, LAYOUT))
            output.float().sum().backward()
            optimizer.step()
            codes = runtime.encode(master, scales, LAYOUT)
            output = torch.nn.functional.linear(inputs, runtime.fake_quantize(master, scales, LAYOUT))

        folder = context.staging_checkpoint / "weights-or-adapter"
        folder.mkdir(parents=True)
        (folder / "weights.bin").write_bytes(LAYOUT.pack(codes.flatten().tolist()) + bytes(scales.untyped_storage()))
        (folder / "parent.json").write_text(json.dumps(parent))
        (context.root / "output.json").write_text(json.dumps(output.tolist()))
        return {"status": "checkpointing"}


class Plugin(TrainingPlugin):
    def validate_profile(self, document): return document
    def estimated_vram(self, profile): return 0
    def create_trainer(self): return Worker()
    def checkpoint_format(self, scientific): return FORMAT
    def expected_loader(self, scientific): return "tiny-loader"

    def validate_quantizer(self, profile, definition, settings):
        assert definition.format == FORMAT
        assert definition.protocol == {"ptq": WEIGHT_PTQ_V1, "qat": FIXED_QAT_V1}[profile["training"]["mode"]]
        assert settings == {"bits": 3, "group_size": 4}

    def bind_checkpoint_input(self, profile, checkpoint):
        assert checkpoint["output_format"] == FORMAT
        assert checkpoint["quantizer"]["definition"]["mode"] == "ptq"
        return {**profile, "training": {**profile["training"], "initial_checkpoint": checkpoint["checkpoint_id"]}}

    def plan(self, services, profile, **options):
        training = profile.document["training"]
        scientific = {"profile": profile.document, "training": training,
                      "base_checkpoint": {"resource_id": "tiny"}, "output": {"output_kind": "derived"}}
        execution = {}
        if training["mode"] == "qat":
            checkpoint = services.resolve_training_input(training["initial_checkpoint"])
            root = Path(checkpoint["host_path"])
            scientific["parent"] = {"id": checkpoint["checkpoint"]["checkpoint_id"],
                                    "weights_sha256": sha256_file(root / "weights-or-adapter/weights.bin")}
            execution["initial_path"] = str(root)
        return {"scientific": scientific, "execution": execution}

    def validate_staging(self, context):
        folder = context.staging_checkpoint / "weights-or-adapter"
        assert json.loads((folder / "parent.json").read_text()) == context.plan["scientific"].get("parent")
        inspect(context.staging_checkpoint)
        return None, [LAYOUT.canonical()]

    def verify_checkpoint(self, root, checkpoint):
        assert checkpoint["tensor_inventory"] == [LAYOUT.canonical()]
        inspect(root)


training = Plugin()
