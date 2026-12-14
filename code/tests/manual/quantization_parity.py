"""Generate deterministic tensor digests for comparing two local SDK/module revisions."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from ovlab_policy_sdk.quantization import QuantizedLinearLayout, dequantize_linear
from ovlab_quantization_standard import asymmetric_plugin as affine
from ovlab_quantization_standard import plugin as symmetric


def digest(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(value).hexdigest()


def build(provider, **settings):
    return provider.create_quantizer(provider.normalize_config(settings, "runtime"))


def update(runtime, master, *fixed):
    master.requires_grad_()
    for _ in range(2):
        runtime.fake_quantize(master, *fixed).float().square().sum().backward()
        with torch.no_grad():
            master.sub_(.08 * master.grad)
        master.grad = None


def symmetric_cases(device):
    weight = torch.randn(11, 128, device=device).bfloat16()
    features = torch.randn(128, 128, device=device)
    for bits in (2, 3, 4, 6, 8):
        for group in (None, 32, 64):
            layout = QuantizedLinearLayout(*weight.shape, bits, group)
            for method in ("rtn", "gptq"):
                runtime = build(getattr(symmetric, method + "_symmetric"), bits=bits, group_size=group)
                moment = None if method == "rtn" else features.T @ features
                codes, scales = runtime.quantize(weight, layout, moment)
                yield f"{method}-{bits}-{group}", dict(codes=layout.pack(codes.flatten().cpu().numpy()),
                    scales=scales, dense=dequantize_linear(codes, scales, layout))
                if method == "gptq":
                    qat = build(symmetric.qat_fixed_symmetric, bits=bits, group_size=group)
                    master = qat.master_from_codes(codes, scales, layout)
                    update(qat, master, scales, layout)
                    exported = qat.encode(master, scales, layout)
                    fake = qat.fake_quantize(master, scales, layout)
                    assert torch.equal(fake, dequantize_linear(exported, scales, layout))
                    yield f"qat-{bits}-{group}", dict(master=master,
                        codes=layout.pack(exported.flatten().cpu().numpy()), dense=fake)


class Model(torch.nn.Module):
    """Two projections share ragged input groups. A fourth target is never invoked."""
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(137, 12, dtype=torch.bfloat16)
        self.v_proj = torch.nn.Linear(137, 12, dtype=torch.bfloat16)
        self.head = torch.nn.Linear(12, 7, dtype=torch.bfloat16)
        self.unused = torch.nn.Linear(137, 2, dtype=torch.bfloat16)

    def forward(self, x):
        return self.head(self.q_proj(x) + self.v_proj(x))


def affine_cases(device):
    targets = ("q_proj", "v_proj", "head", "unused")
    base = Model().to(device)
    batch = torch.randn(4, 9, 137, device=device, dtype=torch.bfloat16)
    batch[:, :, 13] = 0
    for method in ("rtn", "gptq", "awq"):
        ptq = build(getattr(affine, method + "_asymmetric"))
        model = copy.deepcopy(base)
        tensors, meta = ptq.calibrate(model, lambda i: model(batch[i]), 0 if method == "rtn" else len(batch),
            targets=targets, block_of=lambda _: "group", skip_clip=("q_proj",), log=lambda _: None)
        restored = copy.deepcopy(base)
        ptq.apply(restored, tensors, meta, targets=targets)
        assert torch.equal(model(batch), restored(batch))
        yield method + "-affine", dict(actions=model(batch), **tensors)
        if method == "rtn":
            continue
        qat = build(affine.qat_fixed_asymmetric)
        name = "q_proj"
        master, *fixed = qat.initialize(tensors, name, (12, 137), method=method, layer=meta["layers"][name], device=device)
        update(qat, master, *fixed)
        encoded = qat.encode(master, *fixed, name=name)
        restored = copy.deepcopy(base)
        ptq.apply(restored, {**tensors, **encoded}, meta, targets=targets)
        assert torch.equal(restored.q_proj.weight, qat.fake_quantize(master, *fixed))
        yield "qat-" + method + "-affine", dict(master=master, actions=restored(batch), **encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7)
    print(symmetric.__file__, torch.cuda.get_device_name() if args.device == "cuda" else "cpu")
    result = {}
    for cases in (symmetric_cases, affine_cases):
        for name, tensors in cases(args.device):
            result[name] = {key: digest(value) for key, value in tensors.items()}
    print(len(result), "cases", sum(map(len, result.values())), "digests")
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
