"""Deployment of verified affine overlays, independent of calibration or model family."""
from collections import Counter
from dataclasses import asdict, dataclass
import re

from . import affine_int4


@dataclass(frozen=True)
class AffineInference:
    """Host-side contract. Explicit packed execution must cover all selected layers."""

    backend: str = "dense"
    cuda_graphs: bool = False
    require_full_coverage: bool = True

    def __post_init__(self):
        if self.backend not in ("dense", "triton_tdequant"):
            raise ValueError("affine inference backend must be dense or triton_tdequant")
        if type(self.cuda_graphs) is not bool or (self.cuda_graphs and self.backend == "dense"):
            raise ValueError("cuda_graphs requires triton_tdequant and a boolean flag")
        if self.require_full_coverage is not True:
            raise ValueError("affine inference requires full coverage")

    @classmethod
    def parse(cls, config):
        if not isinstance(config, dict) or set(config) - {"backend", "cuda_graphs", "require_full_coverage"}:
            raise ValueError("invalid affine inference configuration")
        return cls(**config)

    def document(self):
        return asdict(self)

    def validate(self, *, method, group, device, dtype):
        if self.backend == "dense":
            return
        if method != "gptq" or group != affine_int4.GROUP_SIZE:
            raise ValueError("triton_tdequant requires affine GPTQ INT4 with groups of 128")
        if dtype != "bfloat16" or not re.fullmatch(r"cuda(?::[0-9]+)?", str(device)):
            raise ValueError("triton_tdequant requires CUDA and BF16")

    def apply(self, model, tensors, record, *, targets, graph_targets=()):
        """Only the calling model plugin selects layers and graph-safe tensor blocks."""
        method, group = record["method"], record["group"]
        if self.backend == "dense":
            return affine_int4.apply(model, tensors, record, targets=targets, method=method, group=group)
        import torch

        if model.training:
            raise ValueError("packed inference requires an evaluation model")
        decoded, _, version = affine_int4.verified_layers(
            model, tensors, record, targets=targets, method=method, group=group)
        modules = {name: model.get_submodule(name) for name in decoded}
        device = next(iter(modules.values())).weight.device
        self._check_modules(model, modules, device, method=method, group=group)
        if self.cuda_graphs:
            from .inference_graphs import GraphBlocks

            graph_targets = tuple(graph_targets)
            if any(g == n or g.startswith(n + ".") for n in modules for g in graph_targets):
                raise ValueError("graph targets must be enclosing blocks")
            graphs = GraphBlocks(model, graph_targets, device)
        try:
            from ._triton_int4 import PackedLinear
        except ImportError as exc:
            raise RuntimeError("triton_tdequant requires a Triton installation in the policy worker") from exc
        with torch.cuda.device(device):
            # Install on a fresh worker model. Release each original weight before
            # transferring the next layer so the full overlay need not coexist with it.
            for index, (name, payload) in enumerate(decoded.items()):
                replacement = PackedLinear(modules.pop(name), *payload[:3])
                if index == 0:
                    replacement.dequantize()  # Compile before the first replacement.
                parent, _, child = name.rpartition(".")
                setattr(model.get_submodule(parent), child, replacement)
            if self.cuda_graphs:
                graphs.install()
        return {"format": affine_int4.FORMAT, "method": method, "layers": len(decoded),
                "load_format": "packed_int4", "backend": self.backend, "merged_identity": version,
                "replaced_layers": len(decoded), "skipped_layers": {},
                "cuda_graphs": graphs.stats if self.cuda_graphs else None}

    def _check_modules(self, model, modules, device, *, method, group):
        import torch

        # A replacement must neither orphan a hook nor leave a dense alias live.
        def storage(t):
            return t.device, t.untyped_storage().data_ptr()

        aliases = Counter(storage(p) for _, p in model.named_parameters(remove_duplicate=False))
        aliases.update(storage(b) for _, b in model.named_buffers(remove_duplicate=False))
        for name, module in modules.items():
            w = module.weight
            self.validate(method=method, group=group, device=w.device, dtype=str(w.dtype).removeprefix("torch."))
            if (type(module) is not torch.nn.Linear or w.device != device
                    or (module.out_features, module.in_features) != tuple(w.shape)
                    or w.numel() >= 2**31 or module.training or "forward" in vars(module)
                    or (module.bias is not None and module.bias.shape != (module.out_features,))
                    or module._forward_hooks or module._forward_pre_hooks
                    or aliases[storage(w)] != 1
                    or (module.bias is not None and (module.bias.device != device or module.bias.dtype != w.dtype))):
                raise ValueError(f"unsupported or shared packed linear target: {name}")
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("triton_tdequant requires native BF16 support (SM80 or newer)")
