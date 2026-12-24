"""Bounded CUDA graph replay for plugin-selected, stateless tensor blocks."""
from functools import partial
from threading import RLock


def _signature(torch, values, device):
    key = []
    storages = set()
    for value in values:
        if torch.is_tensor(value):
            if (value.device != device or value.requires_grad or value.layout != torch.strided
                    or value.is_conj() or value.is_neg()
                    or any(n > 1 and step == 0 for n, step in zip(value.shape, value.stride()))):
                return None
            storage = value.untyped_storage().data_ptr()
            if storage in storages:
                return None  # Independent static copies would lose input aliasing.
            storages.add(storage)
            key.append((tuple(value.shape), tuple(value.stride()), value.dtype))
        elif type(value) in (type(None), int, bool, float, str):
            key.append((type(value), value.hex() if type(value) is float else value))
        else:
            return None  # Mutable caches and other non-tensor state must stay eager.
    return tuple(key)


def _bindings(module):
    # CUDA graphs use the captured addresses, even after load_state_dict(assign=True)
    # or a device/dtype change. Check these without copying or reading GPU data.
    return tuple(
        (id(block), block.training, tuple(
            (name, t.data_ptr(), t.device, t.dtype, t.shape, t.stride())
            for registry in (block._parameters, block._buffers)
            for name, t in registry.items() if t is not None
        ))
        for block in module.modules()
    )


def _copy_result(torch, result):
    if torch.is_tensor(result) and result.is_cuda:
        return result.clone()
    if type(result) in (tuple, list):
        return type(result)(None if item is None else _copy_result(torch, item) for item in result)
    raise TypeError("CUDA graph blocks must return CUDA tensors or sequences thereof")


class GraphBlocks:
    """One inference stream with separate pools for independent captures. Clone outputs before another replay."""

    def __init__(self, model, names, device):
        import torch

        names = tuple(names)
        if (not names or len(set(names)) != len(names)
                or any(not name or any(name.startswith(other + ".") for other in names) for name in names)):
            raise ValueError("CUDA graphs require disjoint named tensor blocks")
        self.blocks = {name: model.get_submodule(name) for name in names}
        if len(set(self.blocks.values())) != len(names) or any(m.training for m in self.blocks.values()):
            raise ValueError("CUDA graphs require independent evaluation blocks")
        self.device = device
        self.stream = torch.cuda.current_stream(device)
        # Captures are serialized. Reusing the side stream avoids retaining a
        # separate cuBLAS workspace per stream. Each graph still owns its pool.
        self.capture_stream = torch.cuda.Stream(device=device)
        self.lock = RLock()
        self.stats = {"blocks": len(names), "graphs": 0, "replays": 0, "eager_calls": 0}

    @staticmethod
    def remove(model):
        for module in model.modules():
            forward = vars(module).get("forward")
            if isinstance(forward, partial) and forward.func is GraphBlocks._run:
                owner, _, original, cache = forward.args
                with owner.lock:
                    cache.clear()
                    if getattr(original, "__func__", None) is type(module).forward:
                        del module.forward
                    else:
                        module.forward = original

    def install(self):
        for module in self.blocks.values():
            module.forward = partial(GraphBlocks._run, self, module, module.forward, {})

    def _run(self, module, eager, cache, /, *args, **kwargs):
        import torch

        values = (*args, *kwargs.values())
        signature = _signature(torch, values, self.device)
        key = (len(args), tuple(kwargs), signature, torch.is_inference_mode_enabled())
        if (signature is None or module.training or torch.is_grad_enabled() or torch.is_autocast_enabled()
                or torch.cuda.current_stream(self.device) != self.stream):
            self.stats["eager_calls"] += 1
            return eager(*args, **kwargs)
        # Updating static inputs and cloning replay outputs must be one ordered
        # operation even when two callers submit work on the same CUDA stream.
        with self.lock, torch.cuda.device(self.device):
            if key not in cache and len(cache) >= 2:
                self.stats["eager_calls"] += 1
                return eager(*args, **kwargs)
            if key not in cache:
                static = [v.clone() if torch.is_tensor(v) else v for v in values]
                if any(torch.is_tensor(v) and v.stride() != buf.stride() for v, buf in zip(values, static)):
                    self.stats["eager_calls"] += 1
                    return eager(*args, **kwargs)
                self._capture(torch, module, eager, cache, key, static, len(args), tuple(kwargs))
            else:
                _, static, _, bindings = cache[key]
                if bindings != _bindings(module):
                    raise RuntimeError("CUDA graph block changed after capture, reload the policy")
                for buffer, value in zip(static, values):
                    if torch.is_tensor(value):
                        buffer.copy_(value)
            graph, _, output, _ = cache[key]
            graph.replay()
            self.stats["replays"] += 1
            return _copy_result(torch, output)

    def _capture(self, torch, module, eager, cache, key, static, positional, names):
        execute = partial(eager, *static[:positional], **dict(zip(names, static[positional:])))
        side = self.capture_stream
        side.wait_stream(self.stream)
        with torch.cuda.stream(side):
            for _ in range(2):
                execute()
        self.stream.wait_stream(side)
        bindings = _bindings(module)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            output = execute()
        if bindings != _bindings(module):
            raise RuntimeError("CUDA graph block changed during capture")
        cache[key] = (graph, static, output, bindings)
        self.stats["graphs"] += 1
