"""Leonardo's asymmetric INT4 numerics and sequential calibration.

Ported from Cineca/containers/openvla-quic/calibrated_quant.py at SHA-256
f08914ad1115336233a04c3b1a77796d6e7ef2109406e1d622566ab0a2ec5526.
The model consumer supplies target names, block boundaries and clip exclusions.
"""
import math
import time

import torch

FORMAT = "int4-asym-group/v1"
METHODS = ("rtn", "gptq", "awq")


class _Stop(Exception):
    pass


def group_params(w, bits=4):
    """Asymmetric parameters per row of w [rows, columns] (one group): range includes 0 (GPTQ quantizer), scale
    rounded to float16 (the stored precision); returns float32 scale [rows, 1] and integer-valued zero [rows, 1]."""
    maxq = 2 ** bits - 1
    w = w.float()
    xmin = torch.clamp(w.min(dim=1, keepdim=True).values, max=0)
    xmax = torch.clamp(w.max(dim=1, keepdim=True).values, min=0)
    empty = (xmin == 0) & (xmax == 0)
    xmin, xmax = torch.where(empty, -torch.ones_like(xmin), xmin), torch.where(empty, torch.ones_like(xmax), xmax)
    scale = ((xmax - xmin) / maxq).half().float()
    scale = torch.where(scale > 0, scale, torch.full_like(scale, 2.0 ** -24))   # float16 underflow
    zero = torch.clamp(torch.round(-xmin / scale), 0, maxq)
    return scale, zero


def quantize_codes(w, scale, zero, bits=4):
    return torch.clamp(torch.round(w.float() / scale) + zero, 0, 2 ** bits - 1)


def groups(columns, group):
    return [(i, min(i + group, columns)) for i in range(0, columns, group)]


def rtn(w, group=128, bits=4):
    """Round to nearest; returns codes [out, in] (float, integer valued), scales [out, G], zeros [out, G]."""
    codes = torch.empty_like(w, dtype=torch.float32)
    scales, zeros = [], []
    for a, b in groups(w.shape[1], group):
        s, z = group_params(w[:, a:b], bits)
        codes[:, a:b] = quantize_codes(w[:, a:b], s, z, bits)
        scales.append(s)
        zeros.append(z)
    return codes, torch.cat(scales, 1), torch.cat(zeros, 1)


def dequantize(codes, scales, zeros, group=128, awq_scale=None):
    """Float32 weight from integer codes; expands each group's scale and zero over its columns."""
    columns = codes.shape[1]
    index = torch.arange(columns, device=codes.device) // group
    w = (codes.float() - zeros.float()[:, index]) * scales.float()[:, index]
    return w if awq_scale is None else w / awq_scale.float()[None, :]


def pack(codes):
    codes = codes.to(torch.uint8)
    if codes.shape[1] % 2:
        codes = torch.cat([codes, codes.new_zeros(codes.shape[0], 1)], 1)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


def unpack(packed, columns):
    low, high = packed & 0x0F, packed >> 4
    return torch.stack([low, high], 2).reshape(packed.shape[0], -1)[:, :columns]


# ---------------------------------------------------------------------------------------------------------- GPTQ
@torch.no_grad()
def gptq(w, hessian, group=128, bits=4, percdamp=0.01, blocksize=128):
    """GPTQ of one weight [out, in] with H [in, in] (float32); returns codes, scales, zeros and the number of dead
    input columns (H_ii = 0: the column never sees input; quantized by RTN, see below)."""
    W = w.float().clone()
    H = hessian.float().clone()
    columns = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    # Deviation from the reference (which sets W[:, dead] = 0): a column whose input was exactly zero on every
    # calibration token keeps its weight and gets plain RTN (its H row and column are zero, so no error is pushed
    # into or out of it). Late SigLIP fc2 layers have thousands of such channels (GELU output exactly 0 in bf16);
    # zeroing them would delete the weight if a channel ever fires at inference.
    H += torch.eye(columns, device=H.device) * (percdamp * torch.mean(torch.diag(H)))
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    codes = torch.zeros_like(W)
    scales = torch.zeros(W.shape[0], len(groups(columns, group)), device=W.device)
    zeros = torch.zeros_like(scales)
    scale = zero = None
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        W1, Err1, Hinv1 = W[:, i1:i2].clone(), torch.zeros_like(W[:, i1:i2]), Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            column = i1 + i
            if column % group == 0:
                # Group parameters from the error-updated weights of the whole group (reference: W after the
                # updates of earlier lazy batches, plus the updates inside this batch for the current columns).
                end = min(column + group, columns)
                current = torch.cat([W1[:, i:], W[:, i2:end]], 1) if end > i2 else W1[:, i:i + (end - column)]
                scale, zero = group_params(current, bits)
                scales[:, column // group], zeros[:, column // group] = scale[:, 0], zero[:, 0]
            q = quantize_codes(W1[:, i:i + 1], scale, zero, bits)
            codes[:, column] = q[:, 0]
            error = (W1[:, i] - ((q[:, 0] - zero[:, 0]) * scale[:, 0])) / Hinv1[i, i]
            W1[:, i:] -= error.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = error
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return codes, scales, zeros, int(dead.sum())


# ----------------------------------------------------------------------------------------------------------- AWQ
def _pad(x, group):
    pad = (-x.shape[-1]) % group
    return torch.nn.functional.pad(x, (0, pad)) if pad else x


def fake_quant(w, group=128, bits=4):
    codes, scales, zeros = rtn(w, group, bits)
    return dequantize(codes, scales, zeros, group)


@torch.no_grad()
def awq_scales(weights, x_mean, tokens, group=128, bits=4, grid=20):
    """Best AWQ scale [in] for layers [out_l, in] sharing the input; tokens [T, in] float32 samples of the input."""
    w_all = torch.cat([w.float() for w in weights], 0)
    padded = _pad(w_all.abs(), group).reshape(w_all.shape[0], -1, group)
    w_scale = (padded / (padded.amax(dim=2, keepdim=True) + 1e-6)).reshape(w_all.shape[0], -1)[:, :w_all.shape[1]]
    w_mean = w_scale.mean(0)
    reference = [tokens @ w.float().t() for w in weights]
    # Deviation from AutoAWQ: channels whose input is exactly zero on every calibration token (x_mean = 0) get s = 1
    # (plain RTN) and do not enter the normalization; AutoAWQ would give them s = 1e-4, which rounds their weights to 0.
    live = x_mean > 0
    best, best_error, history = None, float("inf"), []
    for i in range(grid):
        ratio = i / grid
        s = (x_mean.pow(ratio) / (w_mean.pow(1 - ratio) + 1e-4)).clamp(min=1e-4)
        s = s / (s[live].max() * s[live].min()).sqrt()
        s = torch.where(live, s, torch.ones_like(s))
        error = 0.0
        for w, ref in zip(weights, reference):
            wq = fake_quant(w.float() * s[None, :], group, bits) / s[None, :]
            error += float(((tokens @ wq.t() - ref) ** 2).sum())
        error /= sum(r.numel() for r in reference)
        history.append(error)
        if error < best_error:
            best, best_error, best_ratio = s.clone(), error, ratio
    return best, {"ratio": best_ratio, "error": best_error, "error_ratio0": history[0], "grid": history,
                  "dead_channels": int((~live).sum())}


@torch.no_grad()
def awq_clip(w, tokens, group=128, bits=4, grid=20, max_shrink=0.5, sample=512, oc_batch=256):
    """Clipping thresholds [out, G] minimizing the group-wise output error (AutoAWQ auto_clip): w [out, in] in the
    scaled domain, tokens [T, in] scaled inputs (subsampled to `sample` tokens with a stride)."""
    x = tokens[::max(1, tokens.shape[0] // sample)][:sample].float()
    x = _pad(x, group).reshape(x.shape[0], -1, group)                      # [T, G, g]
    wp = _pad(w.float(), group).reshape(w.shape[0], -1, group)              # [O, G, g]
    best_max = torch.empty(w.shape[0], wp.shape[1], device=w.device)
    for o in range(0, w.shape[0], oc_batch):
        wb = wp[o:o + oc_batch]
        reference = torch.einsum("ogk,tgk->otg", wb, x)
        original_max = wb.abs().amax(dim=2, keepdim=True)                   # [o, G, 1]
        best_error = torch.full(reference.shape[::2], float("inf"), device=w.device)   # [o, G]
        chosen = original_max[..., 0].clone()
        for i in range(int(max_shrink * grid)):
            max_val = original_max * (1 - i / grid)
            clipped = torch.max(torch.min(wb, max_val), -max_val)
            scale, zero = group_params(clipped.reshape(-1, group), bits)
            q = ((quantize_codes(clipped.reshape(-1, group), scale, zero, bits) - zero) * scale).reshape(wb.shape)
            error = ((torch.einsum("ogk,tgk->otg", q, x) - reference) ** 2).mean(dim=1)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            chosen = torch.where(better, max_val[..., 0], chosen)
        best_max[o:o + oc_batch] = chosen
    return best_max


def clip_weight(w, max_val, group=128):
    m = max_val.repeat_interleave(group, dim=1)[:, :w.shape[1]]
    return torch.max(torch.min(w.float(), m), -m)


@torch.no_grad()
def execution_order(model, names, run_one, block_of):
    """Linears in the order a forward pass executes them, grouped by shared input tensor; raises if a Linear runs
    twice. Returns (input groups [[name, ...], ...] in execution order, unused names)."""
    seen, hooks = [], []   # (name, input tensor): the inputs are held, so tensor identity is unambiguous
    for name in names:
        def pre(module, args, name=name):
            seen.append((name, args[0]))
        hooks.append(model.get_submodule(name).register_forward_pre_hook(pre))
    try:
        run_one(0)
    finally:
        for h in hooks:
            h.remove()
    order = [n for n, _ in seen]
    if len(order) != len(set(order)):
        raise ValueError("A Linear runs more than once per forward pass; the driver assumes one call")
    grouped = []
    for name, x in seen:
        if grouped and grouped[-1][-1][1] is x and block_of(grouped[-1][-1][0]) == block_of(name):
            grouped[-1].append((name, x))
        else:
            grouped.append([(name, x)])
    result = [[n for n, _ in g] for g in grouped]
    del seen, grouped
    return result, [n for n in names if n not in set(order)]


class _Collector:
    """Statistics of one input group's input over the calibration samples."""

    def __init__(self, method, columns, device, tokens_per_sample, generator):
        self.method, self.tokens, self.count = method, tokens_per_sample, 0
        self.generator = generator
        if method == "gptq":
            self.hessian = torch.zeros(columns, columns, device=device)
        else:
            self.abs_sum = torch.zeros(columns, device=device)
            self.samples = []

    def add(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        if self.method == "gptq":
            # running mean of 2 X^T X (reference add_batch)
            self.hessian *= self.count / (self.count + n)
            x = math.sqrt(2.0 / (self.count + n)) * x
            self.hessian += x.t() @ x
        else:
            self.abs_sum += x.abs().sum(0)
            pick = torch.randperm(n, generator=self.generator)[:self.tokens].to(x.device)
            self.samples.append(x[pick])
        self.count += n


@torch.no_grad()
def calibrate(model, run_one, samples, method, *, targets, block_of, skip_clip=(),
              group=128, bits=4, tokens_per_sample=32, seed=0, log=print):
    """Quantize selected linears in a working model and return a packed tensor map.

    The consumer supplies targets, block membership, clip exceptions and ordered
    forward passes. Shared-input linears are detected from those passes.
    """
    if method not in METHODS:
        raise ValueError(method)
    started = time.time()
    names = tuple(targets)
    if not names or len(set(names)) != len(names):
        raise ValueError("quantization targets must be nonempty and unique")
    if method != "rtn" and (type(samples) is not int or samples < 1):
        raise ValueError("calibrated quantization requires at least one sample")
    for name in names:
        if type(model.get_submodule(name)) is not torch.nn.Linear:
            raise ValueError(f"asymmetric quantization requires a plain linear target: {name}")
    norms = {n: float(model.get_submodule(n).weight.float().norm()) for n in names}
    input_groups, unused = execution_order(model, names, run_one, block_of) if method != "rtn" else ([[n] for n in names], [])
    tensors, layers, generator = {}, {}, torch.Generator().manual_seed(seed)
    final = {}   # AWQ: weights replaced only at the end (inputs from the unquantized model)

    def store(name, codes, scales, zeros, awq_scale=None, extra=None):
        module = model.get_submodule(name)
        w = module.weight
        deq = dequantize(codes, scales, zeros, group, awq_scale)
        tensors[name + ".qweight"] = pack(codes).cpu()
        tensors[name + ".scales"] = scales.half().cpu()
        tensors[name + ".zeros"] = zeros.to(torch.uint8).cpu()
        if awq_scale is not None:
            tensors[name + ".awq_scale"] = awq_scale.float().cpu().clone()   # one copy per layer (safetensors)
        layers[name] = {"shape": list(w.shape), "merged_weight_norm": norms[name],
                        "relative_error": (float((deq - w.float()).norm() / w.float().norm()) if norms[name] else 0.0),
                        **(extra or {})}
        if method == "awq":
            final[name] = deq.to(w.dtype).cpu()
        else:
            w.copy_(deq.to(w.dtype))

    if method == "rtn":
        for name in names:
            w = model.get_submodule(name).weight
            store(name, *rtn(w, group, bits))
    else:
        # GPTQ: one pass per input group (sequential); AWQ: one pass per block (inputs from the unquantized model).
        if method == "gptq":
            units = [[g] for g in input_groups]
        else:
            units, current = [], None
            for g in input_groups:
                if current is None or block_of(g[0]) != block_of(current[-1][0]):
                    current = []
                    units.append(current)
                current.append(g)
        for u, unit in enumerate(units):
            collectors, hooks = {}, []
            stop_at = unit[-1][0]
            for g in unit:
                columns = model.get_submodule(g[0]).in_features
                collectors[g[0]] = _Collector(method, columns, model.get_submodule(g[0]).weight.device,
                                              tokens_per_sample, generator)

                def pre(module, args, key=g[0]):
                    collectors[key].add(args[0])
                    if key == stop_at:
                        raise _Stop
                hooks.append(model.get_submodule(g[0]).register_forward_pre_hook(pre))
            try:
                for i in range(samples):
                    try:
                        run_one(i)
                    except _Stop:
                        pass
            finally:
                for h in hooks:
                    h.remove()
            for g in unit:
                c = collectors[g[0]]
                if not c.count:
                    raise ValueError(f"calibration samples did not execute target {g[0]}")
                if method == "gptq":
                    for name in g:
                        w = model.get_submodule(name).weight
                        codes, scales, zeros, dead = gptq(w, c.hessian, group, bits)
                        store(name, codes, scales, zeros, extra={"dead_columns": dead, "tokens": c.count})
                else:
                    tokens = torch.cat(c.samples, 0)
                    x_mean = c.abs_sum / c.count
                    if not torch.any(x_mean > 0):
                        for name in g:
                            store(name, *rtn(model.get_submodule(name).weight, group, bits),
                                  extra={"dead_columns": x_mean.numel(), "tokens": c.count, "all_inputs_zero": True})
                        continue
                    weights = [model.get_submodule(n).weight for n in g]
                    s, search = awq_scales(weights, x_mean, tokens, group, bits)
                    for name, w in zip(g, weights):
                        scaled = w.float() * s[None, :]
                        clipped = name not in skip_clip
                        if clipped:
                            scaled = clip_weight(scaled, awq_clip(scaled, tokens / s[None, :], group, bits), group)
                        codes, scales, zeros = rtn(scaled, group, bits)
                        store(name, codes, scales, zeros, awq_scale=s,
                              extra={"awq_ratio": search["ratio"], "awq_error": search["error"],
                                     "awq_error_ratio0": search["error_ratio0"], "clipped": clipped,
                                     "dead_columns": search["dead_channels"],
                                     "tokens": c.count, "search_tokens": tokens.shape[0]})
                del c
            del collectors
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            if (u + 1) % 10 == 0 or u + 1 == len(units):
                log("%s unit %d/%d (%s) %.0f s" % (method, u + 1, len(units), block_of(stop_at), time.time() - started))
        for name in unused:
            w = model.get_submodule(name).weight
            store(name, *rtn(w, group, bits), extra={"unused": True})
        for name, deq in final.items():
            model.get_submodule(name).weight.copy_(deq.to(model.get_submodule(name).weight.device))
    record = {"format": FORMAT, "method": method, "bits": bits, "group": group, "samples": samples,
              "tokens_per_sample_awq": tokens_per_sample if method == "awq" else None, "seed": seed,
              "unused": unused, "input_groups": input_groups,
              "layers": layers, "seconds": round(time.time() - started, 1)}
    if method == "gptq":
        record["gptq"] = {"percdamp": 0.01, "blocksize": 128, "desc_act": False, "sequential": "input group",
                          "dead_columns": "rtn (reference: zero)"}
    if method == "awq":
        record["awq"] = {"grid": 20, "max_shrink": 0.5, "clip_sample_tokens": 512, "duo_scaling": True,
                         "objective": "summed output MSE of the input group", "inputs": "unquantized model",
                         "dead_channels": "s = 1 (AutoAWQ: s = 1e-4)"}
    return tensors, record


def decode_layer(tensors, name, shape, group, *, awq):
    """Validate packed geometry and return codes and stored affine parameters."""
    rows, columns = shape
    expected = {
        "qweight": (torch.uint8, (rows, (columns + 1) // 2)),
        "scales": (torch.float16, (rows, (columns + group - 1) // group)),
        "zeros": (torch.uint8, (rows, (columns + group - 1) // group)),
    }
    if awq:
        expected["awq_scale"] = (torch.float32, (columns,))
    payload = {}
    for kind, (dtype, dimensions) in expected.items():
        value = tensors.get(f"{name}.{kind}")
        if not isinstance(value, torch.Tensor) or value.dtype != dtype or value.shape != dimensions:
            raise ValueError(f"invalid {kind} for asymmetric weight {name}")
        payload[kind] = value
    scales, zeros, packed = payload["scales"], payload["zeros"], payload["qweight"]
    channel_scale = payload.get("awq_scale")
    if (not torch.isfinite(scales).all() or (scales <= 0).any() or (zeros > 15).any()
            or (columns % 2 and (packed[:, -1] >> 4).any())
            or (channel_scale is not None and (not torch.isfinite(channel_scale).all() or (channel_scale <= 0).any()))):
        raise ValueError(f"invalid affine values for asymmetric weight {name}")
    return packed, scales, zeros, channel_scale


def _awq_layer(record, layer):
    return record["method"] == "awq" and not (layer.get("unused") or layer.get("all_inputs_zero"))


@torch.no_grad()
def apply(model, tensors, record, *, targets, method, group):
    """Apply a verified payload to a compatible merged base using dense weights."""
    if (record.get("format") != FORMAT or record.get("method") != method
            or record.get("bits") != 4 or record.get("group") != group):
        raise ValueError("asymmetric artifact differs from the selected format or settings")
    layers = record.get("layers", {})
    targets = tuple(targets)
    if not layers or len(layers) != len(targets) or set(layers) != set(targets):
        raise ValueError("asymmetric artifact does not cover the expected targets")
    expected_keys = set()
    decoded = {}
    dtypes = set()
    for name in targets:
        layer = layers[name]
        weight = model.get_submodule(name).weight
        dtypes.add(weight.dtype)
        norm = float(weight.float().norm())
        expected = layer.get("merged_weight_norm")
        if (list(weight.shape) != layer.get("shape") or type(expected) not in {float, int}
                or not math.isfinite(norm) or not math.isfinite(expected) or expected < 0
                or abs(norm - expected) > 1e-5 * expected):
            raise ValueError(f"asymmetric artifact was calibrated on a different merged weight: {name}")
        awq = _awq_layer(record, layer)
        expected_keys.update(f"{name}.{kind}" for kind in ("qweight", "scales", "zeros"))
        if awq:
            expected_keys.add(f"{name}.awq_scale")
        decoded[name] = decode_layer(tensors, name, weight.shape, group, awq=awq)
    if set(tensors) != expected_keys:
        raise ValueError("asymmetric artifact contains unexpected weight tensors")
    for name, payload in decoded.items():
        weight = model.get_submodule(name).weight
        packed, scales, zeros, channel_scale = (None if item is None else item.to(weight.device) for item in payload)
        codes = unpack(packed, weight.shape[1])
        weight.copy_(dequantize(codes, scales, zeros, group, channel_scale).to(weight.dtype))
    load_format = "dequantized_bf16" if dtypes == {torch.bfloat16} else "dequantized_dense"
    return {"format": FORMAT, "method": method, "layers": len(layers), "load_format": load_format}
