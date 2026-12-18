"""Read and validate safetensors checkpoints without a trainer or tensor runtime."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Collection

from .training_errors import CheckpointBundleError
from .training_identity import canonical_json


def safetensors_header(path: Path) -> tuple[dict[str, object], int]:
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise CheckpointBundleError(f"invalid safetensors header: {path.name}")
        length = struct.unpack("<Q", raw)[0]
        if length <= 0 or length > 128 * 1024 * 1024:
            raise CheckpointBundleError(f"unsafe safetensors header length: {path.name}")
        payload = stream.read(length)
    try:
        header = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointBundleError(f"invalid safetensors JSON header: {path.name}") from exc
    if not isinstance(header, dict):
        raise CheckpointBundleError(f"safetensors header must be a mapping: {path.name}")
    return header, 8 + length


def _finite_tensor_payload(path: Path, dtype: str, start: int, end: int, data_offset: int) -> bool:
    element_size = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8}.get(dtype)
    if element_size is None:
        return True
    if start < 0 or end < start or (end - start) % element_size:
        raise CheckpointBundleError(f"malformed tensor offsets in {path.name}")
    with path.open("rb") as stream:
        stream.seek(data_offset + start)
        remaining = end - start
        while remaining:
            block = stream.read(min(8 * 1024 * 1024, remaining))
            if not block:
                return False
            remaining -= len(block)
            if dtype == "F32":
                if any((value & 0x7F800000) == 0x7F800000 for (value,) in struct.iter_unpack("<I", block)):
                    return False
            elif dtype == "F64":
                if any((value & 0x7FF0000000000000) == 0x7FF0000000000000 for (value,) in struct.iter_unpack("<Q", block)):
                    return False
            elif dtype == "F16":
                if any((value & 0x7C00) == 0x7C00 for (value,) in struct.iter_unpack("<H", block)):
                    return False
            elif dtype == "BF16":
                if any((value & 0x7F80) == 0x7F80 for (value,) in struct.iter_unpack("<H", block)):
                    return False
    return True


def inspect_safetensors(path: Path) -> list[dict[str, object]]:
    header, offset = safetensors_header(path)
    tensors = []
    for name, descriptor in sorted(header.items()):
        if name == "__metadata__":
            continue
        if not isinstance(descriptor, dict):
            raise CheckpointBundleError(f"invalid tensor descriptor {name!r}")
        dtype, shape, offsets = descriptor.get("dtype"), descriptor.get("shape"), descriptor.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise CheckpointBundleError(f"incomplete tensor descriptor {name!r}")
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise CheckpointBundleError(f"invalid tensor shape {name!r}")
        start, end = offsets
        element_size = {"U8": 1, "F32": 4, "F16": 2, "BF16": 2, "F64": 8}.get(dtype)
        expected_bytes = None if element_size is None else math.prod(shape) * element_size
        if (
            type(start) is not int or type(end) is not int or not 0 <= start <= end
            or offset + end > path.stat().st_size
            or (expected_bytes is not None and end - start != expected_bytes)
            or not _finite_tensor_payload(path, dtype, start, end, offset)
        ):
            raise CheckpointBundleError(f"tensor {name!r} is malformed or non-finite")
        tensors.append({"name": name, "dtype": dtype, "shape": shape, "byte_range": [start, end]})
    if not tensors:
        raise CheckpointBundleError("adapter checkpoint contains no tensors")
    return tensors


def contiguous_payload_offset(path: Path, tensors) -> int:
    """Check that the inspected tensors cover the file exactly and return the data offset."""
    with path.open("rb") as stream:
        offset = 8 + int.from_bytes(stream.read(8), "little")
    end = 0
    for row in sorted(tensors, key=lambda x: x["byte_range"]):
        start, stop = row["byte_range"]
        if start != end:
            raise ValueError("overlap or gap in packed tensor inventory")
        end = stop
    if offset + end != path.stat().st_size:
        raise ValueError("packed tensor inventory size mismatch")
    return offset


def safetensors_fixed_sha256(path: Path, *, mutable_names: Collection[str]) -> str:
    """Bind the exact header and all bytes except the named tensors' value ranges.

    Used on already inspected artifacts. A partial update may change tensor
    values, while the layout, metadata and remaining tensors must stay fixed.
    No tensor runtime or in-memory copy of the checkpoint is required.
    """
    header, offset = safetensors_header(path)
    mutable = set(mutable_names)
    if "__metadata__" in mutable or not mutable <= header.keys():
        raise CheckpointBundleError("mutable tensor is missing from the safetensors inventory")
    spans = []
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        bounds = descriptor.get("data_offsets") if isinstance(descriptor, dict) else None
        if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) is not int for x in bounds)
                or not 0 <= bounds[0] <= bounds[1]):
            raise CheckpointBundleError(f"invalid safetensors offsets for {name!r}")
        spans.append((*bounds, name))
    digest = hashlib.sha256(canonical_json({"schema": "ovlab.fixed-tensors/v1", "mutable": sorted(mutable)}))
    with path.open("rb") as stream:
        digest.update(stream.read(offset))
        end = 0
        for start, stop, name in sorted(spans):
            if start != end:
                raise CheckpointBundleError(f"overlap or gap in safetensors payload at {name!r}")
            end = stop
            if name in mutable:
                stream.seek(offset + stop)
                continue
            remaining = stop - start
            while remaining:
                block = stream.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise CheckpointBundleError(f"truncated safetensors tensor {name!r}")
                digest.update(block)
                remaining -= len(block)
        if offset + end != os.fstat(stream.fileno()).st_size:
            raise CheckpointBundleError("safetensors payload size differs from its inventory")
    return digest.hexdigest()
