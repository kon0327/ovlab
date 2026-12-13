"""Portable commitments to immutable portions of a safetensors checkpoint."""

import json
import struct

import pytest

from ovlab_policy_sdk.training_errors import CheckpointBundleError
from ovlab_policy_sdk.training_support import inspect_safetensors, safetensors_fixed_sha256


def _write(path, payload=b"ABC", *, middle=(1, 2), metadata="v1"):
    header = {"__metadata__": {"version": metadata}}
    for name, offsets in (("x", [0, 1]), ("y", middle), ("z", [2, 3])):
        header[name] = {"dtype": "U8", "shape": [1], "data_offsets": offsets}
    header = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def test_mutable_value_ranges_preserve_fixed_digest(tmp_path):
    path = tmp_path / "data.safetensors"

    def digest(payload, names=("y",), **kwargs):
        _write(path, payload, **kwargs)
        return safetensors_fixed_sha256(path, mutable_names=names)

    fixed = digest(b"ABC")
    assert fixed == digest(b"A_C")
    assert fixed != digest(b"_BC")
    assert fixed != digest(b"AB_")
    assert fixed != digest(b"ABC", metadata="v2")
    assert fixed != digest(b"ABC", names=("x",))
    assert digest(b"ABC", ("z", "x")) == digest(b"_B_", ("x", "z"))


def test_mutable_ranges_require_complete_unambiguous_inventory(tmp_path):
    path = tmp_path / "data.safetensors"
    _write(path)
    assert len(inspect_safetensors(path)) == 3
    for name in ("missing", "__metadata__"):
        with pytest.raises(CheckpointBundleError, match="missing"):
            safetensors_fixed_sha256(path, mutable_names=[name])
    for middle in ((0, 2), (1, 3), (2, 2), (-1, 0), (1, True)):
        _write(path, middle=middle)
        with pytest.raises(CheckpointBundleError):
            inspect_safetensors(path)
        with pytest.raises(CheckpointBundleError):
            safetensors_fixed_sha256(path, mutable_names=["y"])
    for payload in (b"AB", b"ABCD"):
        _write(path, payload)
        with pytest.raises(CheckpointBundleError, match="payload size"):
            safetensors_fixed_sha256(path, mutable_names=["z"])
