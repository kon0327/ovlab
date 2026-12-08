from array import array

import pytest

from ovlab_policy_sdk.quantization import QuantizedLinearLayout, pack_codes, unpack_codes


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_symmetric_codes_round_trip_across_byte_boundaries(bits):
    bound = (1 << (bits - 1)) - 1
    codes = array("b", (-bound, -1, 0, 1, bound, 0, -bound))
    payload = pack_codes(iter(codes), bits=bits, count=len(codes))
    assert len(payload) == (bits * len(codes) + 7) // 8
    assert unpack_codes(payload, bits=bits, count=len(codes)) == codes


def test_packed_codes_have_a_fixed_bit_order_and_padding():
    expected = b"\x3d\x06"
    assert pack_codes([-3, -1, 0, 3], bits=3, count=4) == expected
    assert list(unpack_codes(expected, bits=3, count=4)) == [-3, -1, 0, 3]
    assert pack_codes([], bits=4, count=0) == b""
    with pytest.raises(ValueError, match="padding bits"):
        unpack_codes(b"\x3d\x16", bits=3, count=4)
    with pytest.raises(ValueError, match="reserved symmetric INT3 code"):
        unpack_codes(b"\x04", bits=3, count=1)
    with pytest.raises(ValueError, match="payload length"):
        unpack_codes(b"\x3d", bits=3, count=4)


def test_packing_requires_the_declared_count_and_symmetric_integer_codes():
    for codes in ([1], [1, 1, 1]):
        with pytest.raises(ValueError, match="declared count"):
            pack_codes(codes, bits=3, count=2)
    with pytest.raises(ValueError, match="outside the symmetric INT3 range"):
        pack_codes([-4], bits=3, count=1)
    with pytest.raises(ValueError, match="must be integers"):
        pack_codes([1.5], bits=3, count=1)
    with pytest.raises(ValueError, match="quantization bits"):
        pack_codes([1], bits=5, count=1)


def test_quantized_linear_layout_validates_metadata_and_accounts_for_real_payload():
    layout = QuantizedLinearLayout(2, 128, bits=4, group_size=128)
    assert QuantizedLinearLayout.from_document(layout.canonical()) == layout
    assert layout.byte_accounting() == {
        "code_bytes": 128, "scale_bytes": 4, "bias_bytes": 0, "payload_bytes": 132,
        "bf16_bytes": 512, "ratio_to_bf16": 132 / 512, "bits_per_weight": 4.125,
    }
    unaligned = QuantizedLinearLayout(3, 3, bits=3, has_bias=True)
    assert unaligned.byte_accounting()["code_bytes"] == 4
    assert unaligned.byte_accounting()["bias_bytes"] == 6
    assert unaligned.byte_accounting()["payload_bytes"] == 16
    assert unaligned.unpack(unaligned.pack([0] * 9)) == array("b", [0] * 9)
    with pytest.raises(ValueError, match="group size"):
        QuantizedLinearLayout.from_document({**layout.canonical(), "group_size": 3})
    with pytest.raises(ValueError, match="dimensions"):
        QuantizedLinearLayout.from_document({**layout.canonical(), "shape": [True, 16]})
    with pytest.raises(ValueError, match="unsupported"):
        QuantizedLinearLayout.from_document({**layout.canonical(), "schema_version": "unknown"})
