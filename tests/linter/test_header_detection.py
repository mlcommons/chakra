"""Header recognition tolerates fields from newer writers."""

from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata
from chakra.src.linter.index_builder import is_header_wire


def test_a_header_with_an_unknown_field_is_still_a_header() -> None:
    header = GlobalMetadata(version="0.0.4").SerializeToString()
    # Field 15, length-delimited, as a newer writer might add
    assert is_header_wire(header + bytes([0x7A, 0x01, 0x00]))
    # Unknown varint, fixed64 and fixed32 fields of a newer writer pass too
    assert is_header_wire(header + bytes([0x78, 0x05]))
    assert is_header_wire(header + bytes([0x79, *range(8)]))
    assert is_header_wire(header + bytes([0x7D, *range(4)]))
    # A node starts with a varint, so it is not a header
    assert not is_header_wire(bytes([0x08, 0x01]))
