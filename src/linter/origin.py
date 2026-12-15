"""
Where a trace came from, inferred once from its content.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections.abc import Container
from enum import Enum


class TraceOrigin(Enum):
    """How a trace was produced; captured and generated traces carry different facts."""

    PYTORCH = "pytorch"  # nodes carry attributes that only the PyTorch converter writes
    CAPTURED = "captured"  # a metadata header or device streams, but no PyTorch markers
    SYNTHETIC = "synthetic"  # generated: no capture markers and no device data


# Attributes that only PyTorch-derived traces carry
PYTORCH_MARKERS = ("rf_id", "tid")

# Header attributes that a converter writes into generated traces too
GENERATED_HEADER_ATTRS = frozenset({"version", "schema", "input_file"})

# Attribute of a node that ran on a device stream
STREAM_ATTR = "stream"


def infer_origin(attr_names: Container[str], has_header: bool) -> TraceOrigin:
    """Infer the origin from the attribute names seen on any node and the header."""
    if any(name in attr_names for name in PYTORCH_MARKERS):
        return TraceOrigin.PYTORCH
    if has_header or STREAM_ATTR in attr_names:
        return TraceOrigin.CAPTURED
    return TraceOrigin.SYNTHETIC
