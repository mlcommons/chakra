"""Shared fixtures: small, valid host traces built in code, so each test can change exactly one thing."""

import copy
import io
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.host_trace.names import CORE_ATTRS, KERNEL_ATTRS, PROCESS_ANNOTATION, THREAD_ANNOTATION
from chakra.src.third_party.utils.protolib import decodeMessage, openFileRd

SCHEMA = "1.1.1-chakra.0.0.4"


def host_node(node_id: int, name: str, parent: int, *, cat: Optional[str] = None, **extra: Any) -> Dict[str, Any]:
    """Return one valid node of schema 1.1.1: every core and kernel attribute, inputs and outputs with strides."""
    io = {"values": [[1, 2, 0, 4, 4, "cpu"]], "shapes": [[2, 2]], "types": ["Tensor(float)"], "strides": [[2, 1]]}
    attrs: List[Dict[str, Any]] = [
        {"name": a, "type": "uint64", "value": node_id} for a in CORE_ATTRS if a != "op_schema"
    ]
    attrs.append({"name": "op_schema", "type": "string", "value": f"aten::{name}"})
    attrs += [{"name": a, "type": "string", "value": ""} for a in KERNEL_ATTRS]
    node = {
        "id": node_id,
        "name": name,
        "ctrl_deps": parent,
        "inputs": copy.deepcopy(io),
        "outputs": copy.deepcopy(io),
        "attrs": attrs,
    }
    if cat is not None:
        node["cat"] = cat
    node.update(extra)
    return node


def host_trace_data(nodes: Optional[List[Dict[str, Any]]] = None, **top: Any) -> Dict[str, Any]:
    """Return a valid host trace: a process root (1), a thread root (2), two ops (3, 4) and a GPU kernel (5)."""
    if nodes is None:
        nodes = [
            host_node(1, PROCESS_ANNOTATION, 1),
            host_node(2, THREAD_ANNOTATION, 1),
            host_node(3, "linear", 2),
            host_node(4, "addmm", 3),
            host_node(5, "gemm_kernel", 4, cat="kernel"),
        ]
    data = {
        "schema": SCHEMA,
        "pid": 1234,
        "time": "2026-01-01 00:00:00",
        "start_ts": 1000,
        "finish_ts": 2000,
        "nodes": nodes,
    }
    data.update(top)
    return data


@pytest.fixture
def make_trace_data() -> Callable[..., Dict[str, Any]]:
    """Build a valid host trace as a dict (see host_trace_data); tests change one thing in it."""
    return host_trace_data


@pytest.fixture
def make_node() -> Callable[..., Dict[str, Any]]:
    """Build one valid node as a dict (see host_node)."""
    return host_node


class FakeTTY(io.StringIO):
    """A text stream that says it is a terminal, so the progress line writes to it."""

    def isatty(self) -> bool:
        return True


@pytest.fixture
def tty() -> FakeTTY:
    """Return an empty FakeTTY."""
    return FakeTTY()


def kineto_event(
    name: str = "op",
    *,
    cat: str = "cpu_op",
    ph: str = "X",
    ts: int = 0,
    dur: int = 10,
    tid: Optional[int] = 1,
    external_id: Optional[int] = None,
    ev_idx: Optional[int] = None,
    rf_id: Optional[int] = None,
    stream: Optional[int] = None,
    correlation: Optional[int] = None,
    pg_name: Optional[str] = None,
    event_id: Optional[int] = None,
    extra_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    args: Dict[str, Any] = {}
    if external_id is not None:
        args["External id"] = external_id
    if ev_idx is not None:
        args["Ev Idx"] = ev_idx
    if rf_id is not None:
        args["Record function id"] = rf_id
    if stream is not None:
        args["stream"] = stream
    if correlation is not None:
        args["correlation"] = correlation
    if pg_name is not None:
        args["Process Group Name"] = pg_name
    if extra_args:
        args.update(extra_args)

    event: Dict[str, Any] = {"cat": cat, "name": name, "ph": ph, "ts": ts, "dur": dur, "tid": tid, "args": args}
    if event_id is not None:
        event["id"] = event_id
    return event


@pytest.fixture
def make_kineto_event() -> Callable[..., Dict[str, Any]]:
    return kineto_event


def decode_et_messages(path: Path) -> Tuple[GlobalMetadata, List[ChakraNode]]:
    et = openFileRd(str(path))
    try:
        metadata = GlobalMetadata()
        assert decodeMessage(et, metadata), f"{path}: missing GlobalMetadata"
        nodes: List[ChakraNode] = []
        node = ChakraNode()
        while decodeMessage(et, node):
            nodes.append(node)
            node = ChakraNode()
    finally:
        et.close()
    return metadata, nodes


@pytest.fixture
def decode_et() -> Callable[[Path], Tuple[GlobalMetadata, List[ChakraNode]]]:
    return decode_et_messages
