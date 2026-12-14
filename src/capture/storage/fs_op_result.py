# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Fold each fs call's result marker into the span of that call.

An fs call is captured as a span that encloses it (``storage_op_call``), so the node's
timing is the call's own. A call whose byte count is known only after it returns
(read, write, pread, pwrite) also emits a zero-duration result marker inside the span,
``storage_op|storage_level=fs|fs_op=result|size_bytes=N``: a record_function name is fixed
at entry, so the span cannot carry it. The trace contract is ONE node per call, the span
with ``size_bytes``. The two records join on the marker's ctrl parent.

A call that raised emits no result, and its span stays without ``size_bytes``.
"""

from __future__ import annotations

from ._patterns import KIND_STORAGE, encode, parse

RESULT_FS_OP = "result"


def fold_fs_op_results(nodes: list[dict]) -> int:
    """
    Fold each result marker into its parent span, in place.

    Append each result marker's ``size_bytes`` to its parent span's name and delete
    the marker. Returns the number of calls folded.

    Raises ValueError on a result marker without ``size_bytes``, with fields besides
    ``storage_level``/``fs_op``/``size_bytes``, whose ctrl parent is not an fs storage_op,
    whose parent already carries ``size_bytes``, that shares its parent with another
    result marker, or that other nodes reference as their ctrl parent.
    """
    by_id = {node["id"]: node for node in nodes}
    result_by_span_id: dict[int, tuple[dict, str]] = {}
    for node in nodes:
        parsed = parse(node.get("name", ""))
        if parsed is None or parsed[0] != KIND_STORAGE or parsed[1].get("fs_op") != RESULT_FS_OP:
            continue
        fields = parsed[1]
        if set(fields) != {"storage_level", "fs_op", "size_bytes"}:
            raise ValueError(
                f"fs result marker {node['id']} must carry exactly storage_level, fs_op and "
                f"size_bytes: {node['name']!r}"
            )
        span = by_id.get(node.get("ctrl_deps"))
        span_parsed = parse(span.get("name", "")) if span is not None else None
        if span_parsed is None or span_parsed[0] != KIND_STORAGE or span_parsed[1].get("storage_level") != "fs":
            raise ValueError(
                f"fs result marker {node['id']} is not nested in an fs storage_op: its ctrl parent is "
                f"{span['name'] if span is not None else node.get('ctrl_deps')!r}"
            )
        assert span is not None  # span_parsed is None when span is None, and that case raised above
        if "size_bytes" in span_parsed[1]:
            raise ValueError(f"fs result marker {node['id']}'s span {span['id']} already has size_bytes")
        if span["id"] in result_by_span_id:
            raise ValueError(
                f"fs span {span['id']} has two result markers: "
                f"nodes {result_by_span_id[span['id']][0]['id']} and {node['id']}"
            )
        result_by_span_id[span["id"]] = (node, fields["size_bytes"])

    marker_ids = {marker["id"] for marker, _ in result_by_span_id.values()}
    for node in nodes:
        if node.get("ctrl_deps") in marker_ids:
            raise ValueError(f"node {node['id']} is a ctrl child of fs result marker {node['ctrl_deps']}")

    for span_id, (_marker, size_bytes) in result_by_span_id.items():
        span = by_id[span_id]
        span_parsed = parse(span["name"])
        assert span_parsed is not None  # the span name parsed when its result was collected
        span["name"] = encode(KIND_STORAGE, **span_parsed[1], size_bytes=size_bytes)

    nodes[:] = [node for node in nodes if node["id"] not in marker_ids]
    return len(result_by_span_id)
