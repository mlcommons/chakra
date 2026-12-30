"""MetadataRules judges readability, node types, and the header."""

from itertools import product

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, NodeType
from chakra.src.host_trace.errors import HostTraceError
from chakra.src.linter.index_builder import IndexBuilder
from chakra.src.linter.metadata_rules import MetadataRules
from families import node, run, write_trace

TIMES = (None, 5, 10, "late")  # start_ts or finish_ts: absent, early, late, text
# The header tests leave out the integrity rules MET009 to MET014
INTEGRITY = frozenset({"MET009", "MET010", "MET011", "MET012", "MET013", "MET014"})
# The integrity tests leave out the header rules MET001 to MET008
HEADER = frozenset(f"MET00{n}" for n in range(1, 9))
KNOWN = sorted(NodeType.DESCRIPTOR.values_by_number)[:3]
UNKNOWN = (97, 98)
ATTR_RULES = MetadataRules.METADATA_ATTRS
ALL_RULES = {"MET001", "MET002", "MET003", "MET004", "MET007"}  # inverted header


def header(version: bool, present: tuple[bool, ...], start, finish) -> dict[str, object]:
    """Build a header with the chosen attributes and timestamps."""
    out: dict[str, object] = {n: 1 for n, on in zip(ATTR_RULES.values(), present, strict=True) if on}
    out.pop("start_ts", None)
    out.pop("finish_ts", None)
    if start is not None:
        out["start_ts"] = start
    if finish is not None:
        out["finish_ts"] = finish
    if version:
        out["version"] = "0.0.4"
    return out


def hits_of(head: dict[str, object], pytorch: bool) -> dict[str, dict]:
    """Run the family on a trace with or without PyTorch-only attributes."""
    nodes = [node(1, rf_id=1)] if pytorch else [node(1)]
    hits, _ = run(MetadataRules(INTEGRITY), nodes, head)
    return {h.rule: h.values for h in hits}


def test_every_header_matches_the_spec() -> None:
    for version, present in product((False, True), product((False, True), repeat=len(ATTR_RULES))):
        for start, finish, pytorch in product(TIMES, TIMES, (False, True)):
            head = header(version, present, start, finish)
            want: dict[str, dict] = {}
            # MET001: info; the version is optional, and the PyTorch converter never writes it
            if not version and not pytorch:
                want["MET001"] = {}
            # MET002 to MET006: one rule per converter attribute; PyTorch only
            if pytorch:
                want |= {r: {"name": n} for r, n in ATTR_RULES.items() if n not in head}
            # MET007: finish_ts precedes start_ts; both must be numbers
            start_ts, finish_ts = head.get("start_ts"), head.get("finish_ts")
            if pytorch and isinstance(start_ts, int) and isinstance(finish_ts, int) and finish_ts < start_ts:
                want["MET007"] = {"start": start_ts, "finish": finish_ts}
            assert hits_of(head, pytorch) == want, head


def test_schema_check_matches_the_converter() -> None:
    """MET008 accepts exactly the schemas that the converter accepts."""
    from chakra.src.host_trace.versions import FORMAT_CHANGES, check_supported, parse_schema

    samples = ["1.0.2-chakra.0.0.4", "1.0.3-chakra.0.0.4", "1.1.1-chakra.1.0.0", "1.1.1", "9.9.9-chakra.0.0.4"]
    samples += ["1.0.1-chakra.0.0.4", "0.0.1", "garbage", ""]
    for text in samples:
        try:
            check_supported(parse_schema(text))
            accepted = True
        except HostTraceError:
            accepted = False
        assert MetadataRules.schema_supported(text) == accepted, text
    assert all(MetadataRules.schema_supported(".".join(map(str, c.version))) for c in FORMAT_CHANGES)


def test_unsupported_schema_is_reported_on_pytorch_traces_only() -> None:
    bad: dict[str, object] = {"version": "0.0.4", "schema": "1.0.1-chakra.0.0.4"}
    for schema in ("1.0.2-chakra.0.0.4", "1.1.1-chakra.1.0.0", "9.9.9-chakra.0.0.4"):
        assert "MET008" not in hits_of({**bad, "schema": schema}, pytorch=True)
    assert hits_of(bad, pytorch=True)["MET008"] == {"value": "1.0.1-chakra.0.0.4"}
    assert "MET008" not in hits_of(bad, pytorch=False)


# --- Integrity rules MET009 to MET013 ---


def test_every_mix_of_known_and_unknown_types_matches_the_spec() -> None:
    for types in product((*KNOWN, *UNKNOWN), repeat=3):
        hits, _ = run(MetadataRules(HEADER), [node(i, t) for i, t in enumerate(types, 1)])
        got = {h.values["type"]: (h.values["count"], h.ids) for h in hits if h.rule == "MET011"}
        # MET011: each type the schema does not define, with its node count
        want = {
            t: (types.count(t), [i for i, x in enumerate(types, 1) if x == t]) for t in set(types) if t in (*UNKNOWN, 0)
        }
        assert got == want, types


def test_unknown_type_sample_ids_keep_first_two_then_latest() -> None:
    hits, _ = run(MetadataRules(HEADER), [node(i, 97) for i in range(1, 7)])
    assert hits[0].ids == [1, 2, 6]


def test_disabled_integrity_rule_emits_nothing() -> None:
    hits, _ = run(MetadataRules(HEADER | {"MET011"}), [node(1, 97)])
    assert [h.rule for h in hits] == ["MET012", "MET013"]


def test_empty_trace_reports_met010() -> None:
    hits, _ = run(MetadataRules(HEADER), [])
    assert [(h.rule, h.values) for h in hits] == [("MET010", {"count": 0})]


def test_nonempty_trace_reports_its_count_not_met010() -> None:
    hits, _ = run(MetadataRules(HEADER), [node(1)])
    assert [(h.rule, h.values) for h in hits if h.rule == "MET012"] == [("MET012", {"count": 1})]


def test_type_counts_list_every_type_most_frequent_first() -> None:
    nodes = [node(1, COMP_NODE), node(2, COMP_NODE), node(3, 97)]
    hits, _ = run(MetadataRules(HEADER | {"MET011", "MET012"}), nodes)
    assert [(h.rule, h.values) for h in hits] == [
        ("MET013", {"type": "COMP_NODE", "count": 2}),
        ("MET013", {"type": "97", "count": 1}),
    ]


def test_unreadable_file_reports_met009_not_met010(tmp_path) -> None:
    index = IndexBuilder(tmp_path / "missing.et", families=[MetadataRules(HEADER)]).build()
    hits = MetadataRules(HEADER).finish(index)
    assert [h.rule for h in hits] == ["MET009"]
    assert isinstance(hits[0].values["error"], Exception)


@pytest.mark.parametrize("cut", [4, 20])
def test_a_trace_cut_inside_a_node_reports_met009(tmp_path, cut) -> None:
    whole = write_trace(tmp_path / "whole.et", [node(1), node(2), node(3)])
    short = tmp_path / "short.et"
    short.write_bytes(whole.read_bytes()[:-cut])
    index = IndexBuilder(short, families=[MetadataRules(HEADER)]).build()
    assert [h.rule for h in MetadataRules(HEADER).finish(index)] == ["MET009"]


def test_a_trace_without_capture_evidence_reads_as_generated() -> None:
    hits, _ = run(MetadataRules(frozenset(f"MET0{n:02d}" for n in range(1, 14))), [node(1)], {})
    assert [h.rule for h in hits] == ["MET014"]
    for evidence in (node(1, rf_id=1), node(1, stream=0)):
        hits, _ = run(MetadataRules(frozenset(f"MET0{n:02d}" for n in range(1, 14))), [evidence], {})
        assert hits == []
