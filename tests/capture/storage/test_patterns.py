# Copyright (c) 2026 Keysight Technologies, Inc.

import pytest
from chakra.src.capture.storage import storage_pass
from chakra.src.capture.storage._patterns import _KNOWN_KINDS, encode, parse
from hypothesis import example, given
from hypothesis import strategies as st

_KINDS = st.sampled_from(_KNOWN_KINDS)
_KEYS = st.text(min_size=1).filter(lambda key: "|" not in key and "=" not in key)
# st.text() almost never draws an escape. The second branch builds values from the pieces of the escape grammar.
_VALUES = st.one_of(
    st.text(),
    st.lists(st.sampled_from(["%", "%7C", "%25", "|", "=", "7C", "25", "a", "é", ""])).map("".join),
)
# A name with no field has no '|', so parse does not read it. Each case has one field or more.
_FIELDS = st.dictionaries(_KEYS, _VALUES, min_size=1, max_size=5)
_EDGE_VALUES = ["%7C", "%25", "a|b", "%257C", ""]


def _with_edge_values(test):
    """Add an explicit example for each edge value to a test that takes `kind` and `fields`."""
    for value in _EDGE_VALUES:
        test = example(kind="storage_op", fields={"k": value})(test)
    return test


def _known_kind_names():
    """Draw a name that has a known head and parts that are hard to parse."""
    parts = st.lists(st.sampled_from(["=", "|", "%7C", "%25", "a", "k=v", "k="]), max_size=8).map("".join)
    return st.builds(lambda kind, rest: f"{kind}|{rest}", _KINDS, parts)


_BAD_KEYS = st.one_of(
    st.just(""),
    st.tuples(st.text(), st.sampled_from("|="), st.text()).map("".join),
)


def test_encode_storage_op_includes_keys_in_order():
    assert encode("storage_op", op="read", uri="file:///a", bytes=10) == "storage_op|op=read|uri=file:///a|bytes=10"


def test_encode_checkpoint():
    assert encode("checkpoint", step=42, total_bytes=99) == "checkpoint|step=42|total_bytes=99"


def test_parse_round_trips():
    s = encode("storage_op", op="write", uri="s3://b/k", bytes=8, sync=True)
    kind, fields = parse(s)
    assert kind == "storage_op"
    assert fields == {"op": "write", "uri": "s3://b/k", "bytes": "8", "sync": "True"}


def test_parse_returns_none_for_non_overlay_string():
    assert parse("aten::add") is None
    assert parse("ProfilerStep#3") is None


def test_encode_escapes_a_pipe_in_a_value():
    # A file name can contain '|'. The value must stay one field.
    name = encode("storage_op", op="read", uri="weird|pipe")
    assert name == "storage_op|op=read|uri=weird%7Cpipe"
    assert parse(name) == ("storage_op", {"op": "read", "uri": "weird|pipe"})


@pytest.mark.parametrize("key", ["", "a=b", "a|b"])
def test_encode_rejects_a_key_that_parse_reads_back_differently(key):
    with pytest.raises(ValueError):
        encode("storage_op", **{key: 1})


def test_known_kinds():
    from chakra.src.capture.storage._patterns import KIND_CHECKPOINT, KIND_STORAGE

    assert KIND_STORAGE == "storage_op"
    assert KIND_CHECKPOINT == "checkpoint"


def test_encode_batch_kind_roundtrip():
    from chakra.src.capture.storage._patterns import KIND_BATCH

    s = encode(KIND_BATCH, func="ImageFolder.__getitem__", dataset_idx=42, worker_id=0)
    assert s == "batch|func=ImageFolder.__getitem__|dataset_idx=42|worker_id=0"
    assert parse(s) == ("batch", {"func": "ImageFolder.__getitem__", "dataset_idx": "42", "worker_id": "0"})


def test_json_value_with_equals_sign_roundtrips():
    # Compact JSON has no '|' (so encode accepts it) but can contain '=' inside a
    # value; parse splits each field on the FIRST '=', so the value survives whole.
    from chakra.src.capture.storage._patterns import KIND_BATCH

    recipe = '{"dataset_kwargs":{"root":"/data/imagenet=v2"},"world_size":4}'
    s = encode(KIND_BATCH, dl_kind="recipe", recipe=recipe)
    assert s == f"batch|dl_kind=recipe|recipe={recipe}"
    assert parse(s) == ("batch", {"dl_kind": "recipe", "recipe": recipe})


@pytest.mark.parametrize("value", ["a|b", "a%7Cb", "100%", "%25", "a=b|c"])
def test_parse_reads_back_the_value_that_encode_wrote(value):
    assert parse(encode("storage_op", op="read", uri=value))[1]["uri"] == value


def test_encode_escapes_a_percent_before_a_pipe():
    assert encode("storage_op", uri="a%7Cb") == "storage_op|uri=a%257Cb"


def test_a_field_can_have_the_name_kind():
    assert parse(encode("batch", kind="x")) == ("batch", {"kind": "x"})


@_with_edge_values
@given(kind=_KINDS, fields=_FIELDS)
def test_parse_reads_back_any_kind_and_any_fields(kind, fields):
    assert parse(encode(kind, **fields)) == (kind, fields)


@given(kind=_KINDS, fields=_FIELDS)
def test_encode_writes_no_pipe_inside_a_value(kind, fields):
    parts = encode(kind, **fields).split("|")
    assert parts[0] == kind
    assert len(parts) == 1 + len(fields)
    assert all("=" in part for part in parts[1:])


@given(kind=_KINDS, key=_BAD_KEYS, value=st.text())
def test_encode_rejects_any_key_that_is_empty_or_has_a_pipe_or_an_equal_sign(kind, key, value):
    with pytest.raises(ValueError):
        encode(kind, **{key: value})


@_with_edge_values
@given(kind=st.sampled_from(sorted(set(_KNOWN_KINDS) & set(storage_pass._ALL_KINDS))), fields=_FIELDS)
def test_the_storage_pass_reads_back_what_encode_wrote(kind, fields):
    assert storage_pass._parse(encode(kind, **fields)) == (kind, fields)


@given(fields=_FIELDS)
def test_the_storage_pass_reads_the_old_dataloader_sync_head(fields):
    name = encode("batch", **fields).replace("batch", "dataloader_sync", 1)
    assert storage_pass._parse(name) == ("dataloader_sync", fields)


def test_encode_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="unknown overlay kind: 'bogus'"):
        encode("bogus", op="read")


@pytest.mark.parametrize("name", ["storage_op|nokey", "storage_op|op=read|nokey", "storage_op|"])
def test_parse_returns_none_when_a_field_has_no_equal_sign(name):
    assert parse(name) is None


@given(name=st.one_of(st.text(), _known_kind_names()))
def test_parse_never_raises_and_gives_a_known_kind_or_none(name):
    parsed = parse(name)
    if parsed is None:
        return
    kind, fields = parsed
    assert kind in _KNOWN_KINDS
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in fields.items())
