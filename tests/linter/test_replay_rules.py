"""ReplayRules reports schema, I/O, and idle-compute defects of replay units."""

from itertools import product

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMM_COLL_NODE, COMP_NODE
from chakra.src.linter.replay_rules import ReplayRules, has_schema_ancestor
from families import node, run

SCHEMA = "aten::add(Tensor a) -> Tensor"  # one argument
OK_IO = {"values": "[1]", "shapes": "[[1]]", "types": "['T']"}
TWO_IO = {"values": "[1, 2]", "shapes": "[[1], [1]]", "types": "['T', 'T']"}

# kind: (is_cpu_op, op_schema, name, duration, inputs, rule the I/O breaks)
KINDS = {
    "cpu_ok": (True, SCHEMA, "ok", 5, OK_IO, ""),
    "cpu_bad_io": (True, SCHEMA, "bad", 5, {"values": "x[", "shapes": "", "types": ""}, "OPS007"),
    "cpu_arity": (True, SCHEMA, "arity", 5, TWO_IO, "OPS008"),
    "cpu_no_io": (True, SCHEMA, "noio", 5, None, "OPS009"),
    "cpu_no_args": (True, "aten::x() -> Tensor", "noargs", 5, None, ""),
    "cpu_bare": (True, "", "bare", 5, None, ""),
    "cpu_exempt": (True, "", "nccl:x", 5, None, ""),
    "gpu_kernel": (False, "", "kern", 5, None, ""),
    "gpu_idle": (False, "", "kern", 0, None, ""),
    "other": None,
}
CPU_KINDS = [k for k, v in KINDS.items() if v and v[0]]


def skip(name: str) -> bool:
    """Exempt the communication wrappers."""
    return name.startswith("nccl:")


def build(kinds: tuple, parented: tuple) -> list:
    """Make a chain: node i has node i-1 as its only control parent."""
    nodes = []
    for i, (kind, has_parent) in enumerate(zip(kinds, parented, strict=False), 1):
        spec_ = KINDS[kind]
        if spec_ is None:
            built = node(i, COMM_COLL_NODE)
        else:
            is_cpu, schema, name, duration, io, _ = spec_
            attrs = {"is_cpu_op": is_cpu, **({"op_schema": schema} if schema else {})}
            built = node(i, COMP_NODE, duration, name, **attrs)
            if io:
                for field in (built.inputs, built.outputs):
                    field.values, field.shapes, field.types = io["values"], io["shapes"], io["types"]
        if has_parent and i > 1:
            built.ctrl_deps.append(i - 1)
        nodes.append(built)
    return nodes


def spec(kinds: tuple, parented: tuple, captured: bool) -> dict:  # noqa: C901
    """State the findings the rule descriptions require."""
    ids = range(1, len(kinds) + 1)
    parent = {i: (i - 1 if parented[i - 1] and i > 1 else None) for i in ids}
    kind = {i: kinds[i - 1] for i in ids}
    cpu = {i for i in ids if kind[i] in CPU_KINDS}
    schema = {i for i in cpu if KINDS[kind[i]][1]}
    parents_of_cpu = {parent[i] for i in cpu if parent[i] is not None}
    parents_of_all = {p for p in parent.values() if p is not None}
    units, missing = [], []
    for i in sorted(cpu):
        up = parent[i]
        covered = False
        # An ancestor with a schema replays the node as part of its subtree
        while up in cpu:
            if up in schema:
                covered = True
                break
            up = parent[up]
        if covered:
            continue
        if i in schema:
            units.append(i)
        elif i not in parents_of_cpu and not skip(KINDS[kind[i]][2]):
            missing.append(i)
    found: dict = {}
    if missing:
        # OPS005 takes the place of OPS001 when no replay unit carries a schema
        found["OPS001" if units else "OPS005"] = (len(missing), len(units) + len(missing))
    elif not units:
        comp = [i for i in ids if KINDS[kind[i]] is not None]
        # OPS006 takes the place of OPS003 in a synthetic trace
        found["OPS003" if captured else "OPS006"] = (len(comp), len([i for i in comp if KINDS[kind[i]][1]]))
    for rule in ("OPS007", "OPS008", "OPS009"):
        count = sum(1 for i in units if KINDS[kind[i]][5] == rule)
        # OPS010 takes the place of OPS009 when no replay unit records I/O
        records = any(kind[i] in ("cpu_ok", "cpu_bad_io", "cpu_arity") for i in units)
        if rule == "OPS009" and not records:
            rule = "OPS010"
        if count:
            found[rule] = (count, len(units))
    gpu = [i for i in ids if kind[i] in ("gpu_kernel", "gpu_idle")]
    if gpu:
        found["OPS002"] = (len(gpu), len(gpu))
    # A wrapper with a child takes its cost from the child; only idle leaves count
    idle_leaves = [i for i in ids if kind[i] == "gpu_idle" and i not in parents_of_all]
    if captured and idle_leaves:
        found["OPS004"] = (len(idle_leaves),)
    return found


def hits_of(kinds: tuple, parented: tuple, captured: bool = True) -> dict:
    """Run the family; return {rule: values tuple} comparable to `spec`."""
    hits, _ = run(ReplayRules(skip=skip), build(kinds, parented), {"pid": 1} if captured else {})
    out = {}
    for h in hits:
        if h.rule == "OPS011":
            continue  # the scope note carries no verdict; its own tests follow
        v = h.values
        if h.rule in ("OPS001", "OPS005"):
            out[h.rule] = (v["count"], v["total"])
        elif h.rule in ("OPS003", "OPS006"):
            out[h.rule] = (v["total"], v["schema"])
        elif h.rule == "OPS002" or h.rule in {"OPS007", "OPS008", "OPS009", "OPS010"}:
            out[h.rule] = (v["count"], v["total"])
        else:
            out[h.rule] = (v["count"],)
    return out


@pytest.mark.parametrize("length", [1, 2, 3])
def test_every_small_forest_matches_the_spec(length) -> None:
    for kinds in product(KINDS, repeat=length):
        for parented in product((False, True), repeat=length):
            assert hits_of(kinds, parented) == spec(kinds, parented, True), (kinds, parented)


def test_synthetic_traces_never_report_idle_compute() -> None:
    for kinds in product(KINDS, repeat=2):
        assert hits_of(kinds, (False, True), captured=False) == spec(kinds, (False, True), False), kinds


def test_io_checks_cover_only_the_outermost_schema_node() -> None:
    # The inner node has bad I/O but its parent already replays the subtree
    assert "OPS007" not in hits_of(("cpu_ok", "cpu_bad_io"), (False, True))
    assert "OPS007" in hits_of(("cpu_ok", "cpu_bad_io"), (False, False))


def test_ops001_reports_one_hit_per_operator_family_with_first_node() -> None:
    # Some units have a schema, so the gap is partial and OPS001 applies
    hits, _ = run(
        ReplayRules(),
        [
            node(1, COMP_NODE, 5, "a_b_c_1", is_cpu_op=True),
            node(2, name="x::y", is_cpu_op=True),
            node(3, name="ok", is_cpu_op=True, op_schema="aten::ok() -> ()"),
            node(4, name="ok", is_cpu_op=True, op_schema="aten::ok() -> ()"),
            node(5, name="ok", is_cpu_op=True, op_schema="aten::ok() -> ()"),
        ],
    )
    by_family = {h.values["family"]: (h.values["count"], h.ids) for h in hits if h.rule == "OPS001"}
    assert by_family == {"a_b_c": (1, [1]), "x": (1, [2])}


def test_ops003_samples_compute_nodes_else_the_first_type() -> None:
    hits, _ = run(ReplayRules(), [node(1, COMM_COLL_NODE), node(2, COMM_COLL_NODE)])
    assert [(h.rule, h.ids) for h in hits] == [("OPS003", [1, 2])]
    hits, _ = run(ReplayRules(), [node(1, COMM_COLL_NODE), node(2, COMP_NODE, is_cpu_op=False)])
    assert [(h.rule, h.ids) for h in hits if h.rule == "OPS003"] == [("OPS003", [2])]


@pytest.mark.parametrize(
    "off", ["OPS001", "OPS002", "OPS003", "OPS004", "OPS005", "OPS006", "OPS007", "OPS008", "OPS009", "OPS010"]
)
def test_disabled_rule_emits_nothing(off) -> None:
    kinds = ("cpu_bad_io", "cpu_arity", "cpu_no_io", "cpu_bare", "gpu_idle")
    hits, _ = run(ReplayRules({off}, skip), build(kinds, (False,) * 5))
    want = set(spec(kinds, (False,) * 5, True)) - {off}
    assert {h.rule for h in hits} - {"OPS011"} == want


@pytest.mark.parametrize(
    ("values", "shapes", "types", "expected"),
    [
        ("[[1, 2], 3, True]", "[[2], [], []]", "['Tensor(int)', 'Int', 'Bool']", 3),  # slow path
        ("[1, 2]", "[[], []]", "['Int', 'Int']", 2),
        ("", "", "", 0),
        ("[1]", "[[], []]", "['Int']", None),  # counts differ
        ("x[", "", "", None),  # not a list
    ],
)
def test_io_counts_match_the_parsed_lengths(values, shapes, types, expected) -> None:
    """The cached count equals the length of the parsed lists; None on a bad field."""
    from types import SimpleNamespace

    from chakra.src.linter.io_fields import io_counts

    info = SimpleNamespace(values=values, shapes=shapes, types=types)
    assert io_counts(info) == expected
    assert io_counts(info) == expected  # a cached repeat gives the same answer


@pytest.mark.parametrize("parents", [{1: (2,), 2: (1,)}, {1: (1,)}])
def test_a_parent_cycle_ends_the_schema_walk(parents) -> None:
    """A cyclic or self parent finds no schema ancestor and does not loop."""
    assert not has_schema_ancestor(1, parents, {1, 2}, set(), {})


def unit(node_id: int, schema: str = SCHEMA, io: dict | None = OK_IO) -> object:
    """Build a replay unit: a CPU operator with a schema and recorded I/O."""
    built = node(node_id, COMP_NODE, 5, "op", is_cpu_op=True, op_schema=schema)
    for field in (built.inputs, built.outputs):
        if io:
            field.values, field.shapes, field.types = io["values"], io["shapes"], io["types"]
    return built


def fired(nodes: list) -> set[str]:
    """Return the rules that fire on the nodes; the scope note carries no verdict."""
    return {h.rule for h in run(ReplayRules(), nodes)[0]} - {"OPS011"}


def bare(first_id: int, count: int) -> list:
    """Build childless CPU nodes with no op_schema and no exempt name."""
    return [node(i, name="aten::relu", is_cpu_op=True) for i in range(first_id, first_id + count)]


def test_any_unit_with_a_schema_keeps_missing_schemas_a_warning() -> None:
    # One unit among a hundred bare leaves still runs, so no share of the trace decides
    assert fired([unit(1), *bare(2, 100)]) == {"OPS001"}


def test_no_unit_with_a_schema_is_an_error() -> None:
    assert fired(bare(1, 3)) == {"OPS005"}


def test_any_unit_that_records_io_keeps_missing_io_a_warning() -> None:
    assert fired([*(unit(i, io=None) for i in range(1, 100)), unit(100)]) == {"OPS009"}


def test_every_unit_without_io_is_an_error() -> None:
    assert fired([unit(i, io=None) for i in range(1, 4)]) == {"OPS010"}


def test_leaves_without_a_schema_do_not_dilute_the_io_verdict() -> None:
    # Every unit lacks I/O, so replay builds nothing, however many leaves lack a schema
    assert fired([*(unit(i, io=None) for i in range(1, 4)), *bare(4, 3)]) == {"OPS001", "OPS010"}


def test_idle_compute_node_with_converter_empty_io_is_flagged() -> None:
    # The converter writes "[]", not an empty string, for a node without I/O
    idle = node(1, COMP_NODE, 0, "k", is_cpu_op=False)
    for field in (idle.inputs, idle.outputs):
        field.values, field.shapes, field.types = "[]", "[]", "[]"
    hits, _ = run(ReplayRules(), [idle, node(2, COMP_NODE, 5, "k", is_cpu_op=False)], {"pid": 1})
    assert [(h.rule, h.ids) for h in hits if h.rule == "OPS004"] == [("OPS004", [1])]


def test_idle_wrapper_with_a_child_is_not_flagged() -> None:
    # Thread roots and profiler steps carry no I/O and no duration; their children carry the cost
    wrapper = node(1, COMP_NODE, 0, "ProfilerStep#1", is_cpu_op=True)
    child = node(2, COMP_NODE, 0, "k", is_cpu_op=False)
    child.ctrl_deps.append(1)
    hits, _ = run(ReplayRules(), [wrapper, child], {"pid": 1})
    assert [(h.rule, h.ids) for h in hits if h.rule == "OPS004"] == [("OPS004", [2])]


def scoped_leaf(node_id: int, scope: int | None, name: str = "data_load") -> object:
    """Build a childless CPU node with no op_schema, in a record scope."""
    extra = {} if scope is None else {"scope": scope}
    return node(node_id, name=name, is_cpu_op=True, op_schema="", **extra)


def test_user_scope_labels_are_never_missing_operators() -> None:
    # Five labels beside two schema units would give OPS001 without the scope check
    labels = [scoped_leaf(i, 7, f"label_{i}") for i in range(3, 8)]
    assert fired([unit(1), unit(2), *labels]) == set()


def test_other_scopes_and_unscoped_leaves_still_count() -> None:
    for scope in (0, 1, 8, 12, None):
        leaves = [scoped_leaf(i, scope, f"op_{i}") for i in range(3, 8)]
        assert fired([unit(1), unit(2), *leaves]) == {"OPS001"}, scope


def test_leaf_scope_note_counts_every_scope() -> None:
    scopes = [0, 0, 1, 7, 7, 7, 9, 12, None]
    nodes = [unit(1)] + [scoped_leaf(i, s, f"n{i}") for i, s in enumerate(scopes, 2)]
    hits, _ = run(ReplayRules(), nodes)
    note = {h.values["scope"]: h.values["count"] for h in hits if h.rule == "OPS011"}
    assert note == {
        "0 (FUNCTION)": 2,
        "1 (BACKWARD_FUNCTION)": 1,
        "7 (USER_SCOPE)": 3,
        "9 (STATIC_RUNTIME_MODEL)": 1,
        "12 (unknown)": 1,
        "none": 1,
    }


def test_leaf_scope_note_skips_nodes_inside_a_replay_unit() -> None:
    inner = node(2, name="inner", is_cpu_op=True, op_schema="", scope=7)
    inner.ctrl_deps.append(1)
    hits, _ = run(ReplayRules(), [unit(1), inner])
    assert not [h for h in hits if h.rule == "OPS011"]


def test_a_unit_without_arguments_does_not_hide_missing_io_everywhere() -> None:
    no_args = unit(100, schema="aten::x() -> Tensor", io=None)
    assert fired([*(unit(i, io=None) for i in range(1, 4)), no_args]) == {"OPS010"}
