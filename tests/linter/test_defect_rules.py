"""A `defect` declaration is a whole rule: it counts, samples, merges and reports."""

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, STORAGE_NODE, Node
from chakra.src.linter.catalog import FAMILIES
from chakra.src.linter.rule_family import RuleFamily, defect
from families import run

DEFECTS = [(f, rule_id) for f in FAMILIES for rule_id in f.defects]


def unnamed(**declaration: object) -> object:
    """Declare a defect rule for nodes of the compute type without a name."""
    fields = {
        "node_type": COMP_NODE,
        "when": lambda node: not node.name,
        "flagged": Node(id=1, type=COMP_NODE),
        "clean": Node(id=2, type=COMP_NODE, name="n"),
        "name": "unn-unnamed",
        "severity": "warning",
        "message": "{count} unnamed",
        "description": "A node has no name.",
        **declaration,
    }
    return defect("UNN001", **fields)


class Unnamed(RuleFamily):
    """A family made of one declaration."""

    prefix = "UNN"
    UNN001 = unnamed()


def nodes(*ids: int, name: str = "") -> list[Node]:
    """Build compute nodes with one name."""
    return [Node(id=i, type=COMP_NODE, name=name) for i in ids]


@pytest.mark.parametrize(("family", "rule_id"), DEFECTS)
def test_a_shipped_defect_flags_its_example_and_spares_the_clean_one(family, rule_id) -> None:
    found = family.defects[rule_id]
    flagged = {h.rule for h in run(family(), [found.flagged])[0]}
    clean = {h.rule for h in run(family(), [found.clean])[0]}
    assert rule_id in flagged
    assert rule_id not in clean


@pytest.mark.parametrize(("family", "rule_id"), DEFECTS)
def test_a_shipped_defect_is_finished_text(family, rule_id) -> None:
    spec = family.rules[rule_id]
    assert "TODO" not in spec.message + spec.description


def test_a_defect_counts_nodes_and_keeps_samples() -> None:
    hits, _ = run(Unnamed(), [*nodes(1, 2, 3, 4, 5), Node(id=6, type=COMP_NODE, name="ok")])
    assert [(h.rule, h.values["count"], h.ids, h.node_type) for h in hits] == [("UNN001", 5, [1, 2, 5], COMP_NODE)]


def test_a_defect_that_finds_nothing_reports_nothing() -> None:
    assert run(Unnamed(), nodes(1, name="n"))[0] == []


def test_a_disabled_defect_is_skipped() -> None:
    assert run(Unnamed(["UNN001"]), nodes(1))[0] == []


def test_defect_counts_merge_like_one_pass() -> None:
    early, late = Unnamed(), Unnamed()
    for family, ids in ((early, (1, 2)), (late, (3, 4))):
        for built in nodes(*ids):
            family.observe(built, None)
    early.merge(late)
    assert [(h.values["count"], h.ids) for h in early.hits("UNN001")] == [(4, [1, 2, 4])]


def test_a_defect_example_must_have_the_rule_node_type() -> None:
    with pytest.raises(TypeError, match="flagged example"):
        unnamed(flagged=Node(id=1, type=STORAGE_NODE))


def test_a_defect_node_type_must_be_read_by_the_family() -> None:
    with pytest.raises(TypeError, match="add it to node_types"):

        class Narrow(RuleFamily):
            prefix = "UNN"
            node_types = frozenset((STORAGE_NODE,))
            UNN001 = unnamed()
