"""
Attribute rules fed by the single pass over a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections import Counter
from collections.abc import Iterable

from chakra.schema.protobuf.et_def_pb2 import Node

from .index_builder import TraceIndex
from .origin import TraceOrigin
from .rule_config import WARNING
from .rule_family import Hit, RuleFamily, rule
from .sampling import SampleMap, Samples


class AttributeRules(RuleFamily):
    """Missing, mistyped, and invalid converter attributes."""

    prefix = "ATT"

    # Rule IDs; each names the `@rule` that declares it
    ATT001 = "ATT001"  # missing converter attribute
    ATT002 = "ATT002"  # attribute of unexpected type or repeated
    ATT003 = "ATT003"  # invalid node ID or rf_id 0
    ATT004 = "ATT004"  # scope outside 0 to 9
    ATT005 = "ATT005"  # fw_tid set but fw_parent 0

    # Attributes the PyTorch converter writes on every CPU node it converts
    # Older converters wrote only is_cpu_op and tid on device nodes
    CONVERTER_ATTRS = frozenset(
        {
            "rf_id",
            "fw_parent",
            "seq_id",
            "scope",
            "tid",
            "fw_tid",
            "is_cpu_op",
        }
    )

    attr_kinds = {
        **dict.fromkeys(("rf_id", "fw_parent", "seq_id", "scope", "tid", "fw_tid"), "int64_val"),
        "is_cpu_op": "bool_val",
    }
    stored_attrs = frozenset(("rf_id", "scope", "fw_tid", "fw_parent", "is_cpu_op"))

    # RecordScope values 0 to 9; NUM_SCOPES (10) is a sentinel, not a scope
    MAX_SCOPE = 9

    # Thread root nodes the observer adds; they carry rf_id 0 by design
    ROOT_NAME_PREFIX = "[pytorch|"

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Start with no attribute defects."""
        super().__init__(disabled)
        self.missing: Counter = Counter()  # converter attributes absent, by name
        self.missing_ids = SampleMap()
        self.bad = 0  # nodes with a wrongly typed or repeated attribute
        self.bad_ids = Samples()
        self.values: Counter = Counter()  # ATT003 to ATT005 defects, by rule
        self.value_ids = SampleMap()
        self._bits_seen = -1  # attribute count when `_masks` was built
        self._masks = (0, 0, True)

    def value_rules(self, index: TraceIndex, node_id: int) -> list[str]:
        """Return the value rules (ATT003 to ATT005) that a node breaks."""
        hits = []
        rf_id = index.value("rf_id", node_id)
        if node_id == 0 or (rf_id == 0 and not index.name[node_id].startswith(self.ROOT_NAME_PREFIX)):
            hits.append(self.ATT003)
        scope = index.value("scope", node_id)
        if scope is not None and not 0 <= scope <= self.MAX_SCOPE:
            hits.append(self.ATT004)
        if index.value("fw_tid", node_id) and index.value("fw_parent", node_id) == 0:
            hits.append(self.ATT005)
        return hits

    def required_masks(self, index: TraceIndex) -> tuple[int, int, bool]:
        """
        Return the presence bits a node must hold, for a non-CPU and a CPU node.

        The third item tells whether a required name has no bit yet, so every
        node lacks it. The result is cached until a new attribute name appears.
        """
        bits = index.attr_bits
        if len(bits) != self._bits_seen:
            self._bits_seen = len(bits)
            base = 1 << bits["is_cpu_op"] if "is_cpu_op" in bits else 0
            cpu = base
            for name in self.CONVERTER_ATTRS:
                cpu |= 1 << bits[name] if name in bits else 0
            unknown = "is_cpu_op" not in bits or any(n not in bits for n in self.CONVERTER_ATTRS)
            self._masks = (base, cpu, unknown)
        return self._masks

    def add(self, node: Node, index: TraceIndex) -> None:
        """Record absent, mistyped, and invalid attributes of one node."""
        node_id = node.id
        is_cpu = index.value("is_cpu_op", node_id, False)
        base, cpu, unknown = self.required_masks(index)
        # Skip the per-name walk when every required bit is set
        if unknown or (cpu if is_cpu else base) & ~index.attr_mask[node_id]:
            required = self.CONVERTER_ATTRS if is_cpu else ()
            for name in dict.fromkeys(("is_cpu_op", *sorted(required))):
                if not index.has_attr(node_id, name):
                    self.missing[name] += 1
                    self.missing_ids.add(name, node_id)
        # Only attributes with a declared kind can have the wrong one
        if node_id in index.bad_attr:
            self.bad += 1
            self.bad_ids.keep(node_id)
        for rule_id in self.value_rules(index, node_id):
            self.values[rule_id] += 1
            self.value_ids.add(rule_id, node_id)

    @rule(
        ATT001,
        name="attr-missing-converter",
        severity=WARNING,
        message="missing {name} attribute",
        description=(
            "A node of a PyTorch-derived trace lacks an attribute that the Chakra converter writes on every "
            "CPU node: rf_id, fw_parent, seq_id, scope, tid, fw_tid or is_cpu_op. OPS001 and OPS005 own "
            "op_schema. Only is_cpu_op is required on every node; the rest apply to CPU nodes, because older "
            "converters wrote little else on device nodes. Readers fall back to default values, which can "
            "misclassify the node. One finding per attribute name."
        ),
    )
    def missing_attrs(self, index: TraceIndex) -> list[Hit]:
        """Report converter attributes absent from nodes; PyTorch traces only."""
        if index.origin is not TraceOrigin.PYTORCH:
            return []
        return [
            Hit(self.ATT001, self.missing_ids[name], {"count": self.missing[name], "name": name})
            for name in sorted(self.missing)
        ]

    def value_hit(self, rule_id: str, index: TraceIndex) -> list[Hit]:
        """Report one invalid-value rule; PyTorch traces only."""
        if index.origin is TraceOrigin.PYTORCH and self.values[rule_id]:
            return [Hit(rule_id, self.value_ids[rule_id], {"count": self.values[rule_id]})]
        return []

    @rule(
        ATT003,
        name="attr-invalid-id",
        severity=WARNING,
        message="node ID 0 or rf_id 0",
        description=(
            "A node of a PyTorch-derived trace has node ID 0 (uninitialized) or rf_id 0 (invalid). Thread "
            "root nodes, named [pytorch|*, carry rf_id 0 by design and are exempt. Readers use rf_id to pair "
            "nodes, so a sentinel breaks the link silently."
        ),
    )
    def bad_rf_id(self, index: TraceIndex) -> list[Hit]:
        """Report a zero node ID, or a zero rf_id outside thread roots."""
        return self.value_hit(self.ATT003, index)

    @rule(
        ATT004,
        name="attr-invalid-scope",
        severity=WARNING,
        message="scope outside 0 to 9",
        description=(
            "A node of a PyTorch-derived trace has a scope outside the RecordScope values 0 to 9. RecordScope "
            "is the PyTorch enum that classifies a node, such as forward, backward or user annotation. The "
            "NUM_SCOPES sentinel is not a scope. Readers cannot classify the node."
        ),
    )
    def bad_scope(self, index: TraceIndex) -> list[Hit]:
        """Report a scope outside the RecordScope range."""
        return self.value_hit(self.ATT004, index)

    @rule(
        ATT005,
        name="attr-backward-link",
        severity=WARNING,
        message="fw_tid set but fw_parent 0",
        description=(
            "A node of a PyTorch-derived trace has a non-zero fw_tid (forward thread ID) but a fw_parent "
            "(forward parent node ID) of 0. A backward node names its forward thread but no forward parent, "
            "so readers cannot pair it with the forward node."
        ),
    )
    def bad_fw_parent(self, index: TraceIndex) -> list[Hit]:
        """Report a forward thread with fw_parent zero."""
        return self.value_hit(self.ATT005, index)

    @rule(
        ATT002,
        name="attr-unexpected-type",
        severity=WARNING,
        message="attribute of unexpected type or repeated attribute name",
        description=(
            "A node carries a known attribute with a value type that readers do not expect, such as stream as "
            "uint64, or the node repeats an attribute name. Readers read the expected field and see a default "
            "value instead of the stored one."
        ),
    )
    def bad_type(self, index: TraceIndex) -> list[Hit]:
        """Report nodes with a wrongly typed or repeated attribute."""
        if self.bad:
            return [Hit(self.ATT002, self.bad_ids, {"count": self.bad})]
        return []
