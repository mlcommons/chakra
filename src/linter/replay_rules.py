"""
Replay rules fed by the single pass over a trace.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Self

from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, Node

from .exempt import exempt_matcher
from .index_builder import TraceIndex
from .io_fields import io_counts, no_io
from .origin import TraceOrigin
from .rule_config import ERROR, INFO, PASSED, WARNING, Rule
from .rule_family import Hit, RuleFamily, rule
from .sampling import SampleMap, Samples

# Argument list of an op_schema, such as "aten::add.Tensor(...) -> Tensor"
SCHEMA_ARGS = re.compile(r"^[^(]*\((.*)\)\s*->")

# Families listed in a message; the rest fold into "N more"
FAMILY_LIST_LIMIT = 10

# Kernel name noise: leading return type, anonymous namespace, arguments
# The name stops at the first template, argument, tag or annotation marker
KERNEL_BASE = re.compile(r"^(?:void\s+)?(?:\(anonymous namespace\)::)?((?:[^<(#:;\[]|::)*)")

# Longest family label shown; longer names truncate with an ellipsis
FAMILY_LABEL_LIMIT = 48

# PyTorch RecordScope; scope 7 marks a user label such as record_function
USER_SCOPE = 7
SCOPE_NAMES = {
    0: "FUNCTION",
    1: "BACKWARD_FUNCTION",
    2: "TORCHSCRIPT_FUNCTION",
    3: "KERNEL_FUNCTION_DTYPE",
    4: "CUSTOM_CLASS",
    5: "BUILD_FEATURE",
    6: "LITE_INTERPRETER",
    7: "USER_SCOPE",
    8: "STATIC_RUNTIME_OP",
    9: "STATIC_RUNTIME_MODEL",
}


def scope_label(scope: int | None) -> str:
    """Name a scope for a message; a trace without scope reads as "none"."""
    if scope is None:
        return "none"
    return f"{scope} ({SCOPE_NAMES.get(scope, 'unknown')})"


def op_family(name: str) -> str:
    """
    Name the group of a kernel or operator: the part before any tag.

    A namespaced name groups by namespace, a plain one by its first words;
    digits fold to #, and long labels truncate.
    """
    match = KERNEL_BASE.match(name.strip())
    base = (match.group(1).strip() if match else "") or name.strip()
    parts = base.split("::")
    family = parts[0] if len(parts) > 1 else "_".join(base.split("_")[:3])
    family = re.sub(r"\d+", "#", family) or "unnamed"
    if len(family) > FAMILY_LABEL_LIMIT:
        family = family[: FAMILY_LABEL_LIMIT - 1] + "\u2026"
    return family


@dataclass
class FamilyTally:
    """Node counts per family, with the first node ID of each as an example."""

    counts: Counter = field(default_factory=Counter)
    first: dict[str, int] = field(default_factory=dict)

    def add(self, name: str, node_id: int) -> None:
        """Count a node under its family."""
        family = op_family(name)
        self.counts[family] += 1
        self.first.setdefault(family, node_id)

    def merge(self, later: "FamilyTally") -> None:
        """Fold in the tally of a later span; earlier examples stay."""
        self.counts.update(later.counts)
        for family, node_id in later.first.items():
            self.first.setdefault(family, node_id)

    def entries(self) -> list[tuple[str, int, int]]:
        """
        Return (family, count, example node) for the largest families.

        Families beyond the limit fold into one closing "other names" entry.
        """
        top = self.counts.most_common(FAMILY_LIST_LIMIT)
        entries = [(name, count, self.first[name]) for name, count in top]
        rest = self.counts.most_common()[FAMILY_LIST_LIMIT:]
        if rest:
            label = f"{len(rest):,} other name{'' if len(rest) == 1 else 's'}"
            entries.append((label, sum(c for _, c in rest), self.first[rest[0][0]]))
        return entries


def has_schema_ancestor(
    node_id: int,
    parents: Mapping[int, tuple[int, ...]],
    cpu_set: set[int],
    schema_ids: set[int],
    under: dict[int, bool],
) -> bool:
    """
    Tell whether a CPU ancestor of the node carries an op_schema.

    Follows the first CPU parent upward; `under` memoizes the answers.
    A parent cycle ends the walk with no ancestor found; DAG rules report it.
    """
    path = [node_id]
    visited = {node_id}
    while True:
        parent = next((p for p in parents.get(path[-1], ()) if p in cpu_set), None)
        if parent is None or parent in visited:
            found = False
        elif parent in schema_ids:
            found = True
        elif parent in under:
            found = under[parent]
        else:
            path.append(parent)
            visited.add(parent)
            continue
        break
    under.update(dict.fromkeys(path, found))
    return found


@lru_cache(maxsize=65536)
def schema_arity(op_schema: str) -> int | None:
    """Count op_schema arguments, keyword-only included; None if unparseable."""
    match = SCHEMA_ARGS.match(op_schema)
    if not match:
        return None
    depth, count, token = 0, 0, ""
    for char in match.group(1) + ",":
        depth += (char in "([") - (char in ")]")
        if char == "," and depth == 0:
            # The bare * marks keyword-only arguments, not an argument
            count += token.strip() not in ("", "*")
            token = ""
        else:
            token += char
    return count


def check_io(node: Node, op_schema: str) -> str:
    """Return the I/O rule a CPU operator breaks, or an empty string."""
    inputs, outputs = io_counts(node.inputs), io_counts(node.outputs)
    if inputs is None or outputs is None:
        return "OPS007"
    if not op_schema:
        return ""  # OPS001 covers the node
    expected = schema_arity(op_schema)
    if not (inputs or outputs):
        # An operator without arguments may record no I/O
        return "" if expected == 0 else "OPS009"
    # A schema that names no signature cannot vouch for the inputs
    if expected is None or expected != inputs:
        return "OPS008"
    return ""


# Name patterns of childless CPU annotations that need no op_schema
EXEMPT_ANNOTATIONS = [
    "record_param_comms",
    "nccl:*",
    "TorchDynamo*",
    "Torch-Compiled Region*",
    "Pregraph bytecode",
    "AOTDispatcher*",
    "CompiledFunction*",
    "FullyShardedDataParallel*",
    "autograd::*",
    "torch::*",
    "*Backward[0-9]",
    "*Backward",
    "triton_*",
    "## *",
    "[pytorch|*",
    "enumerate(*",
    "Optimizer.*",
    "batch_id*",
    "ProfilerStep*",
    "detach",
    "detach_",
    "_[A-Z]*",
    "*Function",
    "FusedAttnFunc",
    "MakeViewlessTensor",
    "LinearWithGradAccumulationAndAsyncCommunication",
]


class ReplayRules(RuleFamily):
    """Operator schemas, recorded I/O, and idle compute nodes."""

    # Rule IDs; each names the `@rule` that declares it
    OPS001 = "OPS001"  # some CPU operators lack op_schema, others have it
    OPS002 = "OPS002"  # GPU kernels without op_schema
    OPS003 = "OPS003"  # no replayable CPU operators
    OPS004 = "OPS004"  # compute nodes without I/O or duration
    OPS005 = "OPS005"  # every CPU operator lacks op_schema
    OPS006 = "OPS006"  # no replayable CPU operators, synthetic trace
    OPS010 = "OPS010"  # every replay unit lacks the I/O its op_schema expects
    OPS011 = "OPS011"  # childless CPU nodes without op_schema, by scope

    prefix = "OPS"
    attr_kinds = {"op_schema": "string_val", "is_cpu_op": "bool_val", "scope": "int64_val"}
    stored_attrs = frozenset(("op_schema", "is_cpu_op", "scope"))
    placeholders = {
        "family": "Operator or kernel family name, derived from the node name and truncated for display.",
        "schema": "Number of compute nodes that carry an op_schema.",
        "scope": "PyTorch record scope of the nodes, with its name; none when the trace has no scope.",
    }

    @classmethod
    def create(cls, disabled: Iterable[str], rules: Mapping[str, Rule]) -> Self:
        """Build the family with the annotation matcher of OPS001."""
        return cls(disabled, exempt_matcher(rules[cls.OPS001].exempt))

    def __init__(self, disabled: Iterable[str] = (), skip: Callable[[str], bool] = lambda name: False) -> None:
        """Start empty; `skip` names childless CPU annotations needing no schema."""
        super().__init__(disabled)
        self._skip = skip
        self.comp_schema = 0  # compute nodes with an op_schema
        self.cpu_ids: list[int] = []  # CPU compute nodes, in file order
        self.cpu_parents: set[int] = set()  # CPU nodes that parent a CPU node
        self.no_schema: dict[int, str] = {}  # CPU nodes lacking op_schema, by name
        self.scopes: dict[int, int | None] = {}  # record scope of those nodes
        self.schema_ids: set[int] = set()  # CPU nodes with an op_schema
        self.cpu_io: dict[int, str] = {}  # CPU nodes breaking an I/O rule
        self.kernels = FamilyTally()  # GPU kernels lacking op_schema
        self.leaf_scopes: Counter = Counter()  # schema-less leaves outside a unit, by scope
        self.leaf_scope_ids = SampleMap()  # sample node IDs per scope
        self.gpu_comp = 0  # compute nodes flagged as not CPU
        self.idle: set[int] = set()  # compute nodes with neither I/O nor duration
        self.parents: set[int] = set()  # nodes that parent a node
        self.type_ids = SampleMap()  # sample node IDs per node type
        # Set by resolve(): schema units plus leaves lacking a schema, those leaves, and their names
        self.replayable = 0
        self.missing_ops = 0
        self.op_families = FamilyTally()
        self.io_hits: Counter = Counter()
        self.recording: set[int] = set()  # CPU nodes that record I/O
        self.recording_units = 0  # replay units among them
        self.io_ids = SampleMap()
        self._resolved = False

    def add(self, node: Node, index: TraceIndex) -> None:
        """Record the schema, CPU status, and I/O of one node."""
        node_id = node.id
        self.type_ids.add(node.type, node_id)
        self.parents.update(index.ctrl_deps[node_id])
        if node.type != COMP_NODE:
            return
        schema = index.value("op_schema", node_id, "")
        has_schema = bool(schema)
        self.comp_schema += has_schema
        cpu_flag = index.has_attr(node_id, "is_cpu_op")
        is_cpu = index.value("is_cpu_op", node_id, False)
        if cpu_flag and is_cpu:
            # Replay runs CPU operators; leaf status is known after the pass
            self.cpu_ids.append(node_id)
            self.cpu_parents.update(index.ctrl_deps[node_id])
            if has_schema:
                self.schema_ids.add(node_id)
            else:
                self.no_schema[node_id] = index.name[node_id]
                self.scopes[node_id] = index.value("scope", node_id, None)
            broken = check_io(node, schema)
            if broken:
                self.cpu_io[node_id] = broken
            # A unit records I/O when a field holds a value or cannot be read
            if broken == "OPS007" or not (no_io(node.inputs.values) and no_io(node.outputs.values)):
                self.recording.add(node_id)
        elif cpu_flag:
            # GPU kernels need no schema; the notes list them by family
            self.gpu_comp += 1
            if not has_schema:
                self.kernels.add(index.name[node_id], node_id)
        # The converter writes "[]" for a node without I/O, so an empty list is no I/O
        if no_io(node.inputs.values) and no_io(node.outputs.values) and node.duration_micros == 0:
            self.idle.add(node_id)

    @property
    def schema_units(self) -> int:
        """Count the replay units: the outermost CPU nodes that carry an op_schema."""
        return self.replayable - self.missing_ops

    def resolve(self, index: TraceIndex) -> None:
        """Find the replay units (outermost CPU nodes with a schema) and the leaves that lack one."""
        if self._resolved:
            return
        self._resolved = True
        cpu_set = set(self.cpu_ids)
        under: dict[int, bool] = {}  # node has an op_schema ancestor
        for op_id in self.cpu_ids:
            if has_schema_ancestor(op_id, index.ctrl_deps, cpu_set, self.schema_ids, under):
                continue  # an ancestor replays this node as part of its subtree
            if op_id in self.schema_ids:
                # A replay unit: the outermost CPU node that carries an op_schema
                self.replayable += 1
                self.recording_units += op_id in self.recording
                if op_id in self.cpu_io:
                    self.io_hits[self.cpu_io[op_id]] += 1
                    self.io_ids.add(self.cpu_io[op_id], op_id)
            elif op_id not in self.cpu_parents:
                # No schema and no children: replay finds nothing to call here
                name, scope = self.no_schema[op_id], self.scopes[op_id]
                self.leaf_scopes[scope] += 1
                self.leaf_scope_ids.add(scope, op_id)
                # A user label such as record_function does no work to call
                if scope != USER_SCOPE and not self._skip(name):
                    self.replayable += 1
                    self.missing_ops += 1
                    self.op_families.add(name, op_id)

    def facts(self, index: TraceIndex) -> dict[str, object]:
        """Report the compute nodes that carry an op_schema."""
        return {"schema": self.comp_schema}

    def finish(self, index: TraceIndex) -> list[Hit]:
        """Resolve replay units once, then run the checks."""
        self.resolve(index)
        return super().finish(index)

    @rule(
        OPS002,
        name="op-schema-kernel-note",
        severity=PASSED,
        message="GPU kernels named {family} have no op_schema; replay runs the CPU operator that launches them",
        description=(
            "Informational note that changes no impact. GPU compute nodes have no op_schema, listed per "
            "kernel family derived from the kernel name. Replay runs the CPU operator that launches the "
            "kernel, so a kernel needs no schema."
        ),
    )
    def kernel_schemas(self, index: TraceIndex) -> list[Hit]:
        """Note GPU kernels without op_schema, by family; replay needs none."""
        return [
            Hit(self.OPS002, [first], {"count": count, "total": self.gpu_comp, "family": family})
            for family, count, first in self.kernels.entries()
        ]

    @rule(
        OPS011,
        name="op-schema-leaf-scopes",
        severity=INFO,
        message="{count} childless CPU nodes without op_schema have scope {scope}",
        description=(
            "Informational note that changes no impact. It counts the childless CPU nodes that have no "
            "op_schema and sit outside any replay unit, per PyTorch record scope (FUNCTION, "
            "BACKWARD_FUNCTION, USER_SCOPE and the rest; none for a trace without scope). Nodes of scope 7 "
            "(USER_SCOPE, a label from record_function) need no schema and never count toward OPS001 or "
            "OPS005. Other scopes count unless the name matches an exempt pattern of OPS001."
        ),
    )
    def leaf_scope_note(self, index: TraceIndex) -> list[Hit]:
        """Note the schema-less CPU leaves per record scope."""
        return [
            Hit(self.OPS011, self.leaf_scope_ids.get(scope, []), {"count": count, "scope": scope_label(scope)})
            for scope, count in sorted(self.leaf_scopes.items(), key=lambda e: (e[0] is None, e[0]))
        ]

    def schema_hits(self, rule_id: str) -> list[Hit]:
        """Report CPU leaves without op_schema, one hit per operator family."""
        return [
            Hit(rule_id, [first], {"count": n, "total": self.replayable, "family": family}, COMP_NODE)
            for family, n, first in self.op_families.entries()
        ]

    @rule(
        OPS001,
        name="op-schema-missing",
        severity=WARNING,
        message="CPU operators named {family} have no op_schema; replay cannot call them",
        description=(
            "Some CPU operators have no op_schema (the PyTorch operator signature that replay calls), while at "
            "least one replay unit has one. A replay unit is the outermost CPU node with an op_schema, run with "
            "its whole subtree. A node without an op_schema that has children acts as a wrapper, and replay moves "
            "to its children. A childless node without an op_schema, outside any replay unit, not of scope 7 "
            "(a user label from record_function) and not matching an exempt pattern, has nothing to call. "
            "The replay tool takes such a node for a label and skips it without an error, so replay omits any "
            "work the node stands for, and a reviewer decides whether it stands for work. "
            "The report holds one finding per operator family, the name "
            "group derived from the node name (namespace, else leading words), so new operators appear "
            "without a rule change. OPS005 covers a trace where no replay unit has an op_schema."
        ),
        exempt=EXEMPT_ANNOTATIONS,
    )
    def missing_schema(self, index: TraceIndex) -> list[Hit]:
        """Report CPU leaves without op_schema while some replay unit has one."""
        if not self.missing_ops or not self.schema_units:
            return []
        return self.schema_hits(self.OPS001)

    @rule(
        OPS003,
        name="op-schema-no-cpu",
        severity=ERROR,
        message="no replayable CPU operators: {total} compute nodes, {schema} have op_schema",
        description=(
            "A captured trace has no replayable CPU operator: no CPU node with an op_schema, and no childless "
            "node outside the exempt wrappers. Replay has nothing to run. A trace with no compute node, such as a "
            "storage-only trace, also triggers it: replay runs CPU operators only. OPS006 covers a synthetic trace."
        ),
    )
    def no_cpu_ops(self, index: TraceIndex) -> list[Hit]:
        """Report a captured trace with no CPU operator to replay."""
        return [] if index.origin is TraceOrigin.SYNTHETIC else self.no_cpu_hits(index, self.OPS003)

    def no_cpu_hits(self, index: TraceIndex, rule_id: str) -> list[Hit]:
        """Report a trace with no CPU operator to replay."""
        if self.missing_ops or self.replayable:
            return []
        values = {"total": index.type_counts[COMP_NODE], "schema": self.comp_schema}
        # Sample the compute nodes, or any node when none exist
        first_type = next(iter(index.type_counts))
        sampled = COMP_NODE if self.type_ids.get(COMP_NODE) else first_type
        return [Hit(rule_id, self.type_ids.get(sampled) or [], values, sampled)]

    def io_hit(self, rule_id: str) -> list[Hit]:
        """Report replay units that break one I/O rule."""
        if not self.io_hits[rule_id]:
            return []
        values = {"count": self.io_hits[rule_id], "total": self.schema_units}
        return [Hit(rule_id, self.io_ids.get(rule_id, []), values, COMP_NODE)]

    @rule(
        "OPS007",
        name="io-malformed",
        severity=ERROR,
        message="CPU operators with malformed I/O fields",
        description=(
            "A replay unit carries input or output fields that do not parse, or whose values, shapes and "
            "types lists differ in length. Replay cannot build the operator arguments."
        ),
    )
    def malformed_io(self, index: TraceIndex) -> list[Hit]:
        """Report I/O fields that do not parse or disagree in length."""
        return self.io_hit("OPS007")

    @rule(
        "OPS008",
        name="io-schema-arity",
        severity=WARNING,
        message="CPU operators whose inputs differ from op_schema or whose op_schema names no signature",
        description=(
            "A replay unit (a CPU node that replay calls) records a number of inputs that differs from the "
            "argument count of its op_schema, or its op_schema holds no argument list. Replay may pass the wrong "
            "arguments, so a reviewer compares the recorded inputs with the schema."
        ),
    )
    def arity_mismatch(self, index: TraceIndex) -> list[Hit]:
        """Report recorded inputs that do not fit the op_schema."""
        return self.io_hit("OPS008")

    @rule(
        "OPS009",
        name="io-cpu-missing",
        severity=WARNING,
        message="CPU operators with op_schema but no I/O",
        description=(
            "Some replay units have an op_schema that expects arguments, but record no inputs and no "
            "outputs, while at least one unit records I/O. Replay has no tensors to pass, so a reviewer "
            "confirms whether the operator needs tensors. OPS010 covers a trace where no replay unit "
            "records none."
        ),
    )
    def missing_io(self, index: TraceIndex) -> list[Hit]:
        """Report operators that need arguments but recorded none, unless every replay unit did the same."""
        if not self.recording_units:
            return []
        return self.io_hit("OPS009")

    @rule(
        OPS010,
        name="io-cpu-missing-all",
        severity=ERROR,
        message="CPU operators with op_schema but no I/O; every replay unit records none",
        description=(
            "Some replay units have an op_schema that expects arguments, but records no inputs and no "
            "outputs, and no replay unit records any. Replay cannot reconstruct the arguments of any "
            "operator in the trace. A unit whose schema takes no arguments does not count as recording. "
            "OPS009 covers a trace where at least one replay unit records I/O."
        ),
    )
    def missing_io_everywhere(self, index: TraceIndex) -> list[Hit]:
        """Report operators that recorded no arguments when every replay unit did the same."""
        count = self.io_hits["OPS009"]
        if not count or self.recording_units:
            return []
        values = {"count": count, "total": self.schema_units}
        return [Hit(self.OPS010, self.io_ids.get("OPS009", []), values, COMP_NODE)]

    @rule(
        OPS004,
        name="compute-no-cost",
        severity=ERROR,
        message="missing I/O and duration",
        description=(
            "A compute node in a captured trace has no tensor input or output (an empty field or the text of "
            "an empty list) and zero duration, and it has no child. The simulator has no cost to model for it. "
            "A wrapper with children, such as a thread root or a profiler step, takes its cost from them and "
            "is not reported."
        ),
    )
    def idle_compute(self, index: TraceIndex) -> list[Hit]:
        """Report compute leaves with no I/O and no duration; captured traces only."""
        # Modeled synthetic durations may be zero, so only captured traces count
        if index.origin is TraceOrigin.SYNTHETIC:
            return []
        leaves = self.idle - self.parents
        if not leaves:
            return []
        ids = Samples()
        for node_id in sorted(leaves):
            ids.keep(node_id)
        return [Hit(self.OPS004, ids, {"count": len(leaves)}, COMP_NODE)]

    @rule(
        OPS005,
        name="op-schema-all-missing",
        severity=ERROR,
        message="CPU operators named {family} have no op_schema; no replay unit has one",
        description=(
            "No CPU node has an op_schema (the PyTorch operator signature), so replay cannot map any part of "
            "the trace to PyTorch calls and has nothing to run. The report lists the childless CPU nodes "
            "that lack one, outside the exempt patterns and not of scope 7. OPS001 covers a trace where at "
            "least one replay unit has an op_schema. OPS003 covers a trace that also lacks such nodes. The "
            "report holds one finding per operator family."
        ),
    )
    def missing_schema_everywhere(self, index: TraceIndex) -> list[Hit]:
        """Report CPU leaves without op_schema when no replay unit has one."""
        if not self.missing_ops or self.schema_units:
            return []
        return self.schema_hits(self.OPS005)

    @rule(
        OPS006,
        name="op-schema-no-cpu-synthetic",
        severity=WARNING,
        message="no replayable CPU operators in a synthetic trace: {total} compute nodes, {schema} have op_schema",
        description=(
            "A synthetic trace has no replayable CPU operator, as generated traces may lack them by design. "
            "Replay has nothing to run, and the origin of the trace is unknown, so a reader reviews it. "
            "OPS003 covers a captured trace."
        ),
    )
    def no_cpu_ops_synthetic(self, index: TraceIndex) -> list[Hit]:
        """Report a synthetic trace with no CPU operator to replay."""
        return self.no_cpu_hits(index, self.OPS006) if index.origin is TraceOrigin.SYNTHETIC else []
