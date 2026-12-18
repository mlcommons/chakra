"""A trace read by several processes yields what one process yields."""

import copy
import random
from dataclasses import fields
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMM_COLL_NODE, COMM_SEND_NODE, COMP_NODE, AttributeProto, Node
from chakra.src.linter import parallel
from chakra.src.linter.catalog import FAMILIES, build_families, shipped_rules
from chakra.src.linter.dag_rules import DagRules
from chakra.src.linter.index_builder import IndexBuilder, TraceIndex
from chakra.src.linter.linter import lint_trace
from families import node, write_trace

ATTR_NAMES = ["rf_id", "fw_parent", "seq_id", "scope", "tid", "fw_tid", "op_schema", "is_cpu_op", "stream"]
SCHEMA = "aten::add.Tensor(Tensor self, Tensor other) -> Tensor"


def random_nodes(count: int, seed: int = 7, repeat_ids: bool = False) -> list[Node]:
    """Build nodes that exercise every family, in shuffled attribute orders."""
    rng = random.Random(seed)
    nodes = []
    for i in range(1, count + 1):
        node_id = rng.randint(1, i) if repeat_ids and i % 40 == 0 else i
        kind = rng.choice([COMP_NODE, COMP_NODE, COMM_COLL_NODE, COMM_SEND_NODE, 77])
        names = rng.sample(ATTR_NAMES, rng.randint(0, len(ATTR_NAMES)))
        attrs: dict[str, object] = {}
        for name in names:
            if name == "op_schema":
                attrs[name] = rng.choice(["", SCHEMA])
            elif name == "is_cpu_op":
                attrs[name] = rng.random() < 0.6
            elif name == "rf_id":
                attrs[name] = rng.randint(0, 3)
            elif name == "scope":
                attrs[name] = rng.randint(-1, 11)
            else:
                attrs[name] = rng.randint(0, 3)
        if kind != COMP_NODE and rng.random() < 0.5:
            attrs["comm_size"] = rng.randint(0, 2)
            attrs["comm_type"] = rng.randint(0, 12)
        built = node(node_id, kind, duration=rng.choice([0, 3]), start=rng.choice([0, 1]), name=f"op{i % 9}", **attrs)
        built.ctrl_deps.extend(rng.sample(range(0, count + 3), rng.randint(0, 2)))
        built.data_deps.extend(rng.choices(range(0, i + 1), k=rng.randint(0, 2)))
        if rng.random() < 0.7:
            built.inputs.values, built.inputs.shapes, built.inputs.types = "[1, 2]", "[[1], [2]]", "['a', 'b']"
        nodes.append(built)
    return nodes


def read(path: Path, jobs: int) -> IndexBuilder:
    """Build the index of a trace with `jobs` processes; keep the builder."""
    families = build_families(shipped_rules())
    builder = IndexBuilder(path, None, families)
    builder.build(jobs, shipped_rules())
    assert builder.index.error is None
    return builder


def listed(value: object) -> object:
    """Expose dict order, which decides which samples and ties a report shows."""
    if isinstance(value, dict):
        return [(k, listed(v)) for k, v in value.items()]
    return value


def state(builder: IndexBuilder) -> dict[str, object]:
    """Collect everything a rule can read after the pass."""
    index = builder.index
    facts = {f.name: listed(getattr(index, f.name)) for f in fields(TraceIndex) if f.name != "elapsed"}
    for family in builder.families:
        for key, value in vars(family).items():
            if not key.startswith("_"):
                facts[f"{type(family).__name__}.{key}"] = listed(vars(value) if hasattr(value, "counts") else value)
    return facts


@pytest.fixture
def force_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a small file split into many ranges."""
    monkeypatch.setattr(parallel, "MIN_PARALLEL_BYTES", 0)


@pytest.mark.usefixtures("force_shards")
@pytest.mark.parametrize("jobs", [2, 3])
@pytest.mark.parametrize("seed", range(1, 13))
def test_shards_merge_to_the_one_pass_index(tmp_path: Path, jobs: int, seed: int) -> None:
    path = write_trace(tmp_path / "t.et", random_nodes(600, seed))
    assert len(parallel.split_trace(path, jobs * parallel.RANGES_PER_JOB) or []) > 1
    one, many = read(path, 1), read(path, jobs)
    assert many.parallel, "the multiprocess read fell back to one pass"
    assert state(many) == state(one)


@pytest.mark.usefixtures("force_shards")
def test_repeated_ids_across_shards_fall_back_to_one_pass(tmp_path: Path) -> None:
    path = write_trace(tmp_path / "t.et", random_nodes(600, repeat_ids=True))
    assert state(read(path, 3)) == state(read(path, 1))


@pytest.mark.usefixtures("force_shards")
def test_a_broken_worker_fails_the_equivalence_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The shard tests must notice when the multiprocess read never completes."""

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("worker is broken")

    monkeypatch.setattr(parallel, "scan_shards", broken)
    path = write_trace(tmp_path / "t.et", random_nodes(600))
    assert not read(path, 3).parallel


@pytest.mark.usefixtures("force_shards")
def test_lint_result_does_not_depend_on_jobs(tmp_path: Path) -> None:
    path = write_trace(tmp_path / "t.et", random_nodes(600))
    one, many = lint_trace(path, jobs=1), lint_trace(path, jobs=3)
    assert many.problems == one.problems
    assert many.total == one.total
    assert many.findings == one.findings


@pytest.mark.usefixtures("force_shards")
def test_start_after_capture_does_not_depend_on_jobs(tmp_path: Path) -> None:
    # Workers never read the header, so TIM006 must compare at finish time
    meta = [AttributeProto(name="pid", uint64_val=1), AttributeProto(name="finish_ts", uint64_val=1000)]
    nodes = [node(i, start=5000 if i % 50 == 0 else 10 + i) for i in range(1, 601)]
    path = write_trace(tmp_path / "t.et", nodes, meta=meta)
    assert len(parallel.split_trace(path, 3 * parallel.RANGES_PER_JOB) or []) > 1
    one, many = lint_trace(path, jobs=1), lint_trace(path, jobs=3)
    assert any(f.rule == "TIM006" for f in one.findings)
    assert many.findings == one.findings


@pytest.mark.usefixtures("force_shards")
def test_cut_trace_reads_in_one_pass(tmp_path: Path) -> None:
    path = write_trace(tmp_path / "t.et", random_nodes(300))
    path.write_bytes(path.read_bytes()[:-5])
    assert parallel.split_trace(path, 4) is None


def test_small_trace_skips_the_workers(tmp_path: Path) -> None:
    path = write_trace(tmp_path / "t.et", random_nodes(50))
    assert read(path, 4).index.total == 50


def test_forward_dependency_flags(tmp_path: Path) -> None:
    ascending = [node(1), node(2), node(3)]
    ascending[2].ctrl_deps.extend([1, 2])
    ascending[1].data_deps.append(1)
    dag = next(f for f in read(write_trace(tmp_path / "a.et", ascending), 1).families if isinstance(f, DagRules))
    assert not (dag.forward_ctrl or dag.forward_data)
    ascending[0].ctrl_deps.append(3)
    dag = next(f for f in read(write_trace(tmp_path / "b.et", ascending), 1).families if isinstance(f, DagRules))
    assert dag.forward_ctrl and not dag.forward_data


def test_index_merge_folds_every_field() -> None:
    """A field of a type that `fold` cannot merge fails here, not in a scan."""
    early, late = TraceIndex(), TraceIndex()
    late.node_type[7], late.duplicate_ids = 1, [7]
    late.values["rf_id"] = {7: 3}
    early.merge(late)
    assert (early.node_type, early.duplicate_ids) == ({7: 1}, [7])
    assert early.values == {"rf_id": {7: 3}}


def test_every_index_field_declares_how_spans_merge() -> None:
    from dataclasses import fields

    from chakra.src.linter.index_builder import HELD, MERGE_MODES, OWN, TraceIndex

    modes = {f.name: f.metadata.get("merge") for f in fields(TraceIndex)}
    assert not [name for name, mode in modes.items() if mode not in {*MERGE_MODES, OWN, HELD}]


def test_every_family_accumulator_merges() -> None:
    """A family attribute of a type that `merge` cannot fold fails here, not in a scan."""
    for early, late in zip(build_families(shipped_rules()), build_families(shipped_rules()), strict=True):
        early.merge(late)


@pytest.mark.usefixtures("force_shards")
def test_workers_report_progress_up_to_the_total(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel, "PROGRESS_EVERY", 10)
    path = write_trace(tmp_path / "t.et", random_nodes(600))
    steps: list[tuple[int, int]] = []
    result = lint_trace(path, on_progress=lambda d, t: steps.append((d, t)), jobs=3)
    assert result.total == 600
    counts = [done for done, _ in steps]
    assert counts == sorted(counts)
    assert steps[-1] == (600, 600)


@pytest.mark.usefixtures("force_shards")
@pytest.mark.parametrize("jobs", [2, 3])
def test_a_mid_file_node_without_start_time_is_reported_with_any_jobs(tmp_path: Path, jobs: int) -> None:
    nodes = [node(i, COMP_NODE, duration=3, start=i) for i in range(1, 601)]
    path = write_trace(tmp_path / "t.et", nodes)
    shards = parallel.split_trace(path, jobs * parallel.RANGES_PER_JOB) or []
    assert len(shards) > 1
    # The lone defect is the first node of the second shard, not of the file
    nodes[shards[0].nodes].start_time_micros = 0
    write_trace(path, nodes)
    for count in (1, jobs):
        families = {type(f).__name__: f for f in read(path, count).families}
        assert not families["TimingRules"].lone_first_node, f"{count} jobs read the defect as a relative start"


def facts(family: object) -> dict[str, object]:
    """List the accumulators of a family, with dict order kept."""
    return {k: listed(vars(v) if hasattr(v, "counts") else v) for k, v in vars(family).items() if not k.startswith("_")}


@pytest.mark.parametrize("family_type", FAMILIES, ids=lambda f: f.__name__)
def test_an_empty_span_is_the_identity_of_every_family_merge(tmp_path: Path, family_type: type) -> None:
    """A fact about the first node must come from the earliest span that has a node."""
    path = write_trace(tmp_path / "t.et", random_nodes(200))
    built = next(f for f in read(path, 1).families if type(f) is family_type)
    empty = family_type.create((), shipped_rules())
    expected = facts(built)
    later_empty = copy.deepcopy(built)
    later_empty.merge(copy.deepcopy(empty))
    assert facts(later_empty) == expected, "merging an empty later span changed the family"
    earlier_empty = copy.deepcopy(empty)
    earlier_empty.merge(copy.deepcopy(built))
    assert facts(earlier_empty) == expected, "merging into an empty earlier span lost or changed a fact"
