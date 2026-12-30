"""Generated checks of the grading, and fuzzing of whole traces.

PURPOSE
The linter works in two stages. The scan turns a trace into findings, each
with a rule ID and the severity that the rule declares. Grading then turns
the findings into one verdict per use case: READY, REVIEW or NOT SUITABLE.
Part 1 checks the grading for every rule. Part 2 checks that damaged real
traces never break the linter and never contradict the grading.

WHY THE USE CASES ARE GENERATED
A use case is a user preference and anyone can write one. The shipped files
(replay, simulator, analysis) are only defaults. A table of expected
verdicts for them would copy those files and fail on every change of taste.
The tests build their own use cases instead, in every way a file can list a
rule, so the result holds for use cases that do not exist yet.

THE ORACLE
READING is the only table of expected values. It states how a use case reads
a finding: where the use case lists the rule (suitable, review or not at
all) against the severity. A re-grade replaces the severity. Every other
expected value in this file derives from that table, so no rule and no use
case needs a row of its own. The table restates the README definition of the
`suitable` and `review` lists.

THE CHECKS
Part 1 builds no traces.
  - The grid holds for UseCase.impact, over every reading and severity.
  - Every rule, read in every way, reaches the verdict that the grid gives
    and names itself as the driver. This joins the scan to the grading.
  - The worst impact wins and lists only its own rules.
  - A fatal finding rules out every reading.
Part 2 damages the converter's real reference traces at random and lints
each damaged trace. The damage knows no rule. Six checks follow.
  - The linter never raises.
  - Every finding is well formed.
  - Every verdict follows the grid, for generated and shipped use cases.
  - A second scan gives the same answer.
  - The findings do not depend on the use cases.
  - The fuzz still reaches many rules and still breaks decoding.

WHAT THEY DO NOT CHECK
  - What a rule means. A rule that stops firing, or fires too often, passes
    the fuzz. Meaning belongs to the per-family tests. Attribute, comm,
    kineto and replay compare every small input with a reference model.
    Metadata and timing enumerate small inputs. Dag, storage and the defect
    rules rely on examples.
  - The values in the shipped use case files. They are preferences.
  - Parsing of a use case file (test_linter_config.py) and the exit code of
    the gate (test_gate.py).

ANALYSIS SNAPSHOT
Measured on 2026-12-18 on branch issue-254-linter. No test asserts these
numbers. They explain why the file looks as it does.
  - Before this file, the 550 tests in tests/linter ran in 5 s and fired
    all 70 rules.
  - Silencing one rule at a time failed at least one of them, for 70 of 70
    rules. Rule firing therefore needs no new scenario tables.
  - Silencing OPS001 failed 15 of them, while this file reports nothing.
    That is the limit named above.
  - Part 1 is 116 tests that run in 0.08 s. They cover the grid on 44 cells,
    the join on 68 rules in 11 readings each (748 cells), the 2 required
    rules and the worst-impact example.
  - The default fuzz lints 300 damaged traces, and 60 of them twice more,
    in about 3.7 s. It reaches 39 of 70 rules, and 26 of its 420 scans end
    in a decode failure. The other rules need a purpose-built shape, such as
    storage, matched collectives or a non-PyTorch header, which the
    per-family tests build. An earlier probe with three synthetic shapes
    added reached 45 rules, but those need a trace builder, so this file
    keeps to real traces.
  - The long run of 3,000 damaged traces took 35 s and passed.
  - Bugs injected into the grading, one at a time, and the failures here:
      an error on a suitable rule gives only REVIEW   75
      info findings lower a verdict                   79
      grade() forgets the re-grades                    7 (the join only)
      the drivers name every gap, not the worst        4
      the first impact decides, not the worst          2

RUNNING
  - The default run takes about 4 s, almost all of it the fuzz.
  - CHAKRA_TEST_SLOW=1 raises the fuzz from 300 to 3,000 damaged traces,
    which takes about 35 s.
  - A failure names the damaged trace by number, base and damage steps. The
    seed is fixed, so a rerun repeats the same traces.
"""

import os
import random
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import AttributeProto, GlobalMetadata, Node, NodeType
from chakra.src.linter import grading, linter
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.linter_config import USE_CASE_SEVERITIES, UseCase, shipped_use_cases
from chakra.src.linter.messages import Message
from chakra.src.linter.rule_config import NOT_SUITABLE, READY, REVIEW, SEVERITIES
from chakra.src.linter.rule_family import GradedHit, Hit
from chakra.src.third_party.utils.protolib import decodeMessage, openFileRd
from families import attr, write_trace

# --- Part 1: how a use case reads a finding ---------------------------------

RULES = shipped_rules()

# The oracle. Row: where the use case lists the rule. Column: the severity.
# `fatal` is not a column. A fatal finding stops the scan, so no use case
# reads it (see the fatal test below).
READING: dict[str, dict[str, str]] = {
    "suitable": {"error": NOT_SUITABLE, "warning": REVIEW, "info": READY, "pass": READY},
    "review": {"error": REVIEW, "warning": REVIEW, "info": READY, "pass": READY},
    "unlisted": {"error": READY, "warning": READY, "info": READY, "pass": READY},
}

# Every way a use case file can read one rule: a list, then an optional
# re-grade. The loader rejects a re-grade of a rule that no list holds, so
# `unlisted` has none. That gives 5 + 5 + 1 = 11 readings.
READINGS = [
    (listed, regrade)
    for listed in READING
    for regrade in (None, *USE_CASE_SEVERITIES)
    if listed != "unlisted" or regrade is None
]


def key_of(listed: str, regrade: str | None) -> str:
    """Name a reading, for example `suitable/error` or `review/plain`."""
    return f"{listed}/{regrade or 'plain'}"


def reading_of(rule_id: str, listed: str, regrade: str | None) -> UseCase:
    """Build a use case that reads one rule in the given way."""
    key = key_of(listed, regrade)
    return UseCase(
        key,
        "SUI900",  # the dataclass does not check IDs; the loader does
        key,
        "generated",
        frozenset({rule_id}) if listed == "suitable" else frozenset(),
        frozenset({rule_id}) if listed == "review" else frozenset(),
        {rule_id: regrade} if regrade else {},
    )


def grid_impact(listed: str, regrade: str | None, severity: str) -> str:
    """Look up the impact in the grid; a re-grade replaces the severity."""
    return READING[listed][regrade or severity]


def test_the_grid_has_a_column_for_every_severity_a_use_case_can_read() -> None:
    # A misspelled key would shrink every check below without any failure
    for listed, row in READING.items():
        assert set(row) == set(USE_CASE_SEVERITIES), listed


@pytest.mark.parametrize("severity", USE_CASE_SEVERITIES)
@pytest.mark.parametrize(("listed", "regrade"), READINGS)
def test_a_finding_has_the_impact_the_grid_gives(listed, regrade, severity) -> None:
    use_case = reading_of("R1", listed, regrade)
    assert use_case.impact("R1", severity) == grid_impact(listed, regrade, severity)


# The join of the scan and the grading. One bare hit per rule goes through
# the real grade() into a result, and the result is asked for the verdict of
# each reading. The hit is the one that test_gap_policy.py builds. All the
# readings sit in one dict, as they would in one run, so grade() also sees
# the re-grades. That matters: a rule at info or pass is a gap only when some
# use case re-grades it. The required rules are fatal and take the next test.
READABLE = [rule.id for rule in RULES.values() if not rule.required]


@pytest.mark.parametrize("rule_id", READABLE)
def test_a_rule_reaches_every_reading_as_the_grid_says(rule_id) -> None:
    severity = RULES[rule_id].severity
    use_cases = {key_of(*reading): reading_of(rule_id, *reading) for reading in READINGS}
    hit = GradedHit.of(Hit(rule_id, [1], {"count": 1, "total": 1, "family": "f"}), severity)
    graded = grading.grade([hit], RULES, use_cases, lambda _: Message("gap", 1))
    result = grading.TraceResult(gaps=graded.gaps, use_cases=use_cases)
    for listed, regrade in READINGS:
        key = key_of(listed, regrade)
        want = grid_impact(listed, regrade, severity)
        assert (result.status(key)[0], result.causes(key)) == (want, [] if want == READY else [rule_id]), key


# A fatal finding is not read per use case. The scan stops and every use
# case is NOT SUITABLE, whatever its lists say. Re-grades are left out: the
# loader refuses to re-grade a required rule.
@pytest.mark.parametrize("rule_id", [rule.id for rule in RULES.values() if rule.required])
def test_a_fatal_finding_rules_out_every_reading(rule_id) -> None:
    use_cases = {key_of(*r): reading_of(rule_id, *r) for r in READINGS if r[1] is None}
    result = grading.TraceResult(problems=[Message("decode failed")], fatal_rule=rule_id, use_cases=use_cases)
    for key in use_cases:
        assert (result.status(key)[0], result.causes(key)) == (NOT_SUITABLE, [rule_id]), key


# Two findings against three use cases built here. The strict one lists both
# rules as suitable, the lenient one as review, the blind one not at all.
# Rule B is a warning and comes first. Rule A is an error. The worst impact
# decides, not the first, and only the rules at that impact are the drivers.
def test_the_worst_impact_decides_and_names_its_rules() -> None:
    strict = UseCase("strict", "SUI901", "Strict", "generated", frozenset({"A", "B"}))
    lenient = UseCase("lenient", "SUI902", "Lenient", "generated", frozenset(), frozenset({"A", "B"}))
    blind = UseCase("blind", "SUI903", "Blind", "generated")
    gaps = [grading.Finding("B", "warning", "b"), grading.Finding("A", "error", "a")]
    result = grading.TraceResult(gaps=gaps, use_cases={u.key: u for u in (strict, lenient, blind)})
    assert {k: (result.status(k)[0], result.causes(k)) for k in result.use_cases} == {
        "strict": (NOT_SUITABLE, ["A"]),
        "lenient": (REVIEW, ["B", "A"]),
        "blind": (READY, []),
    }


# --- Part 2: damaged real traces ---------------------------------------------

FUZZ_SEED = 2026
FUZZ_COUNT = 3000 if os.environ.get("CHAKRA_TEST_SLOW") == "1" else 300
BYTE_DAMAGE = 0.1  # share of damaged traces whose encoded bytes are damaged too
SAMPLE_EVERY = 5  # every fifth trace is also linted twice more (see Run)
# Guards the fuzz itself: if the damage stopped varying, every other check
# would still pass. The default run reaches 39 of 70 rules; 20 leaves margin.
REACH_FLOOR = 20

REFERENCES = Path(__file__).parents[1] / "data" / "reference_outputs.tar.gz"

# The use cases of every fuzz run: three built here, then the shipped ones as
# extra readings. The grid judges all of them; no shipped value is expected.
ALL_RULES = frozenset(RULES)
STRICT = UseCase("strict", "SUI901", "Strict", "generated", ALL_RULES)
LENIENT = UseCase("lenient", "SUI902", "Lenient", "generated", frozenset(), ALL_RULES)
BLIND = UseCase("blind", "SUI903", "Blind", "generated")
USE_CASES = {u.key: u for u in (STRICT, LENIENT, BLIND)} | shipped_use_cases()


@dataclass
class Trace:
    """A trace held in memory, so that the damage operators can edit it."""

    version: str
    header: list[AttributeProto]
    nodes: list[Node]


def read_trace(path: Path) -> Trace:
    """Decode a trace file into memory."""
    handle = openFileRd(str(path))
    header = GlobalMetadata()
    decodeMessage(handle, header)
    nodes: list[Node] = []
    while True:
        built = Node()
        if not decodeMessage(handle, built):
            break
        nodes.append(built)
    handle.close()
    return Trace(header.version, list(header.attr), nodes)


@pytest.fixture(scope="module")
def bases(tmp_path_factory) -> dict[str, Trace]:
    """Decode the converter's reference traces: three real shapes.

    They are an older host trace, a host-only trace and a linked host and
    device trace, so no trace here is hand-built.
    """
    folder = tmp_path_factory.mktemp("bases")
    with tarfile.open(REFERENCES) as archive:
        for member in [m for m in archive.getmembers() if m.name.endswith(".et")]:
            member.name = member.name.removeprefix("reference_outputs/").replace("/", "_")
            archive.extract(member, folder, filter="data")
    return {path.stem: read_trace(path) for path in sorted(folder.glob("*.et"))}


# The damage operators. None of them knows a rule, so a rule is reached only
# by accident, and what a rule means is not judged here. Each edits a private
# copy: the bases are shared by every damaged trace.
ODD_VALUES: list[object] = [0, -1, 2**40, "", "x", True, "[1, 2]", "[[1]]", "nan"]


def own(trace: Trace, index: int) -> Node:
    """Swap in a private copy of one node, so the shared base stays intact."""
    clone = Node()
    clone.CopyFrom(trace.nodes[index])
    trace.nodes[index] = clone
    return clone


def any_node(rng: random.Random, trace: Trace) -> Node:
    """Return a private copy of a random node."""
    return own(trace, rng.randrange(len(trace.nodes)))


def attribute_holder(rng: random.Random, trace: Trace) -> Node | None:
    """Return a private copy of a random node that has attributes, if any."""
    holders = [i for i, n in enumerate(trace.nodes) if n.attr]
    return own(trace, rng.choice(holders)) if holders else None


def drop_node(rng: random.Random, trace: Trace) -> None:
    """Remove a node; its children now point at nothing."""
    del trace.nodes[rng.randrange(len(trace.nodes))]


def repeat_node(rng: random.Random, trace: Trace) -> None:
    """Insert a node twice, so that an ID repeats."""
    index = rng.randrange(len(trace.nodes))
    trace.nodes.insert(index, trace.nodes[index])


def add_dependency(rng: random.Random, trace: Trace) -> None:
    """Point a node at itself, at another node, at a missing node or at 0."""
    node = any_node(rng, trace)
    target = rng.choice([node.id, rng.choice(trace.nodes).id, node.id + 10**6, 0])
    (node.ctrl_deps if rng.random() < 0.5 else node.data_deps).append(target)


def drop_attribute(rng: random.Random, trace: Trace) -> None:
    """Delete one attribute, so that some rule input is missing."""
    node = attribute_holder(rng, trace)
    if node is not None:
        del node.attr[rng.randrange(len(node.attr))]


def retype_attribute(rng: random.Random, trace: Trace) -> None:
    """Give an attribute another type or an odd value."""
    node = attribute_holder(rng, trace)
    if node is not None:
        slot = rng.randrange(len(node.attr))
        node.attr[slot].CopyFrom(attr(node.attr[slot].name, rng.choice(ODD_VALUES)))


def graft_attribute(rng: random.Random, trace: Trace) -> None:
    """Copy an attribute onto a node of another kind."""
    donors = [n for n in trace.nodes if n.attr]
    if donors:
        any_node(rng, trace).attr.append(rng.choice(list(rng.choice(donors).attr)))


def change_node_type(rng: random.Random, trace: Trace) -> None:
    """Give a node another type, or one that the schema does not know."""
    any_node(rng, trace).type = rng.choice([*NodeType.values(), 99])


def change_timing(rng: random.Random, trace: Trace) -> None:
    """Set a duration and a start to zero, tiny or enormous."""
    node = any_node(rng, trace)
    node.duration_micros = rng.choice([0, 1, 10**9, 2**40])
    node.start_time_micros = rng.choice([0, 1, 10**9])


def shuffle_nodes(rng: random.Random, trace: Trace) -> None:
    """Reorder the nodes, so that parents can come after their children."""
    rng.shuffle(trace.nodes)


def blank_name(rng: random.Random, trace: Trace) -> None:
    """Remove a node name."""
    any_node(rng, trace).name = ""


def break_io(rng: random.Random, trace: Trace) -> None:
    """Garble the recorded inputs of a node."""
    node = any_node(rng, trace)
    node.inputs.values = rng.choice(["x[", "", "[1]"])
    node.inputs.shapes = rng.choice(["", "[[1]]", "[["])


def damage_header(rng: random.Random, trace: Trace) -> None:
    """Blank or change the version, or drop or retype one header attribute."""
    kind = rng.choice(["version", "drop", "retype"])
    if kind == "version" or not trace.header:
        trace.version = rng.choice(["", "0.0.1", "999", "x"])
    elif kind == "drop":
        del trace.header[rng.randrange(len(trace.header))]
    else:
        slot = rng.randrange(len(trace.header))
        trace.header[slot] = attr(trace.header[slot].name, rng.choice(ODD_VALUES))


MUTATIONS = [
    drop_node,
    repeat_node,
    add_dependency,
    drop_attribute,
    retype_attribute,
    graft_attribute,
    change_node_type,
    change_timing,
    shuffle_nodes,
    blank_name,
    break_io,
    damage_header,
]


def damaged(rng: random.Random, base: Trace) -> tuple[Trace, list[str]]:
    """Copy a base trace and apply one to four random operators to the copy."""
    trace = Trace(base.version, list(base.header), list(base.nodes))
    steps: list[str] = []
    for step in rng.choices(MUTATIONS, k=rng.randint(1, 4)):
        if trace.nodes:
            step(rng, trace)
            steps.append(step.__name__)
    return trace, steps


def damage_bytes(rng: random.Random, path: Path) -> str:
    """Truncate the file, flip a few bits or insert garbage; name the damage."""
    data = bytearray(path.read_bytes())
    kind = rng.choice(["truncate", "flip", "garbage"])
    if kind == "truncate":
        del data[rng.randrange(1, len(data)) :]
    elif kind == "flip":
        for _ in range(rng.randint(1, 3)):
            data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
    else:
        at = rng.randrange(len(data))
        data[at:at] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
    path.write_bytes(bytes(data))
    return f"bytes:{kind}"


# What the rules said, whatever the use cases do with it. A finding is in
# `findings` or, at info and pass, in `notes`; together they hold every hit.
Hits = frozenset[tuple[str, str, int | None, tuple[int, ...]]]
Outcome = tuple[Hits, dict[str, tuple[str, list[str]]]]


def hits_of(result: grading.TraceResult) -> Hits:
    """Reduce a result to its hits: rule, severity, count and sample node IDs."""
    return frozenset((f.rule, f.severity, f.count, tuple(f.ids)) for f in [*result.findings, *result.notes])


def outcome(result: grading.TraceResult) -> Outcome:
    """Reduce a result to its hits and the verdict and drivers per use case."""
    return hits_of(result), {k: (result.status(k)[0], result.causes(k)) for k in result.use_cases}


@dataclass
class Run:
    """One linted damaged trace."""

    where: str  # number, base and damage steps; names the trace in a failure
    result: grading.TraceResult
    again: Outcome | None = None  # a second scan; sampled traces only
    alone: Hits | None = None  # the hits when one use case is given; sampled only


@dataclass
class Fuzz:
    """Every damaged trace of one fuzz run, and the ones that crashed."""

    runs: list[Run] = field(default_factory=list)
    crashes: list[str] = field(default_factory=list)


def lint_damaged(path: Path, where: str, sampled: bool) -> Run:
    """Lint a damaged trace; a sampled one is also linted again and with one use case."""
    run = Run(where, linter.lint_trace(path, use_cases=USE_CASES))
    if sampled:
        run.again = outcome(linter.lint_trace(path, use_cases=USE_CASES))
        run.alone = hits_of(linter.lint_trace(path, use_cases={"blind": BLIND}))
    return run


@pytest.fixture(scope="module")
def fuzz(bases, tmp_path_factory) -> Fuzz:
    """Damage the real traces at random and lint every damaged trace once."""
    rng = random.Random(FUZZ_SEED)
    path = tmp_path_factory.mktemp("damaged") / "damaged.et"
    found = Fuzz()
    for index in range(FUZZ_COUNT):
        name = rng.choice(sorted(bases))
        trace, steps = damaged(rng, bases[name])
        write_trace(path, trace.nodes, trace.header, trace.version)
        if rng.random() < BYTE_DAMAGE:
            steps.append(damage_bytes(rng, path))
        where = f"trace {index} of {name} after {steps}"
        try:
            found.runs.append(lint_damaged(path, where, index % SAMPLE_EVERY == 0))
        except Exception as exc:  # any crash is a defect; name the trace
            found.crashes.append(f"{where}: {exc!r}")
    return found


# The grid again, applied to a whole result. The worst gap decides, the
# drivers are the rules at that impact, and a fatal result is NOT SUITABLE
# with the fatal rule as the only driver. Gaps are empty in a fatal result.
ORDER = [READY, REVIEW, NOT_SUITABLE]  # worst last


def listing(use_case: UseCase, rule_id: str) -> str:
    """Return where a use case lists a rule."""
    if rule_id in use_case.suitable:
        return "suitable"
    return "review" if rule_id in use_case.review else "unlisted"


def expected_verdict(result: grading.TraceResult, use_case: UseCase) -> tuple[str, list[str]]:
    """Derive the verdict and its drivers from the grid alone."""
    if result.problems:
        return NOT_SUITABLE, [result.fatal_rule]
    impacts = [
        (gap.rule, READING[listing(use_case, gap.rule)][use_case.severity.get(gap.rule, gap.severity)])
        for gap in result.gaps
    ]
    worst = max((impact for _, impact in impacts), key=ORDER.index, default=READY)
    if worst == READY:
        return READY, []
    return worst, list(dict.fromkeys(rule for rule, impact in impacts if impact == worst))


def malformed(result: grading.TraceResult) -> list[str]:
    """Name what is wrong with the shape of a result's findings."""
    wrong = []
    for finding in [*result.findings, *result.notes, *result.gaps]:
        text = finding.text()
        if finding.rule not in RULES:
            wrong.append(f"unknown rule {finding.rule}")
        if finding.severity not in SEVERITIES:
            wrong.append(f"{finding.rule} has severity {finding.severity!r}")
        if finding.count is not None and finding.count < 1:
            wrong.append(f"{finding.rule} counts {finding.count}")
        # An unrendered placeholder leaves braces in the text
        if not text or "{" in text or "}" in text:
            wrong.append(f"{finding.rule} has empty text or an unfilled field: {text[:60]!r}")
    return wrong


# Check 1. A damaged trace is a user's problem to report, never a crash.
def test_no_damaged_trace_crashes_the_linter(fuzz) -> None:
    assert fuzz.crashes == []


# Check 2. Every finding names a known rule and a valid severity, counts at
# least one item and has fully rendered text.
def test_every_finding_is_well_formed(fuzz) -> None:
    for run in fuzz.runs:
        problems = malformed(run.result)
        assert not problems, f"{run.where}: {problems}"


# Check 3. The real linter and the grid agree on every verdict and every
# driver, for the generated use cases and for the shipped ones alike.
def test_every_verdict_follows_the_grid(fuzz) -> None:
    for run in fuzz.runs:
        for key, use_case in run.result.use_cases.items():
            got = (run.result.status(key)[0], run.result.causes(key))
            assert got == expected_verdict(run.result, use_case), f"{run.where}, use case {key}"


# Check 4. Scanning the same file twice gives the same hits and verdicts.
def test_a_second_scan_gives_the_same_answer(fuzz) -> None:
    for run in fuzz.runs:
        if run.again is not None:
            assert run.again == outcome(run.result), run.where


# Check 5. The rules never see the use cases: the hits are the same whether
# six use cases are given or one that lists nothing.
def test_the_findings_do_not_depend_on_the_use_cases(fuzz) -> None:
    for run in fuzz.runs:
        if run.alone is not None:
            assert run.alone == hits_of(run.result), run.where


# Check 6. A fuzz that stopped varying would pass the checks above, so the
# run must still reach many rules and still produce decode failures.
def test_the_fuzz_still_reaches_many_rules_and_decode_failures(fuzz) -> None:
    reached = {rule for run in fuzz.runs for rule, *_ in hits_of(run.result)}
    assert len(reached) >= REACH_FLOOR, sorted(reached)
    assert any(run.result.problems for run in fuzz.runs)
