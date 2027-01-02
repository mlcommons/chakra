# The Chakra linter

- **Problem:** teams share traces without a standard check, so defects surface late as misleading results in a downstream tool.
- **Entry point:** runs standalone on finished `.et` files, with no other Chakra tool, as a quality gate before replay, simulation or analysis.
  - **Python API:** `lint_trace` in [linter.py](linter.py) returns the findings in memory. With `jobs` above 1, call it below an `if __name__ == "__main__":` guard, as worker processes import the calling script again.
- **Grading:** grades each trace per default use case: replay, simulator and analysis.
- **Rating:** each use case lists the rules it reads, and the worst severity sets the degree of usability.
- **Output:** a verdict per use case (`READY`, `REVIEW` or `NOT SUITABLE`) with the specific reason for each gap.

## Contents

- [Quick start: Just lint my trace](#quick-start-just-lint-my-trace)
- [Limits: What the linter cannot see](#limits-what-the-linter-cannot-see)
- [How it works: From trace to use case verdict](#how-it-works-from-trace-to-use-case-verdict)
  - [Trace](#trace)
  - [Index](#index)
  - [Rules](#rules)
  - [Findings](#findings)
  - [Grade](#grade)
  - [Use cases](#use-cases)
  - [Verdicts: Replay, Simulator, Analysis](#verdicts-replay-simulator-analysis)
- [Extending the linter](#extending-the-linter)
  - [Terms](#terms)
  - [Where a rule reads its data](#where-a-rule-reads-its-data)
  - [1. Add a rule that tests one node](#1-add-a-rule-that-tests-one-node)
  - [2. Add a rule that counts across nodes](#2-add-a-rule-that-counts-across-nodes)
  - [3. Read a node attribute](#3-read-a-node-attribute)
  - [4. Add a fact](#4-add-a-fact)
  - [5. Add a use case](#5-add-a-use-case)
  - [6. Change how a use case reads a rule](#6-change-how-a-use-case-reads-a-rule)
  - [7. Change a rule](#7-change-a-rule)
  - [8. Add a family](#8-add-a-family)
  - [Check your work](#check-your-work)

## Quick start: Just lint my trace

```bash
chakra_linter traces/ --use-case replay --report-output report.md
```

- From a source checkout, `just linter traces/ --use-case replay` runs the same command through `uv`.
- The command grades every `.et` file directly under `traces/` and writes a Markdown report.
- `.et` files in subfolders are never skipped silently: the run stops with exit `2` unless `--recursive` is given, which grades them too.
- `--use-case` names the consumer of the trace, such as `replay`, `simulator`, `analysis`, or the path of a use case `.toml` file.
- A use case lists the rules that matter to its consumer and sets the verdict. Its verdict sets the exit code, so it gates the run.
- The report still lists every shipped use case. Only the chosen one sets the exit code.

| Exit code | Meaning |
|-----------|---------|
| `0` | The chosen use case grades every trace `READY` or `REVIEW`. |
| `1` | At least one trace is `NOT SUITABLE` for the chosen use case. |
| `2` | The run cannot gate: no `--use-case`, an unknown use case, an unreadable use case file, a missing input path, no `.et` trace found, an input folder that holds no `.et` trace, `.et` files in subfolders without `--recursive`, a use case file that reuses a shipped ID or name, a `--set` or `[rules.<selector>]` setting the linter cannot honor (such as `severity = "eror"`), a `[severity]` entry for a rule the use case does not list, or an output folder that does not exist. |

- `REVIEW` does not gate. A person decides.
- An `error` finding that the chosen use case does not list never changes the exit code.
- `--list-rules` and `--list-use-cases` need no `--use-case`.

### Options

| Option | Effect |
|--------|--------|
| `--recursive` | Grade traces in subfolders, also below symlinked folders. |
| `--report-output FILE` | Write the report; `-` prints it to stdout and replaces the console output. |
| `--report-format markdown\|html` | Format of the report. |
| `--cli-output FILE` | Also save the console output without color. |
| `--cli-format text\|json\|sarif` | Format of the `--cli-output` file. JSON entries carry a `schemaVersion`. SARIF suits code-scanning dashboards. |
| `--cli-color auto\|always\|never` | Color of the console output. |
| `--jobs N` | Processes that decode a large trace; `0` picks one per core up to 8, `1` reads in one process. |
| `--log-level LEVEL` | Verbosity of messages on stderr. |

- Memory grows with the node count: about 1.8 KB per node, so a trace of 10 million nodes needs about 18 GB. With `--jobs`, the parent process peaks about 40% higher.
- `--set <selector>.severity=<level>` and a `[rules.<selector>]` table with `severity` win over the `[severity]` re-grades of the use case file: a finding that prints as `info` never fails the gate.

## Limits: What the linter cannot see

- A trace cut at a message boundary reads as a shorter, complete trace. The format has no node count or end marker, so the linter cannot tell the two apart. Only a cut inside a message fails (`MET009`). Compare the node count in `MET012` with the count of the producer.
- The PyTorch converter writes no Chakra `version` and no `start_time_micros`. `MET001` skips a PyTorch-derived trace for that reason, and `TIM004` reports only a trace in which some nodes have a start time and others do not.
- Storage is an evolving concept, and no tracer emits storage nodes yet. `STO005` (unknown operation type) and `STO012` (undefined `data_op`) depend on enums that will grow, so both have severity `warning`. The other structural storage rules stay at `error`. Revisit the grades when the first tracing mechanic emits a storage trace.
- A trace cut at a node boundary or changed in a value, name or size stays valid and reads as READY. The format has no checksum, so the linter cannot detect such damage.
- `DAG006` (a cycle that needs both `ctrl_deps` and `data_deps`) is an error in every use case: the verdict is NOT SUITABLE and the run exits `1`. A consumer that waits on both fields deadlocks on it. A consumer that orders the two fields separately may tolerate the loop; grade `DAG006` lower for that use case in `[severity]` (see "Change how a use case reads a rule").
- `MET008` flags a schema older than the converter supports, not a newer one, because the converter only warns about a newer schema.
- Only the synthetic trace generator writes `comm_src` and `comm_dst`, so a converted trace with sends or receives fails `COM005` and `COM006`. Replay and simulator read both as `review` items; a negative peer rank (`COM012`) still gates the simulator.
- The linter pairs no send with a receive: a missing receive passes. It checks plausibility (`TIM006` a node longer than one day, `COM011` a collective above 1 PiB), timing causality (`TIM005` a node that starts before a node it depends on) and a negative peer rank (`COM012`), but only inside one trace. It compares no ranks.
- It does not compare `start_time_micros` with the `finish_ts` of the header. In the real trace checked, the `finish_ts` window is shorter than one node, so the two do not share a clock, and no rule reads `finish_ts`.
- Dependency `0` marks a thread root in real traces, so `DAG002` never reports it.
- `MET001` has severity `info`. The `version` field of the global metadata is optional in the proto3 schema, no tool in the repository reads it, and only the synthetic trace generator writes it (as `1.0.0`). The schema does not define the value: the Chakra schema version is the likely intent, and the tracer version is in the `schema` attribute (`MET002`).
- A trace with no PyTorch marker, no stream attribute and no capture header reads as generated. The timing, device and operator checks skip it, and `MET014` notes it. A damaged capture that lost its attributes looks the same, so analysis grades `MET014` as an error and replay grades `OPS006` as an error.
- `KIN001` looks for nodes on a device stream (a stream other than 0), because the converter writes stream 0 on every CPU operator. A genuine CPU-only capture fails it; disable `KIN001` for such captures. A trace from a converter before the `stream` attribute (#221) holds device nodes (`is_cpu_op` false) without it: `KIN004` names that case and `KIN001` stays silent, so the message tells the reader to regenerate the trace.
- `OPS004` skips a compute node with children, such as a thread root or a profiler step, because the children carry its cost.
- Replay units follow the operator test of the current PARAM `et_replay` ([`detect_type`](https://github.com/facebookresearch/param/blob/46a08c8d31902d17060f61083a797362b8ca67c2/et_replay/execution_trace.py#L278-L290), checked at commit `46a08c8`, 2026-12-08). A node with an `op_schema` is an operator, and replay runs the outermost one with its whole subtree. A node without one is a label, which replay skips without an error, so `OPS001` asks a reviewer whether such a node stands for work. The `et_replay` of July 2024 (commit `7b19f58`) treats every node as an operator unless its name starts with a label marker, and the linter does not follow it.
- The linter models the exceptions of that test by name only. `record_param_comms` calls and Triton kernels run without an `op_schema`, so the exempt list of `OPS001` skips them, but neither counts as a replay unit: a trace whose only operators are such nodes reads as having nothing to replay (`OPS003`). A `c10d::` operator with an `op_schema` is a label for `et_replay`, yet the linter counts it as a replay unit.
- A childless CPU node with no `op_schema` and `scope` 7 (`USER_SCOPE`, a label from `record_function`) never counts toward `OPS001` or `OPS005`, so a custom label cannot lower the replay verdict from READY to REVIEW. A label that wraps real work but has no children is skipped too. `OPS011` (info) counts every such node per scope (`FUNCTION`, `BACKWARD_FUNCTION`, `USER_SCOPE`, the other `RecordScope` values, `none` without a scope) so a reader sees what the check skipped. Other scopes count unless the name matches the exempt list of `OPS001`.
- No share of the trace sets a replay verdict on the schema and I/O rules. `OPS005` (NOT SUITABLE) fires when no replay unit has an `op_schema`, and `OPS010` (NOT SUITABLE) when every replay unit has an `op_schema` that expects arguments and records no I/O. `OPS001` and `OPS009` (REVIEW) report every other gap, and their counts inform only.
- `COM001` and `TIM001` still read a share: `COM001` fires when device communication nodes number fewer than half of the host-side calls, and `TIM001` when every node of a type (above 5% of the nodes) or every device node has zero duration.

## How it works: From trace to use case verdict

- One lint run flows left to right. Select a stage to jump to its section.

| [**1. Trace**](#trace) | ➜ | [**2. Index**](#index) | ➜ | [**3. Rules**](#rules) | ➜ | [**4. Findings**](#findings) | ➜ | [**5. Grade**](#grade) | ➜ | [**6. Use cases**](#use-cases) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **In:**<br/>an `.et` file | | **In:**<br/>node messages | | **In:**<br/>the index<br/>rule settings | | **In:**<br/>hits<br/>severities<br/>message templates | | **In:**<br/>findings<br/>rule severities<br/>use case re-grades | | **In:**<br/>gaps<br/>`suitable` and `review` lists |
| **Out:**<br/>a header and one message per node | | **Out:**<br/>facts and counters in a `TraceIndex` | | **Out:**<br/>hits: rule ID, count, sample node IDs | | **Out:**<br/>one worded finding per fired rule | | **Out:**<br/>findings, notes and gaps | | **Out:**<br/>[`READY`, `REVIEW` or `NOT SUITABLE`](#verdicts-replay-simulator-analysis) per use case |

### Trace

- The input is one Chakra execution trace (`.et` file): a metadata header followed by one message per node.

### Index

- `IndexBuilder` in [index_builder.py](index_builder.py) reads the trace once and fills a `TraceIndex`. Rules read the index and never re-read the file.
- A **fact** is one value per node, kept in a dictionary keyed by node ID. Examples: `node_type`, `duration`, `name`, `ctrl_deps`, `data_deps`.
- The build runs in these steps:
  1. Prescan: count nodes from the length prefixes without decoding. This gives progress totals; `split_trace` computes the shard sizes.
  2. Header: decode the first message into `index.header`.
  3. Node loop: decode each node once and call `add(node)`.
  4. Per node, `add` copies the compact facts into the index dictionaries and records which attributes the node carries as bits in `attr_mask`.
  5. Per node, `add` also stores the values of the attributes that families list in `stored_attrs`, then calls `observe(node, index)` on each family that declares the node type.
- Large traces split into byte ranges (shards). Worker processes build one index per shard, and `TraceIndex.merge` folds them in file order.
- Each field declares its merge mode with `fact(mode, factory)`:
  - `disjoint`: dictionaries keyed by node ID. A repeated ID across shards falls back to a one-pass read.
  - `counter`: counts add per key.
  - `nested`: dictionaries of dictionaries.
  - `union` and `extend`: sets and lists.
- A read failure leaves `index.error` set, and `lint_trace` reports the cause.
- To add a fact, see [4. Add a fact](#4-add-a-fact).

### Rules

- A **rule** detects one defect in a trace.
- A rule declares a severity: `fatal`, `error`, `warning`, `info` or `pass`.
- A rule knows nothing about who consumes the trace.

### Findings

- A **finding** is the record a rule leaves when it fires. A rule that finds nothing leaves no finding.
- A finding holds the rule ID, severity, message, node count and sample node IDs.
- A rule produces one finding per trace, not one per node. Forty unnamed nodes give one finding with a count of 40.
- The `Finding` class in [grading.py](grading.py) defines the record.

### Grade

- `grade()` in [grading.py](grading.py) sorts the findings of the trace. It does not name a verdict.
  - Findings: every hit that is not a pass. The report shows them.
  - Notes: hits of severity `info` or `pass`. They inform and never lower a verdict.
  - Gaps: hits that can lower a verdict. A rule is a gap by default, or when a use case re-grades it in `[severity]`.

### Use cases

- A **use case** is a consumer of the trace: replay, simulator or analysis. Each use case needs different data, so it cares about different defects.
- [use_cases/](use_cases) holds one `.toml` file per use case. The file name is the use case key. Each file lists the rules the use case reads:
  - `suitable`: the use case cannot work without the rule. An `error` gives `NOT SUITABLE`, a `warning` gives `REVIEW`.
  - `review`: the rule matters, but a person can accept the risk. An `error` or `warning` gives `REVIEW`.
  - Unlisted: the use case ignores the rule.
- `[severity]` grades a rule at another severity for that use case only.

### Verdicts: Replay, Simulator, Analysis

- `TraceResult.status()` in [grading.py](grading.py) sets the impact of every gap per use case, from the lists in the use case files.
- The worst impact wins: `READY`, then `REVIEW`, then `NOT SUITABLE`.
- A fatal finding stops the scan and makes every use case `NOT SUITABLE`.
- One defect can give different verdicts. Example: replay reads communication node attributes (`COM002` to `COM008`) as `review` items, because it takes communication data from host-side operators. Another use case can list the same rules under `suitable`, so the same defect gives it a stricter verdict.

## Extending the linter

- Start from the goal. Each task names the file to edit, the steps and the check that proves the change.

| Goal | Example | Task |
|------|---------|------|
| Flag a defect that one node shows | "Flag every compute node that has no name." | [1. Add a rule that tests one node](#1-add-a-rule-that-tests-one-node) |
| Flag a defect that needs several nodes or a lookup | "Flag every node that depends on a node ID that does not exist." | [2. Add a rule that counts across nodes](#2-add-a-rule-that-counts-across-nodes) |
| Read the value of a node attribute in a rule | "Flag a communication node that lacks the `comm_size` attribute (`COM003`)." | [3. Read a node attribute](#3-read-a-node-attribute) |
| Record a new per-node value in the index | "Keep the type of each parent node so a rule can compare it with the child." | [4. Add a fact](#4-add-a-fact) |
| Give a new consumer its own verdict | "Screen traces before replay with a separate triage verdict." | [5. Add a use case](#5-add-a-use-case) |
| Change how a use case treats a rule | "Treat `COM002` as a `review` item for replay but a blocker for the simulator." | [6. Change how a use case reads a rule](#6-change-how-a-use-case-reads-a-rule) |
| Change a rule's text, severity or default state | "Lower `DAG004` (repeated dependency ID) from `error` to `warning`." | [7. Change a rule](#7-change-a-rule) |
| Group rules in a new module | "Add a `NET` family for network rules in `net_rules.py`." | [8. Add a family](#8-add-a-family) |

### Terms

- **Rule**: detects one defect and has an ID such as `DAG003`, a name, a severity and a message.
- **Family**: a class in a `*_rules.py` module that owns the rules of one area and one ID prefix, such as `DAG`.
- **Accumulator**: a counter that a family sets in `__init__` and updates in `add` during the single pass.
- **Fact**: one value per node in a `TraceIndex` field, such as `name` or `duration`.
- **Attribute**: a name and value pair on a node in the `.et` file. The index always records which attributes a node carries. It keeps an attribute value only when a family lists it in `stored_attrs`.
- **Use case**: a consumer of the trace, declared in [use_cases/](use_cases), that lists the rules it reads.

### Where a rule reads its data

- During the pass, `when` and `add` receive the whole node. A rule that reads fields of the node itself needs no fact.
- After the pass, a `@rule` method receives the index. A rule that compares nodes reads facts there.
- Pick the lowest row that holds the data:

| The rule needs | Use | Task |
|----------------|-----|------|
| A field of the current node | `node.<field>` inside `when` or `add` | 1, 2 |
| Whether the node has an attribute | `index.has_attr(node_id, name)` | none |
| The value of an attribute | `stored_attrs` and `index.value(name, node_id)` | 3 |
| A value of another node | an index fact such as `index.name[node_id]` | 4 |
| A value only this family uses | an accumulator in `__init__` | 2 |

### 1. Add a rule that tests one node

- Use this when one node alone shows the defect. Example: a compute node with no name.
- Edit the family module. The generator also lists the rule under `review` in every file of [use_cases/](use_cases).

1. Generate the stub. The command picks the next free ID, writes the stub into the family module and lists the rule under `review` in every use case:

   ```bash
   just new-rule DAG dag-unnamed-node COMP_NODE
   ```

2. Fill in the stub in the family module:

   ```python
   DAG007 = defect(
       "DAG007",
       node_type=COMP_NODE,
       when=lambda node: not node.name,  # true for a defective node
       flagged=Node(id=1, type=COMP_NODE),  # the rule must flag this node
       clean=Node(id=2, type=COMP_NODE, name="matmul"),  # the rule must not flag this one
       name="dag-unnamed-node",
       severity=WARNING,
       message="{count} compute nodes without a name",
       description="A compute node has an empty name. Reports cannot identify it.",
   )
   ```

3. Decide which use cases need the rule, as in [task 6](#6-change-how-a-use-case-reads-a-rule).
4. Run the tests: `just test-linter`.

- The tests fail until `when`, both example nodes, the message and the description are real. A leftover `TODO` also fails.
- The catalog test runs the two example nodes of every `defect`, so no test file needs an edit.
- The `defect` helper is in [rule_family.py](rule_family.py).

### 2. Add a rule that counts across nodes

- Use this when the defect needs several nodes, a lookup, or state kept during the pass.
- Edit the family module, the files of [use_cases/](use_cases) and a test file.

1. Name the ID once in the family class: `DAG007 = "DAG007"` (the next free ID of the family).
2. In `add(node, index)`, call `self.flag(self.DAG007, node)` for each defective node. The base class counts it, keeps sample IDs and merges shards.
3. Declare the rule with `@rule("DAG007", ...)`. Use the arguments of [task 1](#1-add-a-rule-that-tests-one-node) except `node_type`, `when` and the examples.
4. Return `self.hits(self.DAG007)` from the decorated method. Resolve cross-node checks there. The method runs once after the pass.
5. List the ID in the `suitable` or `review` list of each use case, as in [task 6](#6-change-how-a-use-case-reads-a-rule).
6. Add a test beside the family, such as [test_dag_rules.py](../../tests/linter/test_dag_rules.py). Cover one clean node and one defective node.

- Own counter: set it in `__init__` as a number, `Counter`, `set`, `list`, `Samples`, `SampleMap` or `Peak`. The base class merges it by type, so never write `merge`.
- New message placeholder: declare it in the family's `placeholders` mapping and supply it in `Hit.values`.
- Never keep `node` in the family.
- Reference rule: `DAG003` in [dag_rules.py](dag_rules.py).

### 3. Read a node attribute

- Use this when a rule needs the value of an attribute, such as `op_schema`.
- Edit the family module.

1. In the family class, map the attribute name to its protobuf value field in `attr_kinds`, such as `{"op_schema": "string_val"}`.
2. List the name in `stored_attrs`: `frozenset(("op_schema",))`.
3. Read the value with `index.value("op_schema", node_id, default)`.
4. Add a test with a node that carries the attribute and one that lacks it.

- `attr_kinds` also makes the builder flag a node whose attribute has another value type. Rule `ATT002` reports it.
- Two families may declare the same attribute only with the same kind.
- To test only that a node carries the attribute, call `index.has_attr(node_id, name)`. This needs no declaration.
- Reference family: `ReplayRules` in [replay_rules.py](replay_rules.py).

### 4. Add a fact

- Use this when a rule needs one value per node for nodes other than the current one, and the value is not an attribute. Example: the type of a parent node.
- A fact that only one family needs belongs in that family as an accumulator ([task 2](#2-add-a-rule-that-counts-across-nodes)).
- Edit [index_builder.py](index_builder.py):

1. Add a field to `TraceIndex` with `fact(mode, factory)`. Example: `parent_type: dict[int, int] = fact("disjoint", dict)`.
2. Pick the mode that folds shards. Use `disjoint` for a dictionary keyed by node ID, `counter` for counts, `nested` for a dictionary of dictionaries, and `union` or `extend` for sets and lists.
3. Fill the field in `IndexBuilder.add`, beside `index.name[node_id] = ...`.
4. Read it in a `@rule` method as `index.parent_type[node_id]`.
5. Run the tests. `test_every_index_field_declares_how_spans_merge` rejects a field without a mode. `test_parallel_scan.py` rejects a field whose shard merge differs from a one-pass scan.

- A value that the builder sets once, such as a header value, uses `held(...)`.

### 5. Add a use case

- Use this when a new consumer reads the trace and needs its own verdict. Example: a triage use case that screens traces before replay.
- Add one file to [use_cases/](use_cases), or keep it private and pass its path to `--use-case`. No code changes.

1. Create `triage.toml` with an ID, a name and a description:

   ```toml
   id = "SUI004"
   name = "Triage"
   description = "Screens a trace before replay."
   ```

2. List the rules that must stay clean: `[suitable]` with `rules = ["DAG005", ...]`.
3. List the rules that need a person to look: `[review]` with `rules = ["DAG004", ...]`.
4. Optional: add `[severity]` to grade a rule at another severity for this use case only.
5. Gate on it with `--use-case path/to/triage.toml`. A file outside [use_cases/](use_cases) has no key until you give its path, so `--list-use-cases` alone does not list it.

- The ID is `SUI` plus three digits. The ID and the name must be unique.
- The key is the file name without `.toml`. A file may also hold `[rules.<selector>]` settings for runs of that use case.
- A rule that the use case does not list is ignored by it.
- A file given by path joins the shipped use cases for that run. Its key, ID and name must differ from every shipped one; the run exits 2 otherwise.
- Tests: [test_linter_config.py](../../tests/linter/test_linter_config.py).

### 6. Change how a use case reads a rule

- Edit the use case file in [use_cases/](use_cases) only.
- Each use case lists a rule in at most one of these places:

| Entry | Effect of an `error` | Effect of a `warning` |
|-------|----------------------|-----------------------|
| `suitable` list | `NOT SUITABLE` | `REVIEW` |
| `review` list | `REVIEW` | `REVIEW` |
| Unlisted | ignored | ignored |

- Move an ID between the `suitable` and `review` lists, or delete it from both.
- Grade a rule at another severity for one use case: add `RULE_ID = "info"` to `[severity]`. The global severity stays the same in the report. The rule must also be in a `suitable` or `review` list; the run rejects a file that grades an unlisted rule (exit `2`). A `--set <selector>.severity=<level>` on the command line wins over this table.
- An `error` or `warning` rule that no use case lists fails the tests, so a forgotten entry never passes unnoticed.
- Confirm with `chakra_linter --list-use-cases`.

### 7. Change a rule

- Wording, severity or default state for every use case: edit the rule's declaration in the family module.
- The same change for one run or one deployment, without a code change: add a `[rules.<selector>]` table to the use case file or pass `--set <selector>.<field>=<value>`. A setting the linter cannot honor stops the run with exit `2`, so a typo never loosens the gate.
- Never reuse or renumber an ID. A new meaning takes a new ID.
- Confirm with `chakra_linter --list-rules`.

### 8. Add a family

- Use this when new rules form a new area. Otherwise add them to an existing family.

1. Create `<area>_rules.py` with a `RuleFamily` subclass and a unique `prefix` of two or three capital letters.
2. Declare at least one rule, as in [task 1](#1-add-a-rule-that-tests-one-node) or [task 2](#2-add-a-rule-that-counts-across-nodes).
3. Add the class to `FAMILIES` in [catalog.py](catalog.py). Its position sets where its rules appear in the report.
4. List its rules in the use cases, as in [task 6](#6-change-how-a-use-case-reads-a-rule).
5. Run the tests.

- A family may set optional class attributes, such as `node_types` and `gate`. Accumulators set in `__init__` merge by type, so a family never writes `merge`.

### Check your work

- `just test-linter` (or `just test tests/linter`) fails on a duplicate ID or name, a gap in the numbering, an undeclared placeholder, a `defect` whose examples misbehave, an `error` or `warning` rule that no use case lists, and a shard merge that differs from a one-pass scan.
- `chakra_linter --list-rules` and `chakra_linter --list-use-cases` show the new rule and the use cases that list it.
- Run the linter on a trace that shows the defect and confirm the finding and the verdict.
