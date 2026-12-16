"""
Scaffold a defect rule in a family module: `python -m chakra.src.linter.new_rule`.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import argparse
import ast
import contextlib
import inspect
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from chakra.schema.protobuf import et_def_pb2

from .catalog import FAMILIES
from .linter_config import USE_CASES_DIR
from .rule_config import ERROR, FATAL, INFO, PASSED, RULE_NAME, SEVERITIES, WARNING

# Module of each name that a scaffolded rule uses: (module, relative level)
NAME_HOMES = {
    "defect": ("rule_family", 1),
    "Node": ("chakra.schema.protobuf.et_def_pb2", 0),
}

STUB = """
    {rule_id} = defect(
        "{rule_id}",
        node_type={node_type},
        when=lambda node: False,  # TODO: true for a node with the defect
        flagged=Node(id=1, type={node_type}),  # TODO: a node the rule must flag
        clean=Node(id=2, type={node_type}),  # a node the rule must not flag
        name="{name}",
        severity={severity_name},
        message="TODO: report text, such as {{count}} nodes without a name",
        description="TODO: what the rule checks and why it matters.",
    )
"""


def next_rule_id(family: type) -> str:
    """Return the first rule ID after the highest one of the family."""
    highest = max(int(rule_id[-3:]) for rule_id in family.rules)  # type: ignore[attr-defined]
    return f"{family.prefix}{highest + 1:03d}"  # type: ignore[attr-defined]


def add_imports(source: str, wanted: dict[str, tuple[str, int]]) -> str:
    """Import each wanted name that the module lacks, next to its siblings."""
    tree = ast.parse(source)
    lines = source.split("\n")
    present = {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
    by_home: dict[tuple[str, int], list[str]] = {}
    for name, home in wanted.items():
        if name not in present:
            by_home.setdefault(home, []).append(name)
    # Edit from the bottom so that earlier line numbers stay valid
    for (module, level), names in sorted(by_home.items(), reverse=True):
        existing = next(
            (n for n in tree.body if isinstance(n, ast.ImportFrom) and (n.module, n.level) == (module, level)), None
        )
        if existing is None:
            last = max(n.end_lineno or 0 for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom))
            lines[last:last] = [f"from {'.' * level}{module} import {', '.join(sorted(names))}"]
            continue
        spelled = [f"{a.name} as {a.asname}" if a.asname else a.name for a in existing.names]
        joined = ", ".join(sorted({*spelled, *names}))
        lines[existing.lineno - 1 : existing.end_lineno] = [f"from {'.' * level}{module} import {joined}"]
    return "\n".join(lines)


# Constant of rule_config that holds each severity
SEVERITY_CONSTANTS = {FATAL: "FATAL", ERROR: "ERROR", WARNING: "WARNING", INFO: "INFO", PASSED: "PASSED"}


def scaffold(source: str, class_name: str, rule_id: str, name: str, node_type: str, severity: str) -> str:
    """Return the module source with a new defect rule at the end of the class."""
    tree = ast.parse(source)
    found = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    if found is None or found.end_lineno is None:
        raise ValueError(f"class {class_name} not found")
    names = {
        "defect": NAME_HOMES["defect"],
        "Node": NAME_HOMES["Node"],
        node_type: NAME_HOMES["Node"],
        SEVERITY_CONSTANTS[severity]: ("rule_config", 1),
    }
    stub = STUB.format(
        rule_id=rule_id,
        name=name,
        node_type=node_type,
        severity_name=SEVERITY_CONSTANTS[severity],
    )
    lines = source.split("\n")
    lines[found.end_lineno : found.end_lineno] = stub.rstrip("\n").split("\n")
    return add_imports("\n".join(lines), names)


def list_for_review(config: str, rule_id: str, name: str, severity: str) -> str:
    """Return the use case file text with the rule listed under review."""
    lines = config.split("\n")
    prefix = rule_id[:-3]
    tables = [i for i, line in enumerate(lines) if line.strip() == "[review]"][::-1]
    if not tables:
        raise ValueError("use case file has no [review] table")
    for table in tables:
        end = next((i for i in range(table, len(lines)) if lines[i].strip() == "]"), None)
        if end is None:
            raise ValueError("the [review] table of the use case file has no closing ]")
        same = [i for i in range(table, end) if lines[i].strip().startswith(f'"{prefix}')]
        lines[(same[-1] if same else end - 1) + 1 : (same[-1] if same else end - 1) + 1] = [
            f'    "{rule_id}", # {severity}: {name}'
        ]
    return "\n".join(lines)


def unread_node_type(family: type, node_type: str) -> str:
    """Explain why the family rejects the node type at import; empty when it reads it."""
    node_types = list(et_def_pb2.NodeType.keys())
    if node_type not in node_types:
        return f"{node_type} is not a node type; choose from {', '.join(node_types)}"
    allowed = family.node_types  # type: ignore[attr-defined]
    if allowed is None or et_def_pb2.NodeType.Value(node_type) in allowed:
        return ""
    names = ", ".join(sorted(et_def_pb2.NodeType.Name(t) for t in allowed))
    return f"{family.prefix} reads only {names}; add {node_type} to its node_types first"  # type: ignore[attr-defined]


def main(argv: Sequence[str] | None = None) -> int:
    """Add a rule stub to the family with the given prefix; return the exit code."""
    parser = argparse.ArgumentParser(description="Add a defect rule stub and its example nodes to a family.")
    parser.add_argument("prefix", help="rule ID prefix of the family, such as STO")
    parser.add_argument("name", help="kebab-case rule name, such as sto-unnamed-node")
    parser.add_argument("node_type", help="node type the rule reads, such as STORAGE_NODE")
    parser.add_argument("--severity", default="warning", choices=[s for s in SEVERITIES if s != "fatal"])
    args = parser.parse_args(argv)
    family = next((f for f in FAMILIES if f.prefix == args.prefix), None)
    if family is None:
        parser.error(f"no family has the prefix {args.prefix}; prefixes: {', '.join(f.prefix for f in FAMILIES)}")
    if not RULE_NAME.fullmatch(args.name) or any(args.name == r.name for f in FAMILIES for r in f.rules.values()):
        parser.error(f"{args.name!r} is not a new kebab-case rule name")
    unread = unread_node_type(family, args.node_type)
    if unread:
        parser.error(unread)
    # The scaffold edits source files; an installed package must stay as built
    if not (Path(__file__).resolve().parents[2] / "pyproject.toml").is_file():
        parser.error("run the scaffold from a source checkout of Chakra, not an installed package")
    path = Path(inspect.getfile(family))
    rule_id = next_rule_id(family)
    # Build every new text first, so a failure leaves all files as they were
    try:
        edits = {
            path: scaffold(
                path.read_text(encoding="utf-8"), family.__name__, rule_id, args.name, args.node_type, args.severity
            )
        }
        for use_case in sorted(USE_CASES_DIR.glob("*.toml")):
            edits[use_case] = list_for_review(use_case.read_text(encoding="utf-8"), rule_id, args.name, args.severity)
    except ValueError as exc:
        parser.error(str(exc))
    originals = {target: target.read_text(encoding="utf-8") for target in edits}
    try:
        for target, text in edits.items():
            target.write_text(text, encoding="utf-8")
    except OSError as exc:
        # Put back every file already written, so a failure leaves all as they were
        for target, text in originals.items():
            with contextlib.suppress(OSError):
                target.write_text(text, encoding="utf-8")
        parser.error(f"cannot write {exc.filename}: {exc.strerror}; no file was changed")
    # Sort and wrap the new imports; the stub is correct without this step
    subprocess.run([sys.executable, "-m", "ruff", "check", "--select", "I", "--fix", "-q", str(path)], check=False)
    subprocess.run([sys.executable, "-m", "ruff", "format", "-q", str(path)], check=False)
    print(f"{rule_id} added to {path} and listed under review in {USE_CASES_DIR.name}.")
    print("Fill in `when`, the examples and the text. Move the ID to `suitable` where it makes a use case unusable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
