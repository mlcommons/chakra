"""
Command line of the Chakra trace linter.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from .catalog import shipped_rules
from .grading import TraceResult, gate_exit_code
from .inventory import rule_inventory, use_case_inventory
from .linter import lint_trace
from .linter_config import (
    USE_CASES_DIR,
    UseCase,
    load_rule_settings,
    load_use_case,
    resolve_use_case,
    shipped_use_cases,
    without_regrades,
)
from .messages import encodable
from .parallel import default_jobs
from .reports import CLI_FORMATS, REPORT_FORMATS, stylish_block, stylish_summary
from .rule_config import Rule, RuleConfigError, apply_overrides, severity_pinned

# Verbosity choices of --log-level, quietest last
LOG_LEVELS = ("debug", "info", "warning", "error", "critical")


def path_argument(text: str) -> Path:
    """Parse a path; an empty text, such as an unset variable, is no path."""
    if not text.strip():
        raise argparse.ArgumentTypeError("empty path; check for an unset variable")
    return Path(text)


def _raise(error: OSError) -> None:
    """Stop a folder walk at an unreadable folder, which would hide its traces."""
    raise error


def traces_in(folder: Path, recursive: bool) -> list[Path]:
    """List the .et files of a folder, following symlinked folders."""
    found: list[Path] = []
    seen: set[str] = set()
    for root, dirs, files in os.walk(folder, followlinks=True, onerror=_raise):
        # A symlink loop must end; each real folder is read once
        real = os.path.realpath(root)
        if real in seen:
            dirs.clear()
            continue
        seen.add(real)
        # A fixed order makes the path of a twice-linked folder repeatable
        dirs.sort()
        # The extension matches in any case, so a .ET trace is never skipped
        found.extend(Path(root, f) for f in files if f.lower().endswith(".et"))
        if not recursive:
            dirs.clear()
    return sorted(found)


def collect_traces(paths: list[Path], recursive: bool = False) -> list[Path]:
    """Expand directories into their .et files, at any depth when recursive."""
    traces: list[Path] = []
    for path in paths:
        traces.extend(traces_in(path, recursive) if path.is_dir() else [path])
    # A trace named twice, or reached by two paths, is graded once
    unique = {os.path.realpath(p): p for p in reversed(traces)}
    return [p for p in traces if unique[os.path.realpath(p)] is p]


def nested_traces(paths: list[Path]) -> list[Path]:
    """List the .et traces below the subfolders of the given folders; a scan without --recursive skips them."""
    nested: list[Path] = []
    for path in paths:
        if path.is_dir():
            top = set(collect_traces([path]))
            nested.extend(p for p in collect_traces([path], recursive=True) if p not in top)
    return nested


def unreadable(trace: Path) -> str:
    """Name why a trace cannot be opened as a file; empty when it can."""
    # A dangling link, a pipe or a locked file must not pass as a bad trace
    if not trace.exists():
        return "does not exist (a dangling link?)"
    if not trace.is_file():
        return "is not a regular file"
    if not os.access(trace, os.R_OK):
        return "is not readable"
    return ""


def find_traces(args: argparse.Namespace) -> list[Path] | None:
    """Return the traces to grade; None, after an error message, when none can be vouched for."""
    try:
        traces = collect_traces(args.paths, args.recursive)
        # A trace in a subfolder must not go ungraded without a word
        skipped = [] if args.recursive else nested_traces(args.paths)
    except OSError as exc:
        print(f"error: cannot read {exc.filename or 'a folder'}: {exc.strerror or exc}", file=sys.stderr)
        return None
    # Unreadable input exits 2, never 1, so CI can tell it from a bad trace
    for trace in traces:
        why = unreadable(trace)
        if why:
            print(f"error: input trace {why}: {trace}", file=sys.stderr)
            return None
    if skipped:
        print(
            f"error: {len(skipped)} .et trace(s) in subfolders would go ungraded, such as {skipped[0]}; "
            "add --recursive to grade them",
            file=sys.stderr,
        )
        return None
    # A folder with no trace cannot be vouched for, even beside a good one
    empty = [p for p in args.paths if p.is_dir() and not collect_traces([p], args.recursive)]
    if not traces or empty:
        where = ", ".join(map(str, empty)) if empty else "the given paths"
        print(f"error: no .et traces found in {where}; check the paths or add --recursive", file=sys.stderr)
        return None
    return traces


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options."""
    parser = argparse.ArgumentParser(description="Chakra trace linter.")
    parser.add_argument("paths", nargs="*", type=path_argument, help="traces or dirs")
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="descend into subdirectories to find .et traces",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        metavar="FILE",
        help="write the report to FILE, or - for stdout; omit for no report",
    )
    parser.add_argument(
        "--report-format",
        choices=tuple(REPORT_FORMATS),
        default="markdown",
        help="format of the report (default: %(default)s)",
    )
    parser.add_argument(
        "--cli-color",
        choices=("auto", "always", "never"),
        default="auto",
        help="color CLI output (default: %(default)s, on for a terminal)",
    )
    parser.add_argument(
        "--cli-output",
        type=Path,
        metavar="FILE",
        help="also save the CLI output, uncolored, to FILE",
    )
    parser.add_argument(
        "--cli-format",
        choices=tuple(CLI_FORMATS),
        default="text",
        help="format of the --cli-output file (default: %(default)s)",
    )
    parser.add_argument(
        "--use-case",
        metavar="NAME|FILE",
        help="the consumer of the trace that sets the verdict and the exit code: replay, simulator, "
        "analysis, or the path of a use case .toml file (required to scan); exit 1 when any trace "
        "is NOT SUITABLE for it",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="settings",
        metavar="ID.FIELD=VALUE",
        help="override a rule field for this run, for example STO007.severity=info; the ID may be a "
        "name or prefix; fields: enabled, severity, message, exempt; repeatable; wins over the use case file, "
        "including its severity re-grades; an unusable setting exits 2",
    )
    parser.add_argument(
        "--log-level",
        type=str.lower,
        choices=LOG_LEVELS,
        default="warning",
        help="verbosity of messages on stderr (default: %(default)s)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        metavar="N",
        help="processes that decode a large trace (default: 0, one per core up to 8; 1 reads in one process)",
    )
    parser.add_argument(
        "--list-rules",
        action="store_true",
        help="list every rule with its effective settings, then exit",
    )
    parser.add_argument(
        "--list-use-cases",
        action="store_true",
        help="list every use case with the rules it reads, then exit",
    )
    return parser


def lint_traces(
    traces: list[Path],
    rules: dict[str, Rule],
    use_cases: dict[str, UseCase],
    color: bool,
    show_cli: bool,
    jobs: int = 1,
    gate: str = "",
) -> list[tuple[Path, TraceResult]]:
    """Lint each trace in order; print its rows as soon as it is graded."""
    # A full scan takes minutes; show progress on a terminal only
    progress = sys.stderr.isatty()

    def show_progress(text: str) -> None:
        if progress:
            sys.stderr.write(f"\r\033[K{text}")
            sys.stderr.flush()

    results = []
    for index, trace in enumerate(traces, 1):
        label = f"Linting {index}/{len(traces)}: {trace}"

        def on_progress(done: int, total: int, label: str = label) -> None:
            show_progress(f"{label} ({done:,}/{total:,} nodes)")

        show_progress(label)
        try:
            result = lint_trace(trace, rules, use_cases, on_progress, jobs)
        finally:
            show_progress("")
        results.append((trace, result))
        if show_cli:
            print(*stylish_block(trace, result, color, gate), sep="\n", flush=True)
    return results


def load_configuration(reference: str | None, settings: list[str]) -> tuple[dict[str, Rule], dict[str, UseCase], str]:
    """
    Return the rules, the use cases and the key of the use case that gates.

    The [rules.*] tables of the use case file and the `--set` options form one
    ordered list of settings. Overrides and severity pins both read that list,
    so no source of settings can change a severity without pinning it.
    """
    use_cases = shipped_use_cases()
    selected: UseCase | None = None
    file_settings: list[str] = []
    if reference:
        path = resolve_use_case(reference)
        selected = load_use_case(path, shipped_rules())
        # A file of the shipped folder is a shipped use case; any other file must
        # not shadow one by key, ID or name
        if path.resolve().parent != USE_CASES_DIR.resolve():
            for shipped in use_cases.values():
                if selected.key == shipped.key or selected.id == shipped.id or selected.name == shipped.name:
                    raise RuleConfigError(
                        f"use case file {path}: key {selected.key!r}, id {selected.id!r} or name {selected.name!r} "
                        "is already used by a shipped use case"
                    )
        file_settings = load_rule_settings(path)
        use_cases = {**use_cases, selected.key: selected}
    every_setting = [*file_settings, *settings]
    rules = apply_overrides(shipped_rules(), every_setting)
    # A pinned severity wins over the severity re-grade of any use case
    pinned = severity_pinned(shipped_rules(), every_setting)
    return rules, {k: without_regrades(u, pinned) for k, u in use_cases.items()}, selected.key if selected else ""


def require_scan_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit with 2 when a scan lacks its traces or its gating use case."""
    if args.list_rules or args.list_use_cases:
        return
    if not args.paths:
        parser.error("the following arguments are required: paths")
    if not args.use_case:
        parser.error("the following arguments are required: --use-case")


def unusable_run(args: argparse.Namespace) -> str:
    """Name what stops a scan before it starts: a missing input or output folder."""
    if args.jobs < 0:
        return f"--jobs must not be negative: {args.jobs}"
    for path in args.paths:
        if not path.exists():
            return f"input path does not exist: {path}"
    if str(args.cli_output) == "-":
        return "--cli-output needs a file name; only --report-output accepts - for stdout"
    for output in (args.cli_output, args.report_output):
        if output and str(output) != "-" and not output.resolve().parent.is_dir():
            return f"output folder does not exist: {output.parent}"
    return clobbering_output(args)


def clobbering_output(args: argparse.Namespace) -> str:
    """Name an output file that would overwrite an input or the other output."""
    inputs = {path.resolve() for path in args.paths}
    outputs = [o for o in (args.cli_output, args.report_output) if o and str(o) != "-"]
    for output in outputs:
        # A report named like a trace would replace it or be linted as one
        if output.resolve() in inputs or (output.suffix == ".et" and output.exists()):
            return f"output file would overwrite a trace: {output}"
    if len(outputs) == 2 and outputs[0].resolve() == outputs[1].resolve():
        return f"--cli-output and --report-output name the same file: {outputs[0]}"
    return ""


def write_outputs(
    args: argparse.Namespace,
    results: list[tuple[Path, TraceResult]],
    rules: dict[str, Rule],
    show_cli: bool,
    gate: str = "",
) -> bool:
    """Write the CLI file and the report; return False when a write fails."""
    try:
        if args.cli_output:
            text = encodable(CLI_FORMATS[args.cli_format](results, rules, gate))
            args.cli_output.write_text(text + "\n", encoding="utf-8")
        if args.report_output:
            report = encodable(REPORT_FORMATS[args.report_format](results, rules, gate))
            if show_cli:
                args.report_output.write_text(report + "\n", encoding="utf-8")
            else:
                print(report)
    except OSError as exc:
        # Exit 1 means NOT SUITABLE, so a failed write cannot share it
        print(f"error: cannot write output: {exc}", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    """Run the linter; a linter bug exits 2, as exit 1 means NOT SUITABLE."""
    try:
        return run(argv)
    except Exception as exc:  # noqa: BLE001 - any bug must not look like a verdict
        print(f"error: internal linter failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        # The traceback shows with --log-level debug
        logging.getLogger(__name__).debug("internal linter failure", exc_info=True)
        return 2


def run(argv: list[str] | None = None) -> int:
    """Run the linter; return 0 suitable or review, 1 not suitable, 2 on bad usage."""
    parser = build_parser()
    args = parser.parse_args(argv)
    # A console that cannot encode a symbol prints a placeholder, not a crash
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(errors="replace")
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s: %(message)s", force=True)
    require_scan_arguments(parser, args)

    # Fail before any scan when the use case file or overrides are unusable
    try:
        rules, use_cases, gate = load_configuration(args.use_case, args.settings)
    except RuleConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.list_rules:
        print(rule_inventory(rules))
        return 0
    if args.list_use_cases:
        color = args.cli_color == "always" or (args.cli_color == "auto" and sys.stdout.isatty())
        print(use_case_inventory(use_cases, color))
        return 0

    # The report on stdout replaces the CLI output
    show_cli = str(args.report_output) != "-"
    color = args.cli_color == "always" or (args.cli_color == "auto" and sys.stdout.isatty())
    problem = unusable_run(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    traces = find_traces(args)
    if traces is None:
        return 2
    jobs = args.jobs if args.jobs > 0 else default_jobs()
    results = lint_traces(traces, rules, use_cases, color, show_cli, jobs, gate)
    if not write_outputs(args, results, rules, show_cli, gate):
        return 2
    if show_cli:
        print(stylish_summary(results, color, gate))
    # The gate: only a NOT SUITABLE verdict for the chosen use case fails
    return gate_exit_code([r for _, r in results], gate)


if __name__ == "__main__":
    sys.exit(main())
