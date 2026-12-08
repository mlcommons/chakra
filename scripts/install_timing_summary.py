"""
Write the install-timing tables (#236) as markdown, from the results of scripts/install_timing.sh rounds.

Usage: python scripts/install_timing_summary.py RESULTS_DIR

RESULTS_DIR holds one folder per job (Python version). A job folder has runner.txt and round<N>/<variant>/.
"""

import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

VARIANTS = ["before-frozen", "before-now", "after-today"]
# after - before, in the same round
COMPARISONS = [("after-today", "before-frozen"), ("after-today", "before-now"), ("before-now", "before-frozen")]
STEPS = ["venv", "chakra", "param", "hta"]
STEP_LABELS = {"venv": "step 1 (venv)", "chakra": "step 2 (Chakra)", "param": "step 3 (PARAM)", "hta": "step 4 (HTA)"}
LABELS = {
    **STEP_LABELS,
    "source": "Chakra source fetch",
    "pip_upgrade": "pip upgrade",
    "smoke_import": "import check",
    "smoke_converter": "chakra_converter check",
    "smoke_trace_link": "chakra_trace_link check",
    "cutoff": "cutoff check",
}
INSTALLS = {
    "old-guide": "`USER_GUIDE.md` before #233: venv, Chakra, PARAM, HTA",
    "new-guide": "`USER_GUIDE.md` now: venv, `pip install .`",
}
PYTHONS = {"PYTHON_FROZEN": "setup-python", "PYTHON_NOW": "uv"}
SHORT = {"before-frozen": "F", "before-now": "N", "after-today": "A"}
NONE = "—"  # a step that the variant does not have


@dataclass
class Run:
    """One install of one variant in one round."""

    python: str
    round: int
    position: int
    variant: str
    env: dict[str, str]
    steps: list[str]
    times: dict[str, float]
    downloads: str
    failures: list[str]

    @property
    def counted(self) -> bool:
        return not self.failures

    @property
    def wall(self) -> float:
        return sum(self.times.get(s, math.nan) for s in self.steps) if self.steps else math.nan


def text(path: Path) -> str:
    return path.read_text() if path.is_file() else ""


def kv(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in text(path).splitlines() if "=" in line)


def first(failures: list[str]) -> str:
    # Later steps fail when an earlier one does; name the first.
    if not failures:
        return "none"
    return failures[0] + (f" (+{len(failures) - 1} more)" if len(failures) > 1 else "")


def sec(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.2f}"


def signed(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:+.2f}"


def median(values: list[float]) -> float:
    return statistics.median(values) if values else math.nan


def span(values: list[str]) -> str:
    numbers = sorted(int(v) for v in values if v.isdigit())
    if not numbers:
        return "-"
    return f"{numbers[0]}" if numbers[0] == numbers[-1] else f"{numbers[0]}–{numbers[-1]}"


def table(headers: list[str], aligns: str, rows: list[list[str]]) -> str:
    """Return a markdown table padded to equal column widths. aligns: one of l, c, r for each column."""
    widths = [max(3, len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def pad(cell: str, width: int, align: str) -> str:
        return cell.rjust(width) if align == "r" else cell.center(width) if align == "c" else cell.ljust(width)

    def rule(width: int, align: str) -> str:
        return {"l": ":" + "-" * (width - 1), "c": ":" + "-" * (width - 2) + ":", "r": "-" * (width - 1) + ":"}[align]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    out = [line([pad(h, w, a) for h, w, a in zip(headers, widths, aligns, strict=True)])]
    out.append(line([rule(w, a) for w, a in zip(widths, aligns, strict=True)]))
    out += [line([pad(c, w, a) for c, w, a in zip(r, widths, aligns, strict=True)]) for r in rows]
    return "\n".join(out)


def load_run(job: Path, python: str, round_: int, position: int, variant: str) -> Run:
    folder = job / f"round{round_}" / variant
    metrics = kv(folder / "metrics.txt")
    env = kv(folder / "env.txt")
    failures = [LABELS.get(k[:-3], k[:-3]) for k, v in metrics.items() if k.endswith("_rc") and v != "0"]
    if not metrics:
        failures.append("no metrics.txt")
    retries = int(metrics.get("network_retries", "0") or 0)
    if retries:
        failures.append(f"network retries ({retries})")
    steps = env.get("steps", "").split()
    return Run(
        python=python,
        round=round_,
        position=position,
        variant=variant,
        env=env,
        steps=steps,
        times={s: float(metrics[f"{s}_s"]) for s in steps if f"{s}_s" in metrics},
        downloads=metrics.get("downloads", "-"),
        failures=failures,
    )


def load(results: Path) -> tuple[list[Run], list[dict[str, str]]]:
    runs: list[Run] = []
    runners: list[dict[str, str]] = []
    for runner_file in sorted(results.rglob("runner.txt")):
        job = runner_file.parent
        runner = kv(runner_file)
        runners.append(runner)
        python = runner.get("python_version", job.name)
        for line in text(job / "order.txt").splitlines():
            name, _, order = line.partition("=")
            round_ = int(name.removeprefix("round"))
            for position, variant in enumerate(order.split(), 1):
                runs.append(load_run(job, python, round_, position, variant))
    return runs, runners


def version_key(python: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else 0 for p in python.split("."))


class Results:
    """The runs of all jobs, with the Python versions and variants that they cover."""

    def __init__(self, runs: list[Run], runners: list[dict[str, str]]) -> None:
        self.runs = runs
        self.runners = runners
        self.pythons = sorted({r.python for r in runs}, key=version_key)
        self.variants = [v for v in VARIANTS if any(r.variant == v for r in runs)]

    def group(self, variant: str, python: str, counted: bool = True) -> list[Run]:
        return [r for r in self.runs if r.variant == variant and r.python == python and (r.counted or not counted)]

    def has_step(self, variant: str, python: str, step: str) -> bool:
        return any(step in r.steps for r in self.group(variant, python, counted=False))

    def wall(self, variant: str, python: str) -> str:
        return sec(median([r.wall for r in self.group(variant, python)]))


def settings(res: Results) -> list[str]:
    rows = []
    for variant in res.variants:
        env = next((r.env for r in res.runs if r.variant == variant and r.env), {})
        rows.append(
            [
                variant,
                f"`{env.get('chakra_ref', '?')[:7]}`",
                INSTALLS.get(env.get("recipe", ""), env.get("recipe", "?")),
                env.get("cutoff", "?"),
                env.get("pip_version", "?"),
                PYTHONS.get(env.get("python", ""), env.get("python", "?")),
            ]
        )
    images = ", ".join(sorted({r.get("runner_image", "").strip() for r in res.runners} - {""})) or "unknown"
    rounds = ", ".join(sorted({r.get("rounds", "?") for r in res.runners}))
    return [
        table(["Variant", "Chakra", "Install", "PyPI cutoff", "pip", "Python"], "llllll", rows),
        "",
        f"Runner image: {images}. Rounds per Python version: {rounds}, in a rotating order of the variants.",
    ]


def wall_times(res: Results) -> list[str]:
    rows = [[v] + [res.wall(v, p) for p in res.pythons] for v in res.variants]
    short = [
        f"{v} on {p}: {len(res.group(v, p))} of {len(res.group(v, p, counted=False))}"
        for p in res.pythons
        for v in res.variants
        if len(res.group(v, p)) < len(res.group(v, p, counted=False))
    ]
    return [
        "### Wall time",
        "",
        "Median over the counted rounds, in seconds.",
        "",
        table(["Variant", *res.pythons], "l" + "r" * len(res.pythons), rows),
        "",
        "Counted rounds: " + ("; ".join(short) if short else "all, for every variant") + ".",
    ]


def changes(res: Results) -> list[str]:
    rows = []
    for after, before in COMPARISONS:
        if after not in res.variants or before not in res.variants:
            continue
        cells = []
        for p in res.pythons:
            walls = {(r.round, r.variant): r.wall for r in res.runs if r.python == p and r.counted}
            diffs = [walls[(n, after)] - walls[(n, before)] for n, v in walls if v == after and (n, before) in walls]
            cells.append(signed(median(diffs)))
        rows.append([f"{after} vs {before}", *cells])
    return [
        "### Change",
        "",
        "Median of the per-round differences, in seconds. Negative means faster. Only rounds where both count.",
        "",
        table(["Comparison", *res.pythons], "l" + "r" * len(res.pythons), rows),
    ]


def downloads(res: Results) -> list[str]:
    rows = [[v] + [span([r.downloads for r in res.group(v, p)]) for p in res.pythons] for v in res.variants]
    return ["### Downloads", "", table(["Variant", *res.pythons], "l" + "r" * len(res.pythons), rows)]


def per_step(res: Results) -> list[str]:
    out = ["### Per step", "", "Median over the counted rounds, in seconds. — means the variant has no such step."]
    for p in res.pythons:
        rows = []
        for step in STEPS:
            cells = []
            for v in res.variants:
                times = [r.times[step] for r in res.group(v, p) if step in r.times]
                cells.append(sec(median(times)) if res.has_step(v, p, step) else NONE)
            rows.append([STEP_LABELS[step], *cells])
        rows.append(["Wall time", *[res.wall(v, p) for v in res.variants]])
        out += ["", f"#### Python {p}", "", table(["Step", *res.variants], "l" + "r" * len(res.variants), rows)]
    return out


def round_cell(run: Run | None) -> str:
    if run is None:
        return NONE
    return sec(run.wall) + ("" if run.counted else "\\*")


def every_round(res: Results) -> list[str]:
    legend = ", ".join(f"{SHORT.get(v, v)} = {v}" for v in res.variants)
    out = ["<details>", "<summary>Every round</summary>", ""]
    out.append(f"Wall time in seconds. Order: {legend}. \\* means not counted.")
    for p in res.pythons:
        runs = sorted((r for r in res.runs if r.python == p), key=lambda r: (r.round, r.position))
        rows = []
        for n in sorted({r.round for r in runs}):
            in_round = [r for r in runs if r.round == n]
            order = " ".join(SHORT.get(r.variant, r.variant) for r in in_round)
            by_variant = {r.variant: r for r in in_round}
            rows.append([str(n), order, *[round_cell(by_variant.get(v)) for v in res.variants]])
        headers = ["Round", "Order", *res.variants]
        out += ["", f"#### Python {p}", "", table(headers, "cc" + "r" * len(res.variants), rows)]
        missed = [f"round {r.round} {r.variant}: {first(r.failures)}" for r in runs if not r.counted]
        if missed:
            out += ["", "Not counted: " + "; ".join(missed) + "."]
    return [*out, "", "</details>"]


DEFINITIONS = [
    "<details>",
    "<summary>Definitions</summary>",
    "",
    "- **Round**: one install of each variant, one after the other, on the same machine. The order rotates.",
    "- **Wall time**: the timed steps back to back. The pip upgrade after step 1 is not timed.",
    "- **Change**: in each round, the wall time of the first variant minus the second. The median of these.",
    "- **Downloads**: files pip downloaded. With no cache, a file a later step needs again counts again.",
    "- **Counted**: every step and check exited with 0 and pip made no network retries.",
    "- **Python**: setup-python is `PYTHON_FROZEN` (`actions/setup-python` in CI); uv is `PYTHON_NOW`.",
    "",
    "</details>",
]


def summary(runs: list[Run], runners: list[dict[str, str]]) -> str:
    res = Results(runs, runners)
    sections = [settings, wall_times, changes, downloads, per_step, every_round]
    out = ["## Install timing: before and after the dependency changes (#236)"]
    for section in sections:
        out += ["", *section(res)]
    out += ["", *DEFINITIONS]
    return "\n".join(out) + "\n"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    runs, runners = load(Path(sys.argv[1]))
    if not runs:
        print(f"No results in {sys.argv[1]}: no runner.txt with an order.txt next to it.", file=sys.stderr)
        return 1
    print(summary(runs, runners), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
