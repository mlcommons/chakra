"""Tests for scripts/install_timing_summary.py on made-up results."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "install_timing_summary.py"
OLD = {"recipe": "old-guide", "steps": "venv chakra param hta", "chakra_ref": "2ee864f3b6", "python": "PYTHON_FROZEN"}
NEW = {"recipe": "new-guide", "steps": "venv chakra", "chakra_ref": "3e673f0", "python": "PYTHON_NOW"}


def _write(folder: Path, name: str, values: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("".join(f"{k}={v}\n" for k, v in values.items()))


def _job(root: Path, python: str, walls: dict[str, list[float]]) -> None:
    """Write one job. The wall time of a run is all in step 2; the other steps take 0 s."""
    job = root / f"timing-py{python}"
    variants = list(walls)
    rounds = len(walls[variants[0]])
    _write(job, "runner.txt", {"python_version": python, "rounds": str(rounds), "runner_image": "ubuntu24 1"})
    order = []
    for n in range(1, rounds + 1):
        order.append(f"round{n}=" + " ".join(variants[n - 1 :] + variants[: n - 1]))
        for variant in variants:
            env = {**(NEW if variant == "after-today" else OLD), "variant": variant, "cutoff": "2026-12-08T06:07:50Z"}
            steps = env["steps"].split()
            metrics = {f"{s}_rc": "0" for s in steps} | {f"{s}_s": "0.00" for s in steps}
            metrics["chakra_s"] = f"{walls[variant][n - 1]:.2f}"
            metrics |= {f"{s}_downloads": "1" for s in steps[1:]} | {"downloads": str(len(steps) - 1)}
            folder = job / f"round{n}" / variant
            _write(folder, "env.txt", env)
            _write(folder, "metrics.txt", metrics)
    (job / "order.txt").write_text("\n".join(order) + "\n")


def _summary(results: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), str(results)], capture_output=True, text=True, check=False)


def _row(output: str, section: str, first_cell: str) -> list[str]:
    """Return the cells of the first table row in a section that starts with first_cell."""
    text = output.split(f"\n{section}\n", 1)[1]
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("|")
    ]
    return next(row for row in rows if row[0] == first_cell)


def test_change_is_the_median_of_the_per_round_differences(tmp_path: Path) -> None:
    # Per-round differences: +2, -30, +10, so the median is +2. The difference of the medians would be -10.
    _job(tmp_path, "3.11.18", {"before-frozen": [10, 50, 30], "after-today": [12, 20, 40]})
    result = _summary(tmp_path)
    assert result.returncode == 0, result.stderr
    assert _row(result.stdout, "### Change", "after-today vs before-frozen") == [
        "after-today vs before-frozen",
        "+2.00",
    ]
    assert _row(result.stdout, "### Wall time", "before-frozen")[1] == "30.00"


def test_steps_that_a_variant_does_not_have_show_a_dash(tmp_path: Path) -> None:
    _job(tmp_path, "3.15.2", {"before-frozen": [40, 40], "after-today": [20, 20]})
    result = _summary(tmp_path)
    assert result.returncode == 0, result.stderr
    assert _row(result.stdout, "### Per step", "step 3 (PARAM)")[1:] == ["0.00", "—"]
    assert _row(result.stdout, "### Per step", "Wall time")[1:] == ["40.00", "20.00"]


def test_every_round_has_one_table_per_python_with_the_order_and_marks_an_install_not_counted(tmp_path: Path) -> None:
    _job(tmp_path, "3.11.18", {"before-frozen": [10, 11], "after-today": [5, 6]})
    _job(tmp_path, "3.13.18", {"before-frozen": [20, 21], "after-today": [7, 8]})
    metrics = tmp_path / "timing-py3.13.18" / "round2" / "before-frozen" / "metrics.txt"
    metrics.write_text(metrics.read_text().replace("hta_rc=0", "hta_rc=1"))
    result = _summary(tmp_path)
    assert result.returncode == 0, result.stderr
    rounds = result.stdout.split("<summary>Every round</summary>", 1)[1]
    assert _row(rounds, "#### Python 3.11.18", "1") == ["1", "F A", "10.00", "5.00"]
    assert _row(rounds, "#### Python 3.13.18", "2") == ["2", "A F", "21.00\\*", "8.00"]
    assert "Not counted: round 2 before-frozen: step 4 (HTA)." in rounds
