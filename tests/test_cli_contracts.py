import json
import logging
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import networkx as nx
import pytest
from chakra.src.converter.converter import main as converter_main
from chakra.src.host_trace.names import PROCESS_ANNOTATION, THREAD_ANNOTATION
from chakra.src.trace_link.trace_link import main as trace_link_main
from chakra.version import __version__

from tests.conftest import host_node, host_trace_data
from tests.invariants import assert_valid_et_trace

CLI_TOOLS = (
    "chakra_converter",
    "chakra_generator",
    "chakra_jsonizer",
    "chakra_timeline_visualizer",
    "chakra_trace_link",
    "chakra_visualizer",
)
SIMPLE_FIXTURE = Path(__file__).resolve().parent / "data" / "simple_onerank_traces.tar.gz"


def _tool_path(tool: str) -> Path:
    path = Path(sys.executable).parent / tool
    assert path.is_file(), f"console script not installed at {path}"
    return path


def _run_cli(tool: str, args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_tool_path(tool)), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _extract_simple_fixture(dest: Path) -> tuple[Path, Path]:
    dest.mkdir(parents=True, exist_ok=True)
    host_path = dest / "host.0.json"
    device_path = dest / "device.0.json"
    with tarfile.open(SIMPLE_FIXTURE) as archive:
        for member, target in (("gpu/host.0.json", host_path), ("gpu/device.0.json", device_path)):
            extracted = archive.extractfile(member)
            assert extracted is not None, f"missing {member} in {SIMPLE_FIXTURE}"
            target.write_bytes(extracted.read())
    return host_path, device_path


def _write_pytorch_trace(path: Path) -> Path:
    gpu_kernel = host_node(4, "gemm_kernel", 3, cat="kernel", exclusive_dur=2)
    gpu_kernel["attrs"].append({"name": "stream", "type": "uint64", "value": 7})
    trace = host_trace_data(
        nodes=[
            host_node(0, PROCESS_ANNOTATION, 0),
            host_node(1, THREAD_ANNOTATION, 0),
            host_node(2, "linear", 1, exclusive_dur=2),
            host_node(3, "addmm", 2, exclusive_dur=3),
            gpu_kernel,
        ]
    )
    path.write_text(json.dumps(trace))
    return path


def _write_text_workload(path: Path) -> Path:
    path.write_text(
        "DATA\n2\nl0 -1 10 NONE 0 20 NONE 0 30 ALLREDUCE 1024 1\nl1 -1 15 NONE 0 25 NONE 0 35 ALLREDUCE 2048 1\n"
    )
    return path


def _decode_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    index = 0
    length = len(text)
    while True:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        obj, index = decoder.raw_decode(text, index)
        objects.append(obj)
    return objects


def test_chakra_version_is_non_empty_string() -> None:
    assert isinstance(__version__, str)
    assert __version__.strip() != ""


def test_converter_main_without_subcommand_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["chakra_converter"])
    with pytest.raises(SystemExit) as exc_info:
        converter_main()
    assert exc_info.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_converter_main_text_subcommand_writes_valid_et(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workload = _write_text_workload(tmp_path / "workload.txt")
    out_prefix = tmp_path / "text_trace"
    log_path = tmp_path / "text.log"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chakra_converter",
            "--log-filename",
            str(log_path),
            "Text",
            "--input",
            str(workload),
            "--output",
            str(out_prefix),
            "--num-npus",
            "1",
            "--num-passes",
            "1",
        ],
    )
    converter_main()

    summary = assert_valid_et_trace(tmp_path / "text_trace.0.et", require_data_deps=True)
    assert len(summary.nodes) == 7


def test_converter_main_pytorch_simulate_flag_controls_simulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trace_path = _write_pytorch_trace(tmp_path / "pytorch.json")
    out_no_sim = tmp_path / "no_sim.et"
    out_sim = tmp_path / "sim.et"

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chakra_converter",
            "--log-filename",
            str(tmp_path / "no_sim.log"),
            "PyTorch",
            "--input",
            str(trace_path),
            "--output",
            str(out_no_sim),
        ],
    )
    converter_main()
    assert_valid_et_trace(out_no_sim, require_data_deps=True)
    assert "Simulating execution of Chakra nodes" not in caplog.text

    caplog.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chakra_converter",
            "--log-filename",
            str(tmp_path / "sim.log"),
            "PyTorch",
            "--input",
            str(trace_path),
            "--output",
            str(out_sim),
            "--simulate",
        ],
    )
    converter_main()
    assert_valid_et_trace(out_sim, require_data_deps=True)
    assert "Simulating execution of Chakra nodes based on data dependencies." in caplog.text
    assert "Simulation of Chakra node execution completed." in caplog.text


def test_trace_link_main_links_host_and_device_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host_path, device_path = _extract_simple_fixture(tmp_path / "fixture")
    linked_path = tmp_path / "linked.0.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chakra_trace_link",
            "--rank",
            "0",
            "--chakra-host-trace",
            str(host_path),
            "--chakra-device-trace",
            str(device_path),
            "--output-file",
            str(linked_path),
            "--log-level",
            "WARNING",
        ],
    )
    trace_link_main()

    linked = json.loads(linked_path.read_text())
    gpu_nodes = [node for node in linked["nodes"] if node.get("cat") in ("kernel", "gpu_memcpy")]
    assert len(gpu_nodes) > 0


def test_all_console_scripts_help_and_invalid_usage_exit_codes(tmp_path: Path) -> None:
    invalid_cases: list[tuple[str, list[str], str]] = [
        ("chakra_converter", [], "required"),
        ("chakra_converter", ["NotASubcommand"], "invalid choice"),
        ("chakra_generator", ["--not-a-valid-flag"], "unrecognized arguments"),
        ("chakra_jsonizer", [], "--input_filename"),
        ("chakra_timeline_visualizer", [], "--input_filename"),
        ("chakra_trace_link", [], "--rank"),
        ("chakra_visualizer", [], "--input_filename"),
        (
            "chakra_visualizer",
            ["--input_filename", "in.et", "--output_filename", "out.svg"],
            "Unknown output file extension",
        ),
    ]

    with ThreadPoolExecutor(max_workers=len(CLI_TOOLS)) as pool:
        help_futures = {tool: pool.submit(_run_cli, tool, ["--help"], cwd=tmp_path) for tool in CLI_TOOLS}
        invalid_futures = [
            (tool, args, expected_err, pool.submit(_run_cli, tool, args, cwd=tmp_path))
            for tool, args, expected_err in invalid_cases
        ]

        for tool, future in help_futures.items():
            result = future.result()
            assert result.returncode == 0, f"{tool} --help failed: {result.stderr}"
            assert "usage:" in result.stdout, f"{tool} --help missing usage line"

        for tool, args, expected_err, future in invalid_futures:
            result = future.result()
            assert result.returncode == 2, f"{tool} {args} exited {result.returncode}, stderr={result.stderr!r}"
            assert expected_err in result.stderr, f"{tool} {args} stderr={result.stderr!r}"


def test_all_console_scripts_end_to_end_on_real_data(tmp_path: Path) -> None:
    gen_dir = tmp_path / "gen"
    conv_dir = tmp_path / "conv"
    tl_dir = tmp_path / "tl"
    link_dir = tmp_path / "link"
    for directory in (gen_dir, conv_dir, tl_dir, link_dir):
        directory.mkdir()

    pytorch_in = _write_pytorch_trace(conv_dir / "pytorch.json")
    pytorch_out = conv_dir / "pytorch.et"
    pytorch_log = conv_dir / "pytorch_sim.log"

    text_in = _write_text_workload(conv_dir / "workload.txt")
    text_out = conv_dir / "text_out"
    text_log = conv_dir / "text.log"

    tl_in = tl_dir / "timeline.txt"
    tl_in.write_text(
        "issue,npu_id=0,curr_cycle=1000,node_id=1,node_name=COMP_NODE_0\n"
        "callback,npu_id=0,curr_cycle=2500,node_id=1,node_name=COMP_NODE_0\n"
    )
    tl_out = tl_dir / "timeline.json"
    tl_log = tl_dir / "timeline.log"

    host_path, device_path = _extract_simple_fixture(link_dir / "fixture")
    linked_out = link_dir / "linked.0.json"

    with ThreadPoolExecutor(max_workers=5) as pool:
        gen_fut = pool.submit(_run_cli, "chakra_generator", ["--num_npus", "1"], cwd=gen_dir)
        pt_fut = pool.submit(
            _run_cli,
            "chakra_converter",
            [
                "--log-filename",
                str(pytorch_log),
                "PyTorch",
                "--input",
                str(pytorch_in),
                "--output",
                str(pytorch_out),
                "--simulate",
            ],
            cwd=conv_dir,
        )
        text_fut = pool.submit(
            _run_cli,
            "chakra_converter",
            [
                "--log-filename",
                str(text_log),
                "Text",
                "--input",
                str(text_in),
                "--output",
                str(text_out),
                "--num-npus",
                "1",
                "--num-passes",
                "1",
            ],
            cwd=conv_dir,
        )
        tl_fut = pool.submit(
            _run_cli,
            "chakra_timeline_visualizer",
            [
                "--input_filename",
                str(tl_in),
                "--output_filename",
                str(tl_out),
                "--num_npus",
                "1",
                "--npu_frequency",
                "1000",
                "--log_filename",
                str(tl_log),
            ],
            cwd=tl_dir,
        )
        link_fut = pool.submit(
            _run_cli,
            "chakra_trace_link",
            [
                "--rank",
                "0",
                "--chakra-host-trace",
                str(host_path),
                "--chakra-device-trace",
                str(device_path),
                "--output-file",
                str(linked_out),
            ],
            cwd=link_dir,
        )

        gen_res = gen_fut.result()
        assert gen_res.returncode == 0, gen_res.stderr
        dep_et = gen_dir / "two_comp_nodes_dependent.0.et"
        assert_valid_et_trace(dep_et, require_data_deps=True)

        json_out = gen_dir / "dep.json"
        graphml_out = gen_dir / "dep.graphml"
        json_fut = pool.submit(
            _run_cli,
            "chakra_jsonizer",
            ["--input_filename", str(dep_et), "--output_filename", str(json_out)],
            cwd=gen_dir,
        )
        viz_fut = pool.submit(
            _run_cli,
            "chakra_visualizer",
            ["--input_filename", str(dep_et), "--output_filename", str(graphml_out)],
            cwd=gen_dir,
        )

        for name, res in (
            ("chakra_converter PyTorch", pt_fut.result()),
            ("chakra_converter Text", text_fut.result()),
            ("chakra_timeline_visualizer", tl_fut.result()),
            ("chakra_trace_link", link_fut.result()),
            ("chakra_jsonizer", json_fut.result()),
            ("chakra_visualizer", viz_fut.result()),
        ):
            assert res.returncode == 0, f"{name} failed: {res.stderr}"

    assert_valid_et_trace(pytorch_out, require_data_deps=True)
    assert "Simulation of Chakra node execution completed." in pytorch_log.read_text()

    assert_valid_et_trace(conv_dir / "text_out.0.et", require_data_deps=True)

    json_objects = _decode_json_objects(json_out.read_text())
    assert len(json_objects) == 3
    assert json_objects[2]["dataDeps"] == [json_objects[1]["id"]]

    graph = nx.read_graphml(graphml_out)
    assert len(graph.nodes) == 2
    assert [(data["dependency"]) for _, _, data in graph.edges(data=True)] == ["data"]

    tl_payload = json.loads(tl_out.read_text())
    assert len(tl_payload["traceEvents"]) == 1
    assert tl_payload["traceEvents"][0]["name"] == "COMP_NODE_0"

    linked_payload = json.loads(linked_out.read_text())
    assert any(node.get("cat") in ("kernel", "gpu_memcpy") for node in linked_payload["nodes"])
