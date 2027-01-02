# Chakra User Guide

This guide is for people who use Chakra. If you change the Chakra code, read the [Development Guide](DEVELOPMENT.md) too.

* [Installation](#installation)
* [Quick start](#quick-start)
* [Tools overview](#tools-overview)
* [Troubleshooting](#troubleshooting)

## Installation

### Requirements

* **Python 3.11 or later.** CI tests Python 3.11, 3.12, 3.13, 3.14 and 3.15 on Linux. The [version bounds](DEVELOPMENT.md#version-bounds) say why 3.11 is the lowest.
* **[uv](https://docs.astral.sh/uv/)**, or `pip`, which comes with Python in a virtual environment.

### Install from PyPI

Chakra is on PyPI as `mlc-chakra`. Install it in a virtual environment. `uv` installs Python 3.11 for you if you do not have it.

```bash
uv venv chakra_env --python 3.11
source chakra_env/bin/activate
uv pip install mlc-chakra
```

Check that the tools run:

```bash
chakra_trace_link --help
```

### Alternative: install with pip

You can use `venv` and `pip` instead of uv. The steps are the same as above.

```bash
python3 -m venv chakra_env
source chakra_env/bin/activate
pip install mlc-chakra
```

Check your Python version with `python3 --version`. If it is older than 3.11, use `python3.11` (or a newer one) in the first command.

### Install from source (for contributors)

Use this only if you change the Chakra code. Everyone else installs from PyPI, as above.

Install [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/) first. The [Development Guide](DEVELOPMENT.md#what-you-need) says how.

```bash
git clone https://github.com/mlcommons/chakra.git
cd chakra
just setup
```

`just setup` installs Python 3.11, the Chakra package and the test and lint tools into `.venv`. The install is editable, so a change to the code takes effect at once. Run `just gate` to check a change. The [Development Guide](DEVELOPMENT.md) explains the daily steps.

### Uninstall

Run this in the virtual environment. With pip, run `pip uninstall mlc-chakra`.

```bash
uv pip uninstall mlc-chakra
```

## Quick start

This example links the host trace and the device trace of one GPU rank. It uses a sample from the Chakra repository.

```bash
mkdir chakra_sample
cd chakra_sample
curl -fLO https://github.com/mlcommons/chakra/raw/main/tests/data/simple_onerank_traces.tar.gz
tar -xzf simple_onerank_traces.tar.gz
chakra_trace_link \
    --rank 0 \
    --chakra-host-trace gpu/host.0.json \
    --chakra-device-trace gpu/device.0.json \
    --output-file gpu/host_device.0.json
```

The command prints `INFO` lines and, for this sample, a few `WARNING:hta` lines from the trace parser. They are normal. The run worked when the last lines say `Linking process successful`. It writes `gpu/host_device.0.json`. The [tools overview](#tools-overview) shows the next step, `chakra_converter`.

## Tools overview

### Execution Trace Link (chakra_trace_link)

Merge Chakra host execution trace and Chakra device execution trace to encode GPU operators into the output execution trace.

```bash
chakra_trace_link \
    --chakra-host-trace /path/to/chakra_host_trace \
    --chakra-device-trace /path/to/chakra_device_trace \
    --rank [RANK] \
    --output-file /path/to/chakra_host_device_trace.json \
    [--log-level LEVEL]
```
* --log-level: (Optional) Log verbosity: DEBUG, INFO (the default), WARNING or ERROR.

When stderr is a terminal, the linker shows its progress on one line of stderr.

The linker adds dependencies between GPU operators on different streams from the `cudaStreamWaitEvent` calls in the
device trace. The first GPU operator submitted to the waiting stream after the wait depends on the last GPU operator
submitted to the event's stream before `cudaEventRecord`; the linker writes this edge to the `sync_dep` field. Kineto
records these waits only when the device trace is collected with
`experimental_config=torch.profiler._ExperimentalConfig(enable_cuda_sync_events=True)`.

### Execution Trace Converter (chakra_converter)

Converts the execution traces from `chakra_trace_link` into traces in the protobuf format. It is responsible for identifying and encoding dependencies for simulation as well. The converter is designed for any downstream simulators that take Chakra execution traces in the protobuf format. It takes an input file in another format and generates a Chakra execution trace output in the protobuf format.

The converter chains the CPU operators of each thread in execution order. A GPU operator depends on the CPU operator
that launched it and on the GPU operators in its `sync_dep` field, such as those on other streams that it waits for
through `cudaStreamWaitEvent`. A CPU operator does not wait for a GPU operator launched before it unless the trace
records a synchronization between them. The converter adds no edges from launch or stream order.

```bash
chakra_converter PyTorch \
    --input /path/to/chakra_host_device_trace.json \
    --output /path/to/chakra_trace \
    [--simulate]
```
* --input: Path to the input file containing the merged Chakra host and device traces in JSON format.
* --output: Path to the output file where the converted Chakra trace will be saved in protobuf format.
* --simulate: (Optional) Enable simulation of operators after the conversion for validation and debugging purposes. This option allows simulation of traces without running them through a simulator. Users can validate the converter or simulator against actual measured values using tools like chrome://tracing or https://perfetto.dev/. Read the duration of the timeline and compare the total execution time against the final simulation time of a trace. Disabled by default because it takes a long time.

### Host traces read by chakra_trace_link and chakra_converter

Both tools read Chakra host traces (PyTorch execution traces) with the same parser, whether the trace comes straight from PyTorch or from `chakra_trace_link`.
* **PyTorch versions:** traces from PyTorch 2.2 or later (schema `1.0.2` and later, for example `1.1.1-chakra.0.0.4`). PyTorch 2.0 and 2.1 wrote an older format, which both tools reject with an error. A schema newer than the newest one Chakra knows is read with the newest known rules, after a warning.
* **Compressed traces:** a path ending in `gz` is read as gzip-compressed JSON, by both tools. `chakra_trace_link` also writes gzip-compressed JSON when `--output-file` ends in `gz`.
* **Errors** name the file, the node id and what is missing, for example `node 13 (aten::normal_): missing attribute(s) tid, which chakra_converter needs`.
* **A trace without a thread root** (a node named `[pytorch|profiler|execution_trace|thread]`) converts to an `.et` without nodes; the converter warns about it.

### Execution Trace Visualizer (chakra_visualizer)

This tool visualizes execution traces in various formats. Here is an example command:

```bash
chakra_visualizer \
    --input_filename /path/to/chakra_et \
    --output_filename /path/to/output.[graphml|pdf|dot]
```

A `.graphml` file can hold parallel edges: a node with both a data and a control dependency on the same parent gets one edge with `dependency="data"` and one with `dependency="control"`. `nx.read_graphml` returns a `MultiDiGraph` for such a file and a `DiGraph` for a file without parallel edges. In Python scripts, pass `force_multigraph=True` to always get a `MultiDiGraph`:

```python
import networkx as nx

graph = nx.read_graphml("/path/to/output.graphml", force_multigraph=True)
```

### Execution Trace Jsonizer (chakra_jsonizer)

Provides a readable JSON format of execution traces:

```bash
chakra_jsonizer \
    --input_filename /path/to/chakra_et \
    --output_filename /path/to/output_json
```

### Execution Trace Linter (chakra_linter)
Grades finished `.et` files for replay, simulation and analysis, and reports the defect behind each gap. The verdict for the chosen use case sets the exit code: `0` for `READY` or `REVIEW`, `1` for `NOT SUITABLE`, `2` when the run cannot gate.

```bash
$ chakra_linter /path/to/traces \
    --use-case replay \
    --report-output report.md
```

- `--use-case` names `replay`, `simulator`, `analysis` or the path of a use case `.toml` file.
- `--recursive` also grades traces in subfolders and below symlinked folders.
- `--report-format html` writes an HTML report.
- `--cli-output FILE --cli-format json|sarif` saves the findings for a dashboard.
- See the [linter guide](../src/linter/README.md) for the rules, the options and how to add a rule.

### Timeline Visualizer (chakra_timeline_visualizer)

Visualizes the execution timeline of traces. This tool serves as a reference implementation for visualizing the simulation of Chakra traces. After simulating Chakra traces, you can visualize the timeline of operator executions. Update the simulator to present when operators are issued and completed. Below is the format needed:

```csv
issue,<dummy_str>=npu_id,<dummy_str>=curr_cycle,<dummy_str>=node_id,<dummy_str>=node_name
callback,<dummy_str>=npu_id,<dummy_str>=curr_cycle,<dummy_str>=node_id,<dummy_str>=node_name
...
```

You can visualize the timeline with the command below.

```bash
chakra_timeline_visualizer \
    --input_filename /path/to/input.csv \
    --output_filename /path/to/output.json \
    --num_npus 4 \
    --npu_frequency 1.5GHz
```

When you open the output file with `chrome://tracing`, you will see an execution timeline like the one below.
![](timeline_visualizer.png)

### Execution Trace Feeder (removed)

The C++ execution trace feeder is no longer part of this repository. Simulators read Chakra execution traces in the protobuf format with their own feeder. ASTRA-sim has one built in.
* ASTRA-sim repository: https://github.com/astra-sim/astra-sim
* ASTRA-sim setup instructions: https://astra-sim.github.io/astra-sim-docs/getting-started/setup.html

## Troubleshooting

### `VersionError` about the protobuf gencode and runtime

A tool stops with a message that starts `google.protobuf.runtime_version.VersionError: Detected` and names a gencode and a runtime version, for example `gencode 6.31.1 runtime 6.30.2`. It means that another package, or a later install, replaced protobuf with an older version.

The tools that read or write Chakra traces in the protobuf format show this error. Examples are `chakra_converter`, `chakra_jsonizer` and `chakra_visualizer`. `chakra_trace_link` does not, so it can work while the others fail. Install Chakra again. uv and pip check the dependencies of an installed package and replace protobuf with a version that Chakra supports:

```bash
uv pip install --upgrade mlc-chakra    # or: pip install --upgrade mlc-chakra
```

### Two Chakra installs

Before the rename, the package was called `chakra`. If you installed it then, remove it before you install `mlc-chakra`. Both packages provide the same `chakra` import package, so both together leave two installs that own the same files.

```bash
uv pip uninstall chakra    # or: pip uninstall chakra
```
