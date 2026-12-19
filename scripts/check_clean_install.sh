#!/usr/bin/env bash
#
# Prove that a fresh install of Chakra works on the current Python.
#
# Steps:
#   1. build the sdist and the wheel from it, and install the wheel in a fresh venv
#      check that chakra.version.__version__ is the version setuptools-scm works out for this checkout
#   2. run all seven tools with --help (exit code 0)
#   3. import the generated protobuf modules in a fresh interpreter
#   4. run chakra_trace_link, chakra_converter and chakra_jsonizer on the simple_onerank fixture
#      (traces collected on a GPU)
#   5. install the lowest protobuf that the package allows, and repeat steps 2 to 4
#
# After each tool runs we check: exit code 0, the output exists and decodes, no ERROR/CRITICAL
# log line and no Traceback in stdout, stderr or debug.log. WARNING lines are counted, not fatal.
#
# Usage:   scripts/check_clean_install.sh
# Env:     PYTHON          interpreter used to create the venvs (default: python3)
#          TRACE_SETS      space-separated fixture sets to run (default: every directory in the fixture)
#          KEEP_WORKDIR=1  do not delete the temporary work directory on exit (default: 0)
#          FAILURE_ARTIFACTS_DIR  if the run fails, copy the logs and trace outputs into this directory

set -euo pipefail

PYTHON="${PYTHON:-python3}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIXTURE="${REPO_ROOT}/tests/data/simple_onerank_traces.tar.gz"
TOOLS=(
    chakra_converter
    chakra_generator
    chakra_jsonizer
    chakra_linter
    chakra_timeline_visualizer
    chakra_trace_link
    chakra_visualizer
)
INVALID_GRAPH_MSG="Critical path analysis encountered an invalid graph structure"

WORK="$(mktemp -d)"
LOGS="${WORK}/logs"
mkdir -p "${LOGS}"

# On exit: if the run failed and FAILURE_ARTIFACTS_DIR is set, copy the logs and the trace sets (linked JSON, .et,
# debug.log and input traces) there so CI can upload them; then delete the work directory unless KEEP_WORKDIR=1.
cleanup() {
    local rc=$?
    if [[ ${rc} -ne 0 && -n "${FAILURE_ARTIFACTS_DIR:-}" ]]; then
        mkdir -p "${FAILURE_ARTIFACTS_DIR}"
        cp -r "${LOGS}" "${FAILURE_ARTIFACTS_DIR}/" 2>/dev/null || true
        [[ -d "${WORK}/trace" ]] && cp -r "${WORK}/trace" "${FAILURE_ARTIFACTS_DIR}/" 2>/dev/null || true
        echo "Logs and traces of the failed run copied to ${FAILURE_ARTIFACTS_DIR}" >&2
    fi
    if [[ "${KEEP_WORKDIR:-0}" == "1" ]]; then
        echo "Work directory kept at ${WORK}"
    else
        rm -rf "${WORK}"
    fi
}
trap cleanup EXIT
TOTAL_WARNINGS=0

step() { printf '\n==> %s\n' "$*"; }
fail() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }

# Run a command with stdout+stderr captured to ${LOGS}/<name>.log; replay the log and fail on a non-zero exit.
run_logged() {
    local name="$1"
    shift
    local rc=0
    "$@" >"${LOGS}/${name}.log" 2>&1 || rc=$?
    cat "${LOGS}/${name}.log"
    [[ ${rc} -eq 0 ]] || fail "${name} exited with code ${rc}"
}

# Fail on Traceback or ERROR/CRITICAL log lines in the given files; add WARNING lines to the running count.
# Chakra logs as "LEVEL:root:msg" or "LEVEL [date] msg" and HTA/traceinsight as "[date] file:line [LEVEL]: msg",
# so a level is matched either at the line start or as "[LEVEL]:".
check_logs() {
    local name="$1"
    shift
    local f
    for f in "$@"; do
        [[ -f "${f}" ]] || continue
        if grep -q "${INVALID_GRAPH_MSG}" "${f}"; then
            fail "${name}: '${INVALID_GRAPH_MSG}' found in ${f}"
        fi
        if grep -n '^Traceback (most recent call last)' "${f}"; then
            fail "${name}: Traceback found in ${f}"
        fi
        if grep -nE '^(ERROR|CRITICAL)([: ]|$)|\[(ERROR|CRITICAL)\]:' "${f}"; then
            fail "${name}: ERROR-level log line found in ${f}"
        fi
        local n
        n="$(grep -cE '^WARNING([: ]|$)|\[WARNING\]:' "${f}" || true)"
        TOTAL_WARNINGS=$((TOTAL_WARNINGS + n))
        echo "${name}: ${n} WARNING line(s) in $(basename "${f}")"
    done
}

# ---------------------------------------------------------------------------------------------------------------------
step "Build the sdist and the wheel from it (python -m build) in a throwaway venv"
"${PYTHON}" -m venv "${WORK}/build-venv"
SCM_PIN="$(sed -n 's/.*"setuptools-scm==\([^"]*\)".*/\1/p' "${REPO_ROOT}/pyproject.toml")"
[[ -n "${SCM_PIN}" ]] || fail "no setuptools-scm pin found in pyproject.toml"
"${WORK}/build-venv/bin/python" -m pip install --quiet --upgrade pip build "setuptools-scm==${SCM_PIN}"
# Build from a copy so the build never writes build/ or *.egg-info into the working tree.
mkdir "${WORK}/src"
(cd "${REPO_ROOT}" && git ls-files --cached --others --exclude-standard -z | tar --null -T - -cf -) | tar -xf - -C "${WORK}/src"
# The copy has no .git, so setuptools-scm cannot find the version there. Work it out in the checkout instead.
VERSION="$(cd "${REPO_ROOT}" && "${WORK}/build-venv/bin/python" -I -m setuptools_scm)"
echo "Version: ${VERSION}"
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLC_CHAKRA="${VERSION}" \
    "${WORK}/build-venv/bin/python" -m build --outdir "${WORK}/dist" "${WORK}/src"
WHEEL="$(ls "${WORK}"/dist/*.whl)"
echo "Built ${WHEEL}"

step "Install the wheel in a fresh venv"
"${PYTHON}" -m venv "${WORK}/venv"
VPY="${WORK}/venv/bin/python"
BIN="${WORK}/venv/bin"
"${VPY}" -m pip install --quiet --upgrade pip
"${VPY}" -m pip install "${WHEEL}"
"${VPY}" -m pip list

# ---------------------------------------------------------------------------------------------------------------------
step "Check the installed version"
installed="$(cd "${WORK}" && "${VPY}" -I -c 'from chakra.version import __version__; print(__version__)')"
echo "chakra.version.__version__: ${installed}"
[[ "${installed}" == "${VERSION}" ]] || fail "chakra.version.__version__ is ${installed}, expected ${VERSION}"

# ---------------------------------------------------------------------------------------------------------------------
step "Run every tool with --help"
# $1 names the pass, "newest" or "lowest" protobuf. It goes in the name of every log and output, so no pass overwrites
# the files of another, and a file of one pass cannot satisfy the checks of the other.
check_help() {
    local pass="$1"
    local tool
    for tool in "${TOOLS[@]}"; do
        [[ -x "${BIN}/${tool}" ]] || fail "${tool} is not installed in the venv"
        run_logged "${tool}_${pass}_help" "${BIN}/${tool}" --help >/dev/null
        echo "ok: ${tool} --help"
    done
}
check_help newest

# ---------------------------------------------------------------------------------------------------------------------
step "Import the generated protobuf modules in a fresh interpreter"
check_protobuf_imports() {
    # Run from ${WORK} with -I so the source checkout cannot shadow the installed package.
    (
        cd "${WORK}"
        "${VPY}" -I - <<'EOF'
import importlib
import importlib.resources as resources
from importlib.metadata import version

print("protobuf", version("protobuf"))
for module in ("chakra.schema.protobuf.et_def_pb2", "chakra.schema.protobuf.storage_pb2"):
    importlib.import_module(module)
    print("imported", module)

package_files = resources.files("chakra.schema.protobuf")
for name in ("et_def.proto", "storage.proto", "et_def_pb2.pyi", "storage_pb2.pyi"):
    assert package_files.joinpath(name).is_file(), f"{name} is missing from the installed package"
    print("packaged", name)

grpc_modules = [f.name for f in package_files.iterdir() if f.name.endswith("_pb2_grpc.py")]
assert not grpc_modules, f"gRPC modules are in the installed package: {grpc_modules}"
EOF
    ) || fail "protobuf import check failed"
}
check_protobuf_imports

# ---------------------------------------------------------------------------------------------------------------------
step "Extract the fixture"
mkdir -p "${WORK}/trace"
tar -xzf "${FIXTURE}" -C "${WORK}/trace"
if [[ -n "${TRACE_SETS:-}" ]]; then
    read -r -a SETS <<<"${TRACE_SETS}"
else
    SETS=()
    for dir in "${WORK}"/trace/*/; do SETS+=("$(basename "${dir}")"); done
fi
[[ ${#SETS[@]} -gt 0 ]] || fail "fixture contains no trace sets"
echo "Trace sets: ${SETS[*]}"

# Link, convert and jsonize one trace set (a directory with host.0.json and device.0.json), checking every output.
# $2 names the pass, as for check_help.
run_trace_set() {
    local set="$1"
    local pass="$2"
    local dir="${WORK}/trace/${set}"
    local host_trace="${dir}/host.0.json"
    local device_trace="${dir}/device.0.json"
    [[ -f "${host_trace}" && -f "${device_trace}" ]] || fail "${set}: missing host.0.json or device.0.json"
    local linked="${dir}/linked.${pass}.json"
    local et_out="${dir}/chakra.${pass}.et"
    local debug_log="${dir}/debug.${pass}.log"
    local json_out="${dir}/chakra.${pass}.json"

    step "[${set}, ${pass} protobuf] chakra_trace_link"
    run_logged "${set}_${pass}_trace_link" "${BIN}/chakra_trace_link" \
        --rank 0 \
        --chakra-host-trace "${host_trace}" \
        --chakra-device-trace "${device_trace}" \
        --output-file "${linked}"
    check_logs "${set}_${pass}_trace_link" "${LOGS}/${set}_${pass}_trace_link.log"
    [[ -s "${linked}" ]] || fail "${set}: trace_link did not produce ${linked}"
    "${VPY}" -I -c 'import json, sys; json.load(open(sys.argv[1]))' "${linked}" \
        || fail "${set}: linked trace is not valid JSON"
    echo "ok: linked trace parses as JSON"

    step "[${set}, ${pass} protobuf] chakra_converter"
    run_logged "${set}_${pass}_converter" "${BIN}/chakra_converter" --log-filename "${debug_log}" \
        PyTorch --input "${linked}" --output "${et_out}"
    check_logs "${set}_${pass}_converter" "${LOGS}/${set}_${pass}_converter.log" "${debug_log}"
    [[ -s "${et_out}" ]] || fail "${set}: converter did not produce ${et_out}"
    "${VPY}" -I - "${et_out}" <<'EOF' || fail "${set}: converted .et failed structural checks"
import sys

from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node
from chakra.src.third_party.utils.protolib import decodeMessage, openFileRd

et = openFileRd(sys.argv[1])
try:
    metadata = GlobalMetadata()
    assert decodeMessage(et, metadata), "could not read the GlobalMetadata header"
    node_ids = set()
    data_deps = []
    node = Node()
    while decodeMessage(et, node):
        assert node.id not in node_ids, f"duplicate node id: {node.id}"
        node_ids.add(node.id)
        data_deps.extend(node.data_deps)
finally:
    et.close()

assert len(node_ids) > 0, "the .et file contains 0 nodes"
total_data_deps = len(data_deps)
assert total_data_deps > 0, "the .et file contains 0 data_deps edges"
dangling_data_deps = [dep for dep in data_deps if dep not in node_ids]
assert not dangling_data_deps, (
    f"the .et file contains {len(dangling_data_deps)} dangling data_deps (first: {dangling_data_deps[:5]})"
)
print(f"ok: .et decodes, {len(node_ids)} nodes, {total_data_deps} data_deps")
EOF

    # The linter grades the file the converter wrote; exit 0 means suitable or review for the use case.
    local use_case
    for use_case in replay simulator analysis; do
        step "[${set}, ${pass} protobuf] chakra_linter --use-case ${use_case}"
        run_logged "${set}_${pass}_linter_${use_case}" "${BIN}/chakra_linter" \
            --cli-color never --use-case "${use_case}" "${et_out}"
    done

    # The jsonizer is the only tool that uses google.protobuf.json_format.
    step "[${set}, ${pass} protobuf] chakra_jsonizer"
    run_logged "${set}_${pass}_jsonizer" "${BIN}/chakra_jsonizer" \
        --input_filename "${et_out}" --output_filename "${json_out}"
    check_logs "${set}_${pass}_jsonizer" "${LOGS}/${set}_${pass}_jsonizer.log"
    "${VPY}" -I - "${json_out}" <<'EOF' || fail "${set}: jsonizer output is not JSON objects with nodes"
import json
import re
import sys

text = open(sys.argv[1]).read()
decoder, space = json.JSONDecoder(), re.compile(r"\s*")
objects, index = 0, space.match(text).end()
while index < len(text):  # the jsonizer writes one object after the other, with no separator
    _, index = decoder.raw_decode(text, index)
    index = space.match(text, index).end()
    objects += 1
assert objects > 1, f"the jsonizer wrote {objects} object(s): no node after the metadata"
print(f"ok: jsonizer output parses, {objects - 1} nodes")
EOF
}

for set in "${SETS[@]}"; do
    run_trace_set "${set}" newest
done

# ---------------------------------------------------------------------------------------------------------------------
step "Install the lowest protobuf that the package allows"
installed_protobuf() { "${VPY}" -I -c 'from importlib.metadata import version; print(version("protobuf"))'; }
NEWEST="$(installed_protobuf)"
# The lower bound is the version of the committed gencode (scripts/gen_proto.sh): a newer gencode needs a newer runtime.
FLOOR="$("${VPY}" -I "${REPO_ROOT}/scripts/protobuf_floor.py")" || fail "no protobuf lower bound in the package"
NEWEST_WARNINGS="${TOTAL_WARNINGS}"
"${VPY}" -m pip install --quiet "protobuf==${FLOOR}"
[[ "$(installed_protobuf)" == "${FLOOR}" ]] || fail "protobuf is $(installed_protobuf), expected ${FLOOR}"
# pip installs the lowest protobuf even when another package needs a newer one, and only prints a warning.
"${VPY}" -m pip check || fail "the lowest protobuf conflicts with another installed package"
# The import check comes first: it prints a gencode/runtime VersionError, and check_help only logs it.
step "Import the generated protobuf modules with protobuf ${FLOOR}"
check_protobuf_imports
step "Run every tool with --help, with protobuf ${FLOOR}"
check_help lowest
for set in "${SETS[@]}"; do
    run_trace_set "${set}" lowest
done

# ---------------------------------------------------------------------------------------------------------------------
step "Summary"
echo "All checks passed on $("${VPY}" --version) with protobuf ${NEWEST} and ${FLOOR}."
LOWEST_WARNINGS=$((TOTAL_WARNINGS - NEWEST_WARNINGS))
echo "WARNING lines (not fatal): ${NEWEST_WARNINGS} with protobuf ${NEWEST}, ${LOWEST_WARNINGS} with ${FLOOR}"
