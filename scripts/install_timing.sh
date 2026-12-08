#!/usr/bin/env bash
#
# Time clean installs of Chakra before and after the dependency changes (#236).
#
# Usage:   scripts/install_timing.sh rounds N OUTDIR     N rounds; each round installs every variant, in a rotating order
#          scripts/install_timing.sh run VARIANT OUTDIR  one install of one variant
#
# Variants:
#   before-frozen  main before #233, its USER_GUIDE.md steps 1-4 (venv, Chakra, PARAM, HTA), PyPI as at the #233 merge
#   before-now     the same install, PyPI as at NOW_CUTOFF
#   after-today    main at AFTER_REF, its USER_GUIDE.md (venv, pip install .), PyPI as at NOW_CUTOFF
#
# Each install writes env.txt, metrics.txt (exit code and seconds of each step, downloads), the logs and pip freeze.
# A failed step is recorded and the next steps still run. The script exits with 1 when anything failed.
#
# Env:     PYTHON_FROZEN  interpreter for before-frozen (CI: actions/setup-python, as before #233)
#          PYTHON_NOW     interpreter for the other variants (CI: uv, as in clean_install_tests.yml)
#          PYPI_JSON_URL  PyPI JSON API, {} is the project (default: https://pypi.org/pypi/{}/json)

set -euo pipefail

BEFORE_REF=2ee864f3b6ada989ebcf78222789bb4e0336d0a3 # main before the #233 merge
BEFORE_CUTOFF=2026-11-05T20:28:23Z                  # the #233 merge
AFTER_REF=3e673f068a1475133d9be942e458f44fee842ccd  # main at the #294 merge
NOW_CUTOFF=2026-12-08T06:07:50Z                     # the #294 merge
PIP_VERSION=26.3                                    # the newest pip before both cutoffs
PARAM_COMMIT=7b19f586dd8b267333114992833a0d7e0d601630 # USER_GUIDE.md before #233
HTA_COMMIT=d731cc2e2249976c97129d409a83bd53d93051f6
CHAKRA_REPO=https://github.com/mlcommons/chakra.git
PARAM_REPO=https://github.com/facebookresearch/param.git
HTA_REPO=https://github.com/facebookresearch/HolisticTraceAnalysis.git
VARIANTS=(before-frozen before-now after-today)

fail() {
    echo "install_timing.sh: $*" >&2
    exit 2
}

now() { date +%s.%N; }

# Run one step with its output in ${OUT}/<log>.log. Record <name>_rc, and <name>_s for a timed step.
# Every step after step 1 needs chakra_env. Without it, the step only records a failure.
run_step() {
    local name="$1" log="$2" timed="$3"
    shift 3
    local rc=0 t0 t1
    if [[ "${name}" != source && "${name}" != venv ]]; then
        if [[ ! -f "${WORK}/chakra_env/bin/activate" ]]; then
            echo "chakra_env is missing (step 1 failed)" >"${OUT}/${log}.log"
            echo "${name}_rc=1" >>"${OUT}/metrics.txt"
            return 0
        fi
        # shellcheck source=/dev/null
        source "${WORK}/chakra_env/bin/activate"
    fi
    t0="$(now)"
    "$@" >"${OUT}/${log}.log" 2>&1 || rc=$?
    t1="$(now)"
    echo "${name}_rc=${rc}" >>"${OUT}/metrics.txt"
    if [[ "${timed}" == timed ]]; then
        awk -v a="${t0}" -v b="${t1}" -v n="${name}" 'BEGIN { printf "%s_s=%.2f\n", n, b - a }' >>"${OUT}/metrics.txt"
        if [[ "${name}" != venv && -f "${WORK}/chakra_env/bin/activate" ]]; then
            pip freeze --all >"${OUT}/freeze_after_${log}.txt" 2>&1 || true
        fi
    fi
}

# The steps chain their commands with &&: `set -e` does not apply inside `run_step ... || rc=$?`.
fetch_source() {
    git init -q "${WORK}/src" \
        && git -C "${WORK}/src" fetch -q --depth 1 "${CHAKRA_REPO}" "${REF}" \
        && mkdir -p "${WORK}/chakra" \
        && git -C "${WORK}/src" archive --format=tar FETCH_HEAD | tar -xf - -C "${WORK}/chakra"
}
step_venv() {
    # shellcheck source=/dev/null
    cd "${WORK}" && "${PYTHON}" -m venv chakra_env && source chakra_env/bin/activate
}
step_pip_upgrade() { pip install "pip==${PIP_VERSION}"; }
step_chakra() { cd "${WORK}/chakra" && pip install -v .; }
step_param() {
    cd "${WORK}" \
        && git clone "${PARAM_REPO}" \
        && cd param/et_replay \
        && git checkout "${PARAM_COMMIT}" \
        && pip install -v .
}
step_hta() {
    cd "${WORK}" \
        && git clone "${HTA_REPO}" \
        && cd HolisticTraceAnalysis \
        && git checkout "${HTA_COMMIT}" \
        && git submodule update --init \
        && pip install -v -r requirements.txt \
        && pip install -v -e .
}

# Import the modules and start the two tools that need PARAM or HTA. Not timed.
smoke() {
    local modules="$1" rc
    if [[ ! -f "${WORK}/chakra_env/bin/activate" ]]; then
        echo "chakra_env is missing (step 1 failed)" >"${OUT}/smoke.log"
        printf '%s\n' smoke_import_rc=1 smoke_converter_rc=1 smoke_trace_link_rc=1 >>"${OUT}/metrics.txt"
        return 0
    fi
    # shellcheck source=/dev/null
    source "${WORK}/chakra_env/bin/activate"
    rc=0
    (cd / && python -I -c "import ${modules}; print('imports ok')") >"${OUT}/smoke.log" 2>&1 || rc=$?
    echo "smoke_import_rc=${rc}" >>"${OUT}/metrics.txt"
    rc=0
    chakra_converter --help >>"${OUT}/smoke.log" 2>&1 || rc=$?
    echo "smoke_converter_rc=${rc}" >>"${OUT}/metrics.txt"
    rc=0
    chakra_trace_link --help >>"${OUT}/smoke.log" 2>&1 || rc=$?
    echo "smoke_trace_link_rc=${rc}" >>"${OUT}/metrics.txt"
}

# Distinct files in pip's "Downloading <file>" lines. -v also shows the downloads of pip's build environment.
downloads() { { grep -hoE '^ *Downloading [^ ]+\.(whl|tar\.gz|zip)' "$@" || true; } | awk '{print $2}' | sed 's#.*/##' | sort -u; }

# Downloads and network retries of the timed steps after step 1.
count() {
    local logs=() step log n total=0
    for step in "${STEPS[@]:1}"; do
        log="${OUT}/$(log_name "${step}").log"
        logs+=("${log}")
        downloads "${log}" >"${OUT}/downloads_${step}.txt"
        n="$(wc -l <"${OUT}/downloads_${step}.txt")"
        total=$((total + n))
        # With no cache, a file that a later step needs again is downloaded again, and counts again.
        echo "${step}_downloads=${n}" >>"${OUT}/metrics.txt"
    done
    downloads "${logs[@]}" >"${OUT}/downloads.txt"
    {
        echo "downloads=${total}"
        echo "distinct_files=$(wc -l <"${OUT}/downloads.txt")"
        echo "network_retries=$(cat "${logs[@]}" | grep -cE 'Retrying|Connection interrupted' || true)"
    } >>"${OUT}/metrics.txt"
}

# Check that PyPI received every downloaded file before the cutoff. Not timed.
cutoff_check() {
    local rc=0 url="https://pypi.org/pypi/{}/json"
    python3 -I - "${CUTOFF}" "${OUT}/downloads.txt" "${PYPI_JSON_URL:-${url}}" >"${OUT}/cutoff_check.txt" 2>&1 <<'EOF' || rc=$?
import json
import re
import sys
import time
import urllib.request
from datetime import datetime

cutoff = datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00"))
files = sorted({line.strip() for line in open(sys.argv[2]) if line.strip()})
url = sys.argv[3]


def fetch(project):
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url.replace("{}", project), timeout=30) as response:
                data = json.load(response)
            return {u["filename"]: u["upload_time_iso_8601"] for release in data["releases"].values() for u in release}
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * attempt)


uploads, bad, newest = {}, 0, ("", "")
for name in files:
    stem = re.sub(r"\.(whl|tar\.gz|zip)$", "", name)
    raw = stem.split("-")[0] if name.endswith(".whl") else stem.rsplit("-", 1)[0]
    project = re.sub(r"[-_.]+", "-", raw).lower()
    if project not in uploads:
        uploads[project] = fetch(project)
    uploaded = uploads[project].get(name)
    if uploaded is None or datetime.fromisoformat(uploaded.replace("Z", "+00:00")) >= cutoff:
        print("PROBLEM", uploaded, name)
        bad += 1
    else:
        newest = max(newest, (uploaded, name))
print(f"{len(files)} files checked, {bad} problem(s); newest upload: {newest[0]} {newest[1]}")
sys.exit(1 if bad else 0)
EOF
    echo "cutoff_rc=${rc}" >>"${OUT}/metrics.txt"
}

log_name() {
    case "$1" in
        venv) echo step1_venv ;;
        chakra) echo step2_chakra ;;
        param) echo step3_param ;;
        hta) echo step4_hta ;;
    esac
}

python_version() { "$1" -c 'import platform; print(platform.python_version())' 2>/dev/null || echo unknown; }

runner_info() {
    echo "runner_image=${ImageOS:-local} ${ImageVersion:-}"
    # shellcheck source=/dev/null
    echo "os=$(if [[ -f /etc/os-release ]]; then . /etc/os-release && echo "${PRETTY_NAME}"; else uname -s; fi)"
    echo "nproc=$(nproc 2>/dev/null || echo unknown)"
}

# One install of one variant into OUTDIR.
run_variant() {
    local variant="$1" recipe imports python_var
    OUT="$2"
    case "${variant}" in
        before-frozen) recipe=old-guide REF="${BEFORE_REF}" CUTOFF="${BEFORE_CUTOFF}" python_var=PYTHON_FROZEN ;;
        before-now) recipe=old-guide REF="${BEFORE_REF}" CUTOFF="${NOW_CUTOFF}" python_var=PYTHON_NOW ;;
        after-today) recipe=new-guide REF="${AFTER_REF}" CUTOFF="${NOW_CUTOFF}" python_var=PYTHON_NOW ;;
        *) fail "unknown variant: ${variant} (one of: ${VARIANTS[*]})" ;;
    esac
    PYTHON="${!python_var:-}"
    [[ -n "${PYTHON}" ]] || fail "${variant} needs ${python_var}, the Python to install with"
    if [[ "${recipe}" == old-guide ]]; then
        STEPS=(venv chakra param hta)
        imports="chakra.schema.protobuf.et_def_pb2, et_replay, hta"
    else
        STEPS=(venv chakra)
        imports="chakra.schema.protobuf.et_def_pb2, hta"
    fi
    mkdir -p "${OUT}"
    [[ ! -e "${OUT}/metrics.txt" ]] || fail "${OUT} already holds results"
    WORK="$(mktemp -d)"
    trap 'rm -rf "${WORK}"' EXIT

    export PIP_UPLOADED_PRIOR_TO="${CUTOFF}" PIP_NO_CACHE_DIR=1 PIP_CONFIG_FILE=/dev/null \
        PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
    {
        echo "variant=${variant}"
        echo "recipe=${recipe}"
        echo "steps=${STEPS[*]}"
        echo "chakra_ref=${REF}"
        if [[ "${recipe}" == old-guide ]]; then
            echo "param_commit=${PARAM_COMMIT}"
            echo "hta_commit=${HTA_COMMIT}"
        fi
        echo "cutoff=${CUTOFF}"
        echo "pip_version=${PIP_VERSION}"
        echo "python=${python_var}"
        echo "python_version=$(python_version "${PYTHON}")"
        echo "python_path=${PYTHON}"
        echo "date_utc=$(date -u +%FT%TZ)"
    } >"${OUT}/env.txt"

    run_step source source_fetch untimed fetch_source
    run_step venv step1_venv timed step_venv
    run_step pip_upgrade pip_upgrade untimed step_pip_upgrade
    run_step chakra step2_chakra timed step_chakra
    if [[ "${recipe}" == old-guide ]]; then
        run_step param step3_param timed step_param
        run_step hta step4_hta timed step_hta
    fi
    local last
    last="${OUT}/freeze_after_$(log_name "${STEPS[-1]}").txt"
    if [[ -f "${last}" ]]; then
        cp "${last}" "${OUT}/freeze.txt"
    fi
    smoke "${imports}"
    count
    cutoff_check
    cat "${OUT}/metrics.txt"
    ! grep -E '_rc=' "${OUT}/metrics.txt" | grep -qv '_rc=0$'
}

# N rounds. Round r starts at variant r, so each variant runs early and late.
run_rounds() {
    local n="$1" out="$2" failed=0 r i variant order
    [[ "${n}" =~ ^[1-9][0-9]*$ ]] || fail "N must be a positive whole number: ${n}"
    [[ -n "${PYTHON_FROZEN:-}" ]] || fail "set PYTHON_FROZEN, the Python for before-frozen"
    [[ -n "${PYTHON_NOW:-}" ]] || fail "set PYTHON_NOW, the Python for the other variants"
    mkdir -p "${out}"
    [[ ! -e "${out}/runner.txt" ]] || fail "${out} already holds results"
    {
        echo "python_version=$(python_version "${PYTHON_NOW}")"
        echo "python_frozen_version=$(python_version "${PYTHON_FROZEN}")"
        echo "rounds=${n}"
        runner_info
    } >"${out}/runner.txt"
    for ((r = 1; r <= n; r++)); do
        order=()
        for ((i = 0; i < ${#VARIANTS[@]}; i++)); do
            order+=("${VARIANTS[(i + r - 1) % ${#VARIANTS[@]}]}")
        done
        echo "round${r}=${order[*]}" >>"${out}/order.txt"
        for variant in "${order[@]}"; do
            echo "==> round ${r}/${n}: ${variant}"
            "${BASH_SOURCE[0]}" run "${variant}" "${out}/round${r}/${variant}" || failed=1
        done
    done
    return "${failed}"
}

case "${1:-}" in
    run)
        [[ $# -eq 3 ]] || fail "usage: $0 run VARIANT OUTDIR"
        run_variant "$2" "$3"
        ;;
    rounds)
        [[ $# -eq 3 ]] || fail "usage: $0 rounds N OUTDIR"
        run_rounds "$2" "$3"
        ;;
    *) fail "usage: $0 rounds N OUTDIR | $0 run VARIANT OUTDIR" ;;
esac
