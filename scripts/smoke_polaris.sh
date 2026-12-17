#!/bin/bash
# =============================================================================
# smoke_polaris.sh -- self-contained smoke test for pipelined rounds on Polaris
#
# Usage (from an interactive compute node):
#   qsub -I -l select=1 -l walltime=1:00:00 -l filesystems=home:grand -q debug -A VeloC
#   cd /lus/grand/projects/VeloC/atkia/parallel_tree
#   ./scripts/smoke_polaris.sh [RUN_NAME]
#
# What it does, in order:
#   1. env setup (modules, conda, proxies, HF cache)
#   2. per-run directory under runlogs/ with RUN.md manifest
#   3. vLLM generator server  -> physical GPU 0, port 18000
#   4. (optional) vLLM PRM server -> physical GPU 2, port 18001  (PRM_VLLM=1)
#   5. audit_metrics.py against live /metrics endpoint(s)  [saved to run dir]
#   6. DCGM GPU sampler + legacy vLLM monitor, both backgrounded
#   7. controller smoke run (pipelined, GPU 1 for the in-process HF PRM)
#   8. cleanup + manifest finalization on exit, success or failure
#
# GPU layout (4x A100-40G per Polaris node):
#   GPU 0: vLLM generator          GPU 1: HF PRM (controller process)
#   GPU 2: optional vLLM PRM       GPU 3: free
# =============================================================================
set -euo pipefail
PROFILE_LAUNCH_START_UNIX=$(date +%s)

# ------------------------- CONFIG: EDIT THESE ------------------------------ #
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Environment setup used by the earlier ToT Polaris jobs.
# Prefer a copy inside the new repository, otherwise reuse the old setup script.
ENV_SETUP="${ENV_SETUP:-${PROJECT_ROOT}/fastTree_polaris_env.sh}"
if [[ ! -f "${ENV_SETUP}" ]]; then
    ENV_SETUP="/lus/grand/projects/VeloC/atkia/tot_fastTree/fastTree_polaris_env.sh"
fi

# Shared model/cache root used by the Polaris jobs.
CONTAINERS_DIR="/lus/grand/projects/VeloC/atkia/containers"
VLLM_SIF="${CONTAINERS_DIR}/vllm-openai.sif"
CACHE_ROOT="/lus/grand/projects/VeloC/atkia/hf_cache"
CACHE_ROOT="/lus/grand/projects/VeloC/atkia/hf_cache"
GEN_MODEL="${GEN_MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
PRM_MODEL="peiyi9979/math-shepherd-mistral-7b-prm"
GEN_PORT=18000
PRM_PORT=18001
PRM_VLLM="${PRM_VLLM:-1}"                   # 1 = also launch vLLM PRM server (GPU 2)
GEN_GPU_MEM_UTIL=0.90                       # dedicated GPU -> generous KV
DATASET="${DATASET:-data/math500_gsm8k_format.jsonl}"
BATCH_PROBLEMS="${BATCH_PROBLEMS:-1}"

PRM_VLLM="${PRM_VLLM:-0}"
HF_PRM_HTTP="${HF_PRM_HTTP:-0}"

GEN_PORT="${GEN_PORT:-18000}"
PRM_PORT="${PRM_PORT:-18001}"

export HF_HUB_OFFLINE=1

if [[ "${PRM_VLLM}" == "1" && "${HF_PRM_HTTP}" == "1" ]]; then
    echo "[ERROR] PRM_VLLM and HF_PRM_HTTP cannot both be 1"
    exit 1
fi


BUDGET_TIME="${BUDGET_TIME:-60}"
BASE_SEED="${BASE_SEED:-42}"
PIPE_CONCURRENCY=64

SEARCH_WIDTH="${SEARCH_WIDTH:-4}"
SEARCH_BRANCHING="${SEARCH_BRANCHING:-4}"

STREAM_CHILDREN="${STREAM_CHILDREN:-1}"
NODE_BOUNDARY="${NODE_BOUNDARY:-step}"
NODE_TOKENS="${NODE_TOKENS:-100}"
PRM_MODE="${PRM_MODE:-full}"
if [[ "$PRM_MODE" == incremental ]]; then
    PRM_DISPATCH_MODE="${PRM_DISPATCH_MODE:-immediate}"
else
    PRM_DISPATCH_MODE="${PRM_DISPATCH_MODE:-grouped}"
fi
MAX_PROBLEMS="${MAX_PROBLEMS:-50}"
ROUND_CLOSE_FRACTION="${ROUND_CLOSE_FRACTION:-0}"
RUN_EARLY_CLOSE_ABLATION="${RUN_EARLY_CLOSE_ABLATION:-0}"
RUN_MOTIVATION_PROFILE="${RUN_MOTIVATION_PROFILE:-0}"
RUN_ONLINE_RULE_SMOKE="${RUN_ONLINE_RULE_SMOKE:-0}"
if [[ "$RUN_ONLINE_RULE_SMOKE" == 1 ]]; then
    [[ "$RUN_MOTIVATION_PROFILE" == 0 && "$RUN_EARLY_CLOSE_ABLATION" == 0 && "$HF_PRM_HTTP" == 0 ]] || {
        echo "Online rules cannot be mixed with profiling, fraction ablation, or HF PRM HTTP" >&2; exit 2;
    }
    PRM_VLLM=1
    PRM_MODE=incremental
    PRM_DISPATCH_MODE=immediate
    BATCH_PROBLEMS=1
    STREAM_CHILDREN=1
    NODE_BOUNDARY=step
    ROUND_CLOSE_FRACTION=0
    RUN_KNEE=0
fi
if [[ "${RUN_MOTIVATION_PROFILE}" == "1" ]]; then
    [[ "${RUN_EARLY_CLOSE_ABLATION}" == 0 && "${HF_PRM_HTTP}" == 0 ]] || {
        echo "Motivation profiling uses a separate vLLM PRM and cannot be mixed with the early-close sweep" >&2
        exit 2
    }
    # This mode is deliberately one seed, native full wait, no seconds cap.
    GEN_MODEL="${MOTIVATION_GEN_MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
    PRM_MODE=incremental
    PRM_DISPATCH_MODE=immediate
    PRM_VLLM=1
    BATCH_PROBLEMS=1
    STREAM_CHILDREN=1
    NODE_BOUNDARY=step
    ROUND_CLOSE_FRACTION=0
    BUDGET_TIME=0
    export SEARCH_TOP_M="${SEARCH_TOP_M:-32}"
fi
if [[ "${RUN_EARLY_CLOSE_ABLATION}" == "1" ]]; then
    [[ "${PRM_MODE}" == incremental && "${PRM_DISPATCH_MODE}" == immediate && "${PRM_VLLM}" == 1 && "${BATCH_PROBLEMS}" == 1 && "${STREAM_CHILDREN}" == 1 ]] || {
        echo "Early-close ablation requires PRM_MODE=incremental PRM_DISPATCH_MODE=immediate PRM_VLLM=1 BATCH_PROBLEMS=1 STREAM_CHILDREN=1" >&2
        exit 2
    }
fi
case "$PRM_DISPATCH_MODE" in
    grouped) ;;
    immediate)
        [[ "$PRM_MODE" == incremental ]] || { echo "Immediate PRM dispatch requires PRM_MODE=incremental" >&2; exit 2; } ;;
    *) echo "PRM_DISPATCH_MODE must be grouped or immediate" >&2; exit 2 ;;
esac

PRM_CONFIG_PATH="${PRM_CONFIG_PATH:-${PROJECT_ROOT}/configs/contract/dpts_match.yaml}"

# Knee characterization
RUN_KNEE="${RUN_KNEE:-1}"
GEN_KNEE_PROMPT_TOKENS=291
#
# # Temporary estimate until we measure actual PRM input tokens.
PRM_KNEE_PROMPT_TOKENS=393
# --------------------------------------------------------------------------- #

RUN_NAME="${1:-smoke_pipelined}"
TS=$(date +"%Y%m%d_%H%M%S")
RUN_DIR="${PROJECT_ROOT}/runlogs/${TS}_${RUN_NAME}"
mkdir -p "${RUN_DIR}"
lfs setstripe -c 4 "$RUN_DIR"

snapshot_vllm_metrics () {
    local port="$1"
    local outfile="$2"

    curl -fsS --max-time 10 \
        "http://127.0.0.1:${port}/metrics" \
        > "${outfile}" || {
            echo "[WARN] failed to snapshot metrics from port ${port}"
        }
}

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "${RUN_DIR}/launcher.log"; }

# ------------------------- 1. ENVIRONMENT ---------------------------------- #
cd "${PROJECT_ROOT}"

ml use /soft/modulefiles
ml spack-pe-base
ml apptainer

if [[ ! -f "${VLLM_SIF}" ]]; then
	    echo "FATAL: vLLM container not found: ${VLLM_SIF}"
	        exit 1
fi

# Apptainer working directories should be on node-local /tmp.
# JOB_TAG="${PBS_JOBID:-interactive_${TS}}"
# JOB_SHORT="${JOB_TAG%%.*}"
#
# export BASE_SCRATCH_DIR="/tmp/${USER}/${JOB_SHORT}"
# export APPTAINER_TMPDIR="${BASE_SCRATCH_DIR}/apptainer-tmpdir"
# export APPTAINER_CACHEDIR="${BASE_SCRATCH_DIR}/apptainer-cachedir"
#
# mkdir -p \
#     "${APPTAINER_TMPDIR}" \
#         "${APPTAINER_CACHEDIR}"

set +u
source "${ENV_SETUP}"
set -u

# The environment script may change directories or export an old EXP_ROOT.
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# ---------------------------------------------------------------------------
# Hugging Face / model caches
#
# Your previous scripts used both of these historical layouts:
#   /lus/.../hf_cache/hf/hub
#   /lus/.../hf_cache/hub
#
# Detect whichever is currently populated.
# ---------------------------------------------------------------------------
if [[ -d "${CACHE_ROOT}/hf/hub" ]]; then
    export HF_HOME="${CACHE_ROOT}/hf"
elif [[ -d "${CACHE_ROOT}/hub" ]]; then
    export HF_HOME="${CACHE_ROOT}"
else
    # Default to the layout used by the recent ToT PBS scripts.
    export HF_HOME="${CACHE_ROOT}/hf"
fi

export HF_HOME="${CACHE_ROOT}/hf"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/hf"
export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/hf"
export HF_HUB_CACHE="${CACHE_ROOT}/hf"
export HF_DATASETS_CACHE="${CACHE_ROOT}/hf/datasets"
export TORCH_HOME="${CACHE_ROOT}/torch"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"

mkdir -p \
	"${CACHE_ROOT}/hf" \
	"${CACHE_ROOT}/hf/hub" \
	"${CACHE_ROOT}/hf/datasets" \
	"${CACHE_ROOT}/torch" \
	"${CACHE_ROOT}/triton"

# Avoid Xet-related downloads/issues on Polaris.
export HF_HUB_DISABLE_XET=1

# Set HF_HUB_OFFLINE=1 when both generator and PRM are definitely cached.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-${HF_HUB_OFFLINE}}"

# Gated Llama model access, needed only if a local snapshot is incomplete.
if [[ -r "${HOME}/.secrets/hf_token" ]]; then
    export HF_TOKEN
    HF_TOKEN="$(<"${HOME}/.secrets/hf_token")"
    export HUGGINGFACE_HUB_TOKEN="${HF_TOKEN}"
fi

# ---------------------------------------------------------------------------
# Polaris proxy
#
# no_proxy is essential here. curl uses --noproxy below, but the new async
# backend uses Python HTTP clients, which otherwise may send localhost vLLM
# requests through the ALCF proxy.
# ---------------------------------------------------------------------------
export http_proxy="http://proxy.alcf.anl.gov:3128"
export https_proxy="http://proxy.alcf.anl.gov:3128"
export ftp_proxy="http://proxy.alcf.anl.gov:3128"

export HTTP_PROXY="${http_proxy}"
export HTTPS_PROXY="${https_proxy}"
export FTP_PROXY="${ftp_proxy}"

export no_proxy="localhost,127.0.0.1,0.0.0.0,::1,.cm.polaris.alcf.anl.gov,.polaris.alcf.anl.gov,.alcf.anl.gov"
export NO_PROXY="${no_proxy}"

# ---------------------------------------------------------------------------
# Short temporary/cache paths
# ---------------------------------------------------------------------------
JOB_TAG="${PBS_JOBID:-interactive_${TS}}"
JOB_SHORT="${JOB_TAG%%.*}"
SAFE_RUN_NAME="${RUN_NAME//[^A-Za-z0-9_.-]/_}"

export SHORT_TMP="/tmp/${USER}/pipe_${JOB_SHORT}"
export TMPDIR="${SHORT_TMP}"
export TMP="${SHORT_TMP}"
export TEMP="${SHORT_TMP}"

export VLLM_RUNTIME_CACHE="${SHORT_TMP}/vllm-runtime"
export VLLM_CACHE_ROOT="${VLLM_RUNTIME_CACHE}/vllm"
export TORCHINDUCTOR_CACHE_DIR="${VLLM_RUNTIME_CACHE}/torchinductor"
export TRITON_CACHE_DIR="${VLLM_RUNTIME_CACHE}/triton"
export XDG_CACHE_HOME="${VLLM_RUNTIME_CACHE}/xdg"

mkdir -p \
    "${SHORT_TMP}" \
    "${VLLM_CACHE_ROOT}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TRITON_CACHE_DIR}" \
    "${XDG_CACHE_HOME}"

chmod -R 700 "${SHORT_TMP}"
# ---------------------------------------------------------------------------
# Runtime behavior
# ---------------------------------------------------------------------------
export TOKENIZERS_PARALLELISM=false
export USE_TF=0
export TRANSFORMERS_NO_TF=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

export VLLM_HOST_IP=127.0.0.1
export HOST_IP=127.0.0.1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export VLLM_NO_USAGE_STATS=1
export VLLM_LOGGING_LEVEL=WARNING
export PRM_CONFIG="${RUN_DIR}/config_snapshot.yaml"
export PRM_VLLM_URL="http://127.0.0.1:18001"

# Fail now rather than after server launch.
command -v python >/dev/null || {
    echo "FATAL: python not found after sourcing ${ENV_SETUP}"
    exit 1
}

command -v apptainer >/dev/null || {
	    echo "FATAL: apptainer command not available"
    exit 1
}

[[ -f "${VLLM_SIF}" ]] || {
	    echo "FATAL: vLLM container missing: ${VLLM_SIF}"
    exit 1
}
log "environment setup: ${ENV_SETUP}"
log "python: $(command -v python)"
log "vllm: $(command -v vllm)"
log "HF_HOME: ${HF_HOME}"
log "temporary directory: ${SHORT_TMP}"
# ------------------------- 2. RUN MANIFEST --------------------------------- #
GIT_HASH=$(git rev-parse --short HEAD 2>/dev/null || echo "n/a")
GIT_DIRTY=$(git diff --quiet 2>/dev/null && echo "clean" || echo "DIRTY")

cat > "${RUN_DIR}/RUN.md" <<EOF
# Run: ${RUN_NAME}
- **timestamp**: ${TS}
- **node**: $(hostname)
- **git**: ${GIT_HASH} (${GIT_DIRTY})
- **environment setup**: ${ENV_SETUP}
- **active conda env**: ${CONDA_DEFAULT_ENV:-unknown}
- **python**: $(command -v python)
- **HF_HOME**: ${HF_HOME}

## Purpose
Smoke test of pipelined rounds (per-request async generation + PRM scoring
overlapped inside each round) with per-request seeds. Verifying:
pipeline stats in batch_metrics, DCGM timeline capture, metric-name audit.

## Topology
| role | GPU | endpoint |
|---|---|---|
| vLLM generator (${GEN_MODEL}) | 0 | :${GEN_PORT} |
| HF PRM in controller (${PRM_MODEL}) | 1 | in-process |
| vLLM PRM (optional, PRM_VLLM=${PRM_VLLM}) | 2 | :${PRM_PORT} |

## Parameters
- dataset: ${DATASET}
- batch_problems: ${BATCH_PROBLEMS}
- budget_time: ${BUDGET_TIME}
- base_seed: ${BASE_SEED} (per-request seeds derived)
- search_width: ${SEARCH_WIDTH} (Discover and Diversify)
- search_branching: ${SEARCH_BRANCHING} (Discover and Diversify)
- node_boundary: ${NODE_BOUNDARY} (step mode has a 200-token safety cap)
- prm_mode: ${PRM_MODE}
- prm_dispatch_mode: ${PRM_DISPATCH_MODE}
- max_problems: ${MAX_PROBLEMS}
- early_round_close_fraction: ${ROUND_CLOSE_FRACTION} (0 = original barrier)
- run_online_rule_smoke: ${RUN_ONLINE_RULE_SMOKE}
- online_target_candidates: ${TARGET_CANDIDATES:-8}
- online_rule2_deltas: ${RULE2_DELTAS:-0.1 0.5 1 2}
- run_early_close_ablation: ${RUN_EARLY_CLOSE_ABLATION}
- run_motivation_profile: ${RUN_MOTIVATION_PROFILE} (native full wait, pending-parent gate off, confidence stop)
- stream_children: ${STREAM_CHILDREN}
- pipelined: yes, max_concurrency=${PIPE_CONCURRENCY}
- gpu_memory_utilization (gen): ${GEN_GPU_MEM_UTIL}

## Files
- \`launcher.log\` -- this script's log
- \`vllm_gen.log\` / \`vllm_prm.log\` -- server stdout/stderr
- \`audit_metrics_gen.txt\` (+ \`_prm\`) -- live /metrics name resolution
- \`dcgm.log\` -- DCGM timeline (SM_ACTIVE, SM_OCC, TENSOR, DRAM, FB, W), epoch-prefixed
- \`vllm_monitor.csv\` -- legacy poller
- \`batched_trace_*.jsonl\`, \`batch_metrics_*.jsonl\` (with \`pipeline\` block),
  \`result_aggregated_*.jsonl\`, \`batched_run_summary_*.jsonl\` -- controller outputs
- \`config_snapshot.yaml\`, \`pip_freeze.txt\` -- reproducibility
- \`STATUS\` -- RUNNING / SUCCESS / FAILED written by this script

## Notes
(fill in observations after the run)
EOF
echo "RUNNING" > "${RUN_DIR}/STATUS"

cp "${PRM_CONFIG_PATH}" \
   "${RUN_DIR}/config_snapshot.yaml"

sed -i 's/backend: "math_shepherd"/backend: "math_shepherd_vllm"/' "${RUN_DIR}/config_snapshot.yaml"

python -m pip freeze > "${RUN_DIR}/pip_freeze.txt" 2>/dev/null || true

# ------------------------- CLEANUP TRAP ------------------------------------ #
PIDS=()
cleanup() {
    local status=$?
    log "cleaning up (exit=$status)..."
    for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
    sleep 2
    for pid in "${PIDS[@]:-}"; do kill -9 "$pid" 2>/dev/null || true; done
    if [[ "$(cat "${RUN_DIR}/STATUS")" == "RUNNING" ]]; then
        [[ $status -eq 0 ]] && echo "SUCCESS" > "${RUN_DIR}/STATUS" \
                            || echo "FAILED (exit=$status)" > "${RUN_DIR}/STATUS"
    fi
    log "run dir: ${RUN_DIR}  status: $(cat "${RUN_DIR}/STATUS")"
}
trap cleanup EXIT INT TERM

wait_healthy() {  # wait_healthy URL NAME TIMEOUT_S
    local url=$1 name=$2 timeout=${3:-600} t0=$SECONDS
    log "waiting for ${name} at ${url} ..."
    until curl -sf --noproxy '*' "${url}/health" > /dev/null 2>&1; do
        if (( SECONDS - t0 > timeout )); then
            log "FATAL: ${name} not healthy after ${timeout}s -- see logs"
            exit 1
        fi
        sleep 5
    done
    log "${name} healthy after $((SECONDS - t0))s"
}

# ------------------------- 3. GENERATOR SERVER ----------------------------- #
log "starting vLLM generator on GPU 0 :${GEN_PORT}"

CUDA_VISIBLE_DEVICES=0 \
apptainer exec --nv \
    --bind /lus/grand/projects/VeloC/atkia:/workspace \
    --bind "${CACHE_ROOT}:/cache" \
    --bind "${SHORT_TMP}:${SHORT_TMP}" \
    --env HF_HOME=/cache/hf \
    --env TRANSFORMERS_CACHE=/cache/hf \
    --env HUGGINGFACE_HUB_CACHE=/cache/hf \
    --env HF_HUB_CACHE=/cache/hf \
    --env TORCH_HOME=/cache/torch \
    --env TMPDIR="${SHORT_TMP}" \
    --env TMP="${SHORT_TMP}" \
    --env TEMP="${SHORT_TMP}" \
    --env VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT}" \
    --env TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}" \
    --env TRITON_CACHE_DIR="${TRITON_CACHE_DIR}" \
    --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
    --env HF_HUB_DISABLE_XET=1 \
    --env CC=/usr/bin/gcc \
    --env CXX=/usr/bin/g++ \
    --env CUDAHOSTCXX=/usr/bin/g++ \
    --env http_proxy="${http_proxy}" \
    --env https_proxy="${https_proxy}" \
    --env HTTP_PROXY="${HTTP_PROXY}" \
    --env HTTPS_PROXY="${HTTPS_PROXY}" \
    --env no_proxy="${no_proxy}" \
    --env NO_PROXY="${NO_PROXY}" \
    ${HF_TOKEN:+--env HF_TOKEN="${HF_TOKEN}"} \
    ${HF_TOKEN:+--env HUGGINGFACE_HUB_TOKEN="${HF_TOKEN}"} \
    "${VLLM_SIF}" \
    vllm serve "${GEN_MODEL}" \
        --host 127.0.0.1 \
        --port "${GEN_PORT}" \
        --download-dir /cache/hf \
        --gpu-memory-utilization "${GEN_GPU_MEM_UTIL}" \
        --enable-prefix-caching \
        --max-model-len 4096 \
        --max-num-seqs 512 \
	--max-num-batched-tokens 16384 \
        --no-enable-log-requests \
    > "${RUN_DIR}/vllm_gen.log" 2>&1 &

GEN_PID=$!
PIDS+=("${GEN_PID}")

# ------------------------- 4. VLLM PRM SERVER ------------------------------ #
if [[ "${PRM_VLLM}" == "1" ]]; then
    log "starting vLLM PRM on GPU 1 :${PRM_PORT}"

    CUDA_VISIBLE_DEVICES=1 \
    apptainer exec --nv \
        --bind /lus/grand/projects/VeloC/atkia:/workspace \
        --bind "${CACHE_ROOT}:/cache" \
        --bind "${SHORT_TMP}:${SHORT_TMP}" \
	--bind "${PROJECT_ROOT}:${PROJECT_ROOT}" \
	--env "PRM_NO_DETOKENIZE=${PRM_NO_DETOKENIZE:-0}" \
        --env HF_HOME=/cache/hf \
        --env TRANSFORMERS_CACHE=/cache/hf \
        --env HUGGINGFACE_HUB_CACHE=/cache/hf \
        --env HF_HUB_CACHE=/cache/hf \
        --env TORCH_HOME=/cache/torch \
        --env TMPDIR="${SHORT_TMP}" \
        --env TMP="${SHORT_TMP}" \
        --env TEMP="${SHORT_TMP}" \
        --env VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT}" \
        --env TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}" \
        --env TRITON_CACHE_DIR="${TRITON_CACHE_DIR}" \
        --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
        --env HF_HUB_DISABLE_XET=1 \
        --env CC=/usr/bin/gcc \
        --env CXX=/usr/bin/g++ \
        --env CUDAHOSTCXX=/usr/bin/g++ \
        --env http_proxy="${http_proxy}" \
        --env https_proxy="${https_proxy}" \
        --env HTTP_PROXY="${HTTP_PROXY}" \
        --env HTTPS_PROXY="${HTTPS_PROXY}" \
        --env no_proxy="${no_proxy}" \
        --env NO_PROXY="${NO_PROXY}" \
        ${HF_TOKEN:+--env HF_TOKEN="${HF_TOKEN}"} \
        ${HF_TOKEN:+--env HUGGINGFACE_HUB_TOKEN="${HF_TOKEN}"} \
        "${VLLM_SIF}" \
        python3 "${PROJECT_ROOT}/scripts/serve_prm_no_detok.py" \
	    --model "${PRM_MODEL}" \
            --host 127.0.0.1 \
            --port "${PRM_PORT}" \
            --download-dir /cache/hf \
            --gpu-memory-utilization 0.85 \
            --max-model-len 4096 \
            --max-num-seqs 256 \
	    --enable-prefix-caching \
	    --max-num-batched-tokens 16384 \
            --no-enable-log-requests \
        > "${RUN_DIR}/vllm_prm.log" 2>&1 &

    PRM_PID=$!
    PIDS+=("${PRM_PID}")

elif [[ "${HF_PRM_HTTP}" == "1" ]]; then

    log "starting HF HTTP PRM on GPU 2 :${PRM_PORT}"

    CUDA_VISIBLE_DEVICES=2 \
    python "${PROJECT_ROOT}/scripts/serve_hf_prm.py" \
        --config "${PRM_CONFIG_PATH}" \
        --host 127.0.0.1 \
        --port "${PRM_PORT}" \
        > "${RUN_DIR}/hf_prm_server.log" 2>&1 &

    PIDS+=($!)

    log "waiting for HF HTTP PRM..."

    until curl -sf \
        "http://127.0.0.1:${PRM_PORT}/health" \
        >/dev/null; do

        # Fail early if server died while loading.
        if ! kill -0 "${PIDS[-1]}" 2>/dev/null; then
            echo "[ERROR] HF PRM server died during startup"
            tail -100 "${RUN_DIR}/hf_prm_server.log"
            exit 1
        fi

        sleep 2
    done

    log "HF HTTP PRM healthy"

else

    log "using in-process HF PRM"    
fi

wait_healthy "http://127.0.0.1:${GEN_PORT}" "generator" 900
[[ "${PRM_VLLM}" == "1" ]] && wait_healthy "http://127.0.0.1:${PRM_PORT}" "prm-vllm" 900

# ------------------------- 5. METRIC-NAME AUDIT ---------------------------- #
log "auditing live metric names (V0 vs V1 resolution)"
python scripts/audit_metrics.py --url "http://127.0.0.1:${GEN_PORT}" --warm \
    > "${RUN_DIR}/audit_metrics_gen.txt" 2>&1 \
    || log "WARN: audit_metrics failed on generator (check its CLI args)"
if [[ "${PRM_VLLM}" == "1" ]]; then
    python scripts/audit_metrics.py --url "http://127.0.0.1:${PRM_PORT}" \
        > "${RUN_DIR}/audit_metrics_prm.txt" 2>&1 || true
fi

# ------------------------- 6. SAMPLERS ------------------------------------- #
log "starting DCGM sampler (GPUs 0-2, 200ms)"
./scripts/dcgm_sampler.sh "${RUN_DIR}/dcgm.log" 200 0,1,2 &
PIDS+=($!)

log "starting legacy vLLM monitor"
(
	cd "${RUN_DIR}"
	python "${PROJECT_ROOT}/scripts/monitor_vllm.py"
) > "${RUN_DIR}/vllm_monitor.log" 2>&1 &

MONITOR_PID=$!
PIDS+=("${MONITOR_PID}")
sleep 2

if [[ "${PRM_VLLM}" == "1" ]]; then
    log "starting PRM vLLM monitor"

    python "${PROJECT_ROOT}/scripts/monitor_vllm.py" \
        --url "http://127.0.0.1:${PRM_PORT}" \
        --output "${RUN_DIR}/vllm_monitor_prm.csv" \
        > "${RUN_DIR}/vllm_monitor_prm.log" 2>&1 &

    PIDS+=($!)
else
    log "HF PRM mode: skipping PRM vLLM monitor"
fi

# ------------------------- 7. CONTROLLER RUN ------------------------------- #

echo "[$(date +%T)] taking pre-controller vLLM metric snapshots"

snapshot_vllm_metrics "${GEN_PORT}" \
    "${RUN_DIR}/metrics_gen_before.prom"

if [[ "${PRM_VLLM}" == "1" ]]; then
    snapshot_vllm_metrics "${PRM_PORT}" \
        "${RUN_DIR}/metrics_prm_before.prom"
fi


log "starting controller (pipelined, HF PRM on physical GPU 1)"
export EXP_ROOT="${PROJECT_ROOT}"
export TOT_OUT_DIR="${RUN_DIR}"
export PRM_CONFIG="${PRM_CONFIG_PATH}"
export PRM_VLLM_URL="http://127.0.0.1:18001"
export MODEL_ID="${GEN_MODEL}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
STREAM_ARGS=()

if [[ "${STREAM_CHILDREN}" == "1" ]]; then
    STREAM_ARGS+=(--stream_children)
fi


if [[ "${PRM_VLLM}" == "1" || "${HF_PRM_HTTP}" == "1"  ]]; then
    # PRM is served separately by vLLM; controller itself needs no GPU.
    CONTROLLER_CUDA=""
else
    # HF PRM runs inside controller on physical GPU 1.
    CONTROLLER_CUDA="1"
fi


set +e
if [[ "${RUN_MOTIVATION_PROFILE}" == "1" ]]; then
    PROFILE_DRIVER=scripts/run_motivation_profile.py
    PROFILE_EXTRA=()
    PROFILE_DEFAULT_OUT="${RUN_DIR}/motivation"
    if [[ "${PROFILE_CHUNKED:-0}" == 1 ]]; then
        PROFILE_DRIVER=scripts/run_motivation_chunks.py
        PROFILE_DEFAULT_OUT="${PROJECT_ROOT}/runlogs/motivation_8b_relaxed_k20_v2"
        PROFILE_EXTRA=(--stop_score_margin "${STOP_SCORE_MARGIN:-0.02}"
            --profile_max_rounds "${PROFILE_MAX_ROUNDS:-100}"
            --problem_start "${PROFILE_PROBLEM_START:-0}" --problem_count "${PROFILE_PROBLEM_COUNT:-0}"
            --deadline_unix "$((PROFILE_LAUNCH_START_UNIX + ${PROFILE_SESSION_SECONDS:-3000}))")
    fi
    CUDA_VISIBLE_DEVICES="${CONTROLLER_CUDA}" python "${PROFILE_DRIVER}" \
        "${PROFILE_OUT_DIR:-${PROFILE_DEFAULT_OUT}}" \
        --model_id "${GEN_MODEL}" --vllm_url "http://127.0.0.1:${GEN_PORT}" \
        --prm_url "http://127.0.0.1:${PRM_PORT}" --dataset_path "${DATASET}" \
        --max_problems "${MAX_PROBLEMS}" --seed "${BASE_SEED}" \
        --stop_min_candidates "${STOP_MIN_CANDIDATES:-20}" \
        --shapes "${PROFILE_SHAPES:-4x4 4x8 8x4 8x8 8x16 16x8 16x16}" \
        "${PROFILE_EXTRA[@]}" \
        2>&1 | tee "${RUN_DIR}/controller.log"
    CTRL_EXIT=${PIPESTATUS[0]}
elif [[ "$RUN_ONLINE_RULE_SMOKE" == 1 ]]; then
    CUDA_VISIBLE_DEVICES="${CONTROLLER_CUDA}" \
    GEN_URL="http://127.0.0.1:${GEN_PORT}" PRM_URL="http://127.0.0.1:${PRM_PORT}" \
    GEN_MODEL="${GEN_MODEL}" DATASET="${DATASET}" MAX_PROBLEMS="${MAX_PROBLEMS}" \
    BASE_SEED="${BASE_SEED}" ONLINE_RULE_OUT="${RUN_DIR}/online_rules" \
        bash scripts/run_online_rule_smoke.sh 2>&1 | tee "${RUN_DIR}/controller.log"
    CTRL_EXIT=${PIPESTATUS[0]}
elif [[ "${RUN_EARLY_CLOSE_ABLATION}" == "1" ]]; then
    CUDA_VISIBLE_DEVICES="${CONTROLLER_CUDA}" \
    GEN_URL="http://127.0.0.1:${GEN_PORT}" PRM_URL="http://127.0.0.1:${PRM_PORT}" \
    DATASET="${DATASET}" MAX_PROBLEMS="${MAX_PROBLEMS}" BUDGET_TIME="${BUDGET_TIME}" \
    BASE_SEED="${BASE_SEED}" \
    bash scripts/run_early_close_ablation.sh "${RUN_DIR}/ablation" \
        2>&1 | tee "${RUN_DIR}/controller.log"
    CTRL_EXIT=${PIPESTATUS[0]}
else
CUDA_VISIBLE_DEVICES="${CONTROLLER_CUDA}" python scripts/run_tierA_batched.py \
    --model_id "${GEN_MODEL}" \
    --vllm_url "http://127.0.0.1:${GEN_PORT}" \
    --dataset_path "${DATASET}" \
    --max_problems "${MAX_PROBLEMS}" \
    --batch_problems "${BATCH_PROBLEMS}" \
    --budget_seconds "${BUDGET_TIME}" \
    --stopping_rule "${STOPPING_RULE:-legacy}" \
    --stop_min_candidates "${TARGET_CANDIDATES:-8}" \
    --pipelined \
    "${STREAM_ARGS[@]}" \
    --pipeline_max_concurrency "${PIPE_CONCURRENCY}" \
    --batch_width "${SEARCH_WIDTH}" \
    --discover_width "${SEARCH_WIDTH}" \
    --discover_branching "${SEARCH_BRANCHING}" \
    --diversify_width "${SEARCH_WIDTH}" \
    --diversify_branching "${SEARCH_BRANCHING}" \
    --seed "${BASE_SEED}" \
    --node_boundary "${NODE_BOUNDARY}" \
    --prm_mode "${PRM_MODE}" \
    --prm_dispatch_mode "${PRM_DISPATCH_MODE}" \
    --early_round_close_fraction "${ROUND_CLOSE_FRACTION}" \
    --node_tokens "${NODE_TOKENS}" \
    --prm_url http://127.0.0.1:18001 \
    2>&1 | tee "${RUN_DIR}/controller.log"
CTRL_EXIT=${PIPESTATUS[0]}
fi
set -e


echo "[$(date +%T)] taking post-controller vLLM metric snapshots"

snapshot_vllm_metrics "${GEN_PORT}" \
    "${RUN_DIR}/metrics_gen_after.prom"

if [[ "${PRM_VLLM}" == "1" ]]; then
    snapshot_vllm_metrics "${PRM_PORT}" \
        "${RUN_DIR}/metrics_prm_after.prom"
fi

# ------------------------- 8. WRAP UP -------------------------------------- #
if [[ ${CTRL_EXIT} -eq 0 ]]; then
    echo "SUCCESS" > "${RUN_DIR}/STATUS"
    # quick sanity summary appended to the manifest
    {
        echo ""
        echo "## Post-run summary ($(date +%H:%M:%S))"
        echo '```'
        echo "controller exit: 0"
        if [[ "${RUN_EARLY_CLOSE_ABLATION}" == "1" ]]; then
            echo "ablation comparison: ${RUN_DIR}/ablation/comparison.csv"
        fi
        for f in "${RUN_DIR}"/batch_metrics_*.jsonl; do
            [[ -e "$f" ]] || continue
            echo "rounds logged: $(wc -l < "$f")"
            python - "$f" <<'PYEOF'
import json, sys
tail_s, busy_s, walls, qmax = 0.0, 0.0, [], 0
with open(sys.argv[1]) as fh:
    for line in fh:
        r = json.loads(line)
        p = r.get("pipeline")
        if not p: continue
        busy_s += p.get("prm_busy_s") or 0.0
        tail_s += p.get("prm_tail_s") or 0.0
        walls.append(p.get("round_wall_s") or 0.0)
        qmax = max(qmax, p.get("queue_depth_max") or 0)
tot = sum(walls)
if tot:
    print(f"pipelined rounds: {len(walls)} | total wall {tot:.1f}s")
    print(f"PRM busy {busy_s:.1f}s ({100*busy_s/tot:.1f}% serialized-equiv) "
          f"| PRM tail on critical path {tail_s:.1f}s ({100*tail_s/tot:.1f}%)")
    print(f"max sampled mixed-event queue depth: {qmax} "
          "(not a GPU saturation measurement)")
else:
    print("no pipeline blocks found -- pipelined path did not engage?")
PYEOF
        done
        echo '```'
    } >> "${RUN_DIR}/RUN.md"
elif [[ ${CTRL_EXIT} -eq 75 && "${RUN_MOTIVATION_PROFILE}" == 1 && "${PROFILE_CHUNKED:-0}" == 1 ]]; then
    echo "PAUSED (resume saved checkpoints in the next allocation)" > "${RUN_DIR}/STATUS"
else
    echo "FAILED (controller exit=${CTRL_EXIT})" > "${RUN_DIR}/STATUS"
fi

log "done. everything in: ${RUN_DIR}"
exit "${CTRL_EXIT}"

# PRM_IMMEDIATE_PATCH_VERSION = 1
