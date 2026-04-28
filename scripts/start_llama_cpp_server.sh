#!/usr/bin/env bash
# start_llama_cpp_server.sh — Start llama-server (llama.cpp built-in HTTP server)
#
# Usage:
#   ./scripts/start_llama_cpp_server.sh --model /path/to/model.gguf [options]
#
# Options:
#   -m | --model       Path to GGUF model file           (required)
#   -H | --host        Bind host                         (default: 127.0.0.1)
#   -p | --port        Bind port                         (default: 8080)
#   -c | --ctx-size    Context window size in tokens     (default: 4096)
#   -ngl|--n-gpu-layers  GPU layers to offload           (default: 0)
#   -t | --threads     CPU threads (0 = auto)            (default: 0)
#   -np| --parallel    Parallel request slots            (default: 1)
#   --alias            Model alias shown in /v1/models   (default: filename)
#   --server-bin       Path to llama-server binary       (default: auto-detect)

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
MODEL_PATH=""
HOST="127.0.0.1"
PORT="8080"
CTX_SIZE="4096"
N_GPU_LAYERS="0"
THREADS="0"
PARALLEL="1"
ALIAS=""
SERVER_BIN=""

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--model)         MODEL_PATH="$2";    shift 2 ;;
    -H|--host)          HOST="$2";          shift 2 ;;
    -p|--port)          PORT="$2";          shift 2 ;;
    -c|--ctx-size)      CTX_SIZE="$2";      shift 2 ;;
    -ngl|--n-gpu-layers) N_GPU_LAYERS="$2"; shift 2 ;;
    -t|--threads)       THREADS="$2";       shift 2 ;;
    -np|--parallel)     PARALLEL="$2";      shift 2 ;;
    --alias)            ALIAS="$2";         shift 2 ;;
    --server-bin)       SERVER_BIN="$2";    shift 2 ;;
    -h|--help)
      sed -n '3,20p' "$0"   # print the usage block at the top of this file
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
if [[ -z "$MODEL_PATH" ]]; then
  echo "Error: --model is required." >&2
  exit 1
fi

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Error: model file not found: $MODEL_PATH" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Locate llama-server binary
# ---------------------------------------------------------------------------
if [[ -z "$SERVER_BIN" ]]; then
  # Search common locations: PATH, repo build dirs
  for candidate in \
      "llama-server" \
      "./llama-server" \
      "./build/bin/llama-server" \
      "./llama.cpp/build/bin/llama-server" \
      "/usr/local/bin/llama-server"; do
    if command -v "$candidate" &>/dev/null 2>&1 || [[ -x "$candidate" ]]; then
      SERVER_BIN="$candidate"
      break
    fi
  done
fi

if [[ -z "$SERVER_BIN" ]]; then
  echo "Error: llama-server binary not found." >&2
  echo "  Download a release from https://github.com/ggml-org/llama.cpp/releases" >&2
  echo "  or build from source, then pass --server-bin /path/to/llama-server" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Derive alias from filename if not provided
# ---------------------------------------------------------------------------
if [[ -z "$ALIAS" ]]; then
  ALIAS="$(basename "$MODEL_PATH" .gguf)"
fi

# ---------------------------------------------------------------------------
# Build command
# ---------------------------------------------------------------------------
CMD=(
  "$SERVER_BIN"
  --model        "$MODEL_PATH"
  --host         "$HOST"
  --port         "$PORT"
  --ctx-size     "$CTX_SIZE"
  --n-gpu-layers "$N_GPU_LAYERS"
  --parallel     "$PARALLEL"
  --alias        "$ALIAS"
)

if [[ "$THREADS" -gt 0 ]]; then
  CMD+=(--threads "$THREADS")
fi

# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------
echo "Starting llama-server..."
echo "  Binary     : $SERVER_BIN"
echo "  Model      : $MODEL_PATH"
echo "  Alias      : $ALIAS"
echo "  Address    : http://${HOST}:${PORT}"
echo "  Context    : ${CTX_SIZE} tokens"
echo "  GPU layers : ${N_GPU_LAYERS}"
echo "  Parallel   : ${PARALLEL} slot(s)"
echo ""
echo "OpenAI-compatible endpoints:"
echo "  http://${HOST}:${PORT}/v1/models"
echo "  http://${HOST}:${PORT}/v1/chat/completions"
echo "  http://${HOST}:${PORT}/v1/completions"
echo ""

exec "${CMD[@]}"
