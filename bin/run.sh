#!/usr/bin/env bash

set -euo pipefail
set -m

# Run the COS487 Search Party project in one of two modes.
#
# Usage:
#   bash bin/run.sh --prod            Start the search interface
#   bash bin/run.sh --eval            Run the retrieval evaluation pipeline
#   bash bin/run.sh --llm             Run the Part 3 LLM retrieval pipeline (GPU server)
#
# --prod starts the FastAPI backend on port 8000 and the Vite/React frontend on
# port 5173. The frontend proxies /search to the backend.
#
# --eval runs the query sets in apps/evaluation/config.yaml. Each set writes
# TREC runs under data/runs/. Sets with score: true are also measured against
# qrels, and those summaries land under data/evaluation/. Extra arguments are
# passed through to the evaluation script, so an alternate config can be used:
#
#   bash bin/run.sh --eval path/to/other-config.yaml
#
# Prerequisites:
#   - Run the repository's install script first. It creates the Conda
#     environment, preprocesses the corpus, and builds the retrieval indexes:
#       - bash bin/install.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

ENV_NAME="cos487_env"

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"

cd "$REPO_ROOT"

usage() {
    cat <<'EOF'
Usage: bash bin/run.sh (--prod | --eval | --llm) [extra arguments]

  --prod        Start the production app: FastAPI backend and Vite frontend.
  --eval        Run the evaluation pipeline from apps/evaluation/config.yaml.
                Extra arguments are forwarded to apps.evaluation.evaluate,
                such as the path to an alternate config file.
  --llm         Run the Part 3 LLM retrieval pipeline (apps/llm/pipeline.py)
                with the active Python environment (the GPU server's venv).
                Extra arguments are stage names or --dry-run, for example:
                  bash bin/run.sh --llm candidates rerank
                See apps/llm/README.md for the stage list.
  -h, --help    Show this message.
EOF
}

# Parse the mode, which is required and must come first.
if [[ $# -eq 0 ]]; then
    echo "Error: a mode is required." >&2
    echo >&2
    usage >&2
    exit 1
fi

MODE="$1"
shift

# Part 3 runs on the GPU server in a virtual environment (see apps/llm/README.md), not in the
# Conda environment that --prod and --eval use, so it is handled before the Conda checks.
if [[ "$MODE" == "--llm" ]]; then
    PYTHON="${PYTHON:-python3}"
    "$PYTHON" -c "import torch, transformers, sentence_transformers, ranx" >/dev/null 2>&1 || {
        echo "Error: Part 3 dependencies are not installed."
        echo "Run: python -m pip install -r apps/llm/requirements.txt (see apps/llm/README.md)"
        exit 1
    }
    exec "$PYTHON" -m apps.llm.pipeline "$@"
fi

case "$MODE" in
    --prod|--eval)
        ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        echo "Error: unknown mode '$MODE'." >&2
        echo >&2
        usage >&2
        exit 1
        ;;
esac

# Find Conda and check the project's environment.
CONDA_EXE=""

if command -v conda >/dev/null 2>&1; then
    if type -P conda >/dev/null 2>&1; then
        CONDA_EXE="$(type -P conda)"
    fi
fi

if [[ -z "$CONDA_EXE" ]]; then
    for candidate in \
        "$HOME/miniconda3/bin/conda" \
        "$HOME/anaconda3/bin/conda" \
        "/opt/miniconda3/bin/conda" \
        "/opt/anaconda3/bin/conda"
    do
        if [[ -x "$candidate" ]] && "$candidate" --version >/dev/null 2>&1; then
            CONDA_EXE="$candidate"
            break
        fi
    done
fi

if [[ -z "$CONDA_EXE" ]]; then
    echo "Error: Conda was not found. Run the install script first."
    exit 1
fi

if ! "$CONDA_EXE" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Error: Conda environment '$ENV_NAME' was not found."
    echo "Run the install script first."
    exit 1
fi

echo "Using Conda environment '$ENV_NAME'..."

"$CONDA_EXE" run -n "$ENV_NAME" python --version >/dev/null 2>&1 || {
    echo "Error: Python was not found on PATH."
    exit 1
}

cleanup() {
    status=$?
    echo
    echo "Stopping application..."

    # Stop backend process and any children it spawned
    if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
    # Stop frontend process and any children it spawned
    if [[ -n "${FRONTEND_PID:-}" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        kill "$FRONTEND_PID" 2>/dev/null || true
    fi

    # Give processes a moment to exit cleanly
    sleep 1

    # Force anything still running
    if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        kill -TERM "-$BACKEND_PID" 2>/dev/null || true
    fi
    if [[ -n "${FRONTEND_PID:-}" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        kill -9 "$FRONTEND_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    exit "$status"
}

run_prod() {
    command -v npm >/dev/null 2>&1 || {
        echo "Error: npm was not found on PATH."
        exit 1
    }

    # Verify that dependencies have been installed.
    "$CONDA_EXE" run -n "$ENV_NAME" python -c "import fastapi, uvicorn" >/dev/null 2>&1 || {
        echo "Error: Python dependencies are not installed."
        echo "Run: python -m pip install -r requirements.txt"
        exit 1
    }

    if [[ ! -d "apps/prod/frontend/node_modules" ]]; then
        echo "Error: Frontend dependencies are not installed."
        echo "Run: (cd apps/prod/frontend && npm install)"
        exit 1
    fi

    # Only the production app leaves background services to clean up.
    trap cleanup INT TERM EXIT

    echo "Repository: $REPO_ROOT"
    echo "Backend:    http://${BACKEND_HOST}:${BACKEND_PORT}"
    echo "Frontend:   http://${FRONTEND_HOST}:${FRONTEND_PORT}"
    echo

    echo "Starting backend..."
    "$CONDA_EXE" run -n "$ENV_NAME" uvicorn apps.prod.backend.main:app --reload --port "$BACKEND_PORT" &
    BACKEND_PID=$!

    echo "Starting frontend..."
    (
        cd "$REPO_ROOT/apps/prod/frontend"
        "$CONDA_EXE" run -n "$ENV_NAME" npm run dev
    ) &
    FRONTEND_PID=$!
    echo
    echo "Application is running."
    echo "Open: http://${FRONTEND_HOST}:${FRONTEND_PORT}"
    echo "Press Ctrl+C to stop both services."
    echo

    # Keep this script alive while either service is running.
    while true; do
        if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
            echo "Error: Backend process exited."
            exit 1
        fi
        if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
            echo "Error: Frontend process exited."
            exit 1
        fi
        sleep 1
    done
}

run_eval() {
    # Verify that dependencies have been installed.
    "$CONDA_EXE" run -n "$ENV_NAME" python -c "import ranx, yaml" >/dev/null 2>&1 || {
        echo "Error: Evaluation dependencies are not installed."
        echo "Run: python -m pip install -r requirements.txt"
        exit 1
    }

    if [[ ! -d "data/qrels" ]]; then
        echo "Error: No relevance judgments found at data/qrels/."
        echo "Download the course data files first (see the README)."
        exit 1
    fi

    echo "Repository: $REPO_ROOT"
    echo "Settings:   apps/evaluation/config.yaml"
    echo

    echo "Running evaluation..."
    echo

    # --no-capture-output so retrieval progress appears as it happens.
    "$CONDA_EXE" run --no-capture-output -n "$ENV_NAME" \
        python -m apps.evaluation.evaluate "$@"
}

case "$MODE" in
    --prod)
        run_prod
        ;;
    --eval)
        run_eval "$@"
        ;;
esac
