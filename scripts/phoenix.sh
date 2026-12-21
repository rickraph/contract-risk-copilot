#!/usr/bin/env bash
# Start Arize Phoenix (LLM tracing UI) at http://127.0.0.1:6006
# Then run the API with: PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/phoenix
PHOENIX_WORKING_DIR=logs/phoenix exec tools/phoenix-venv/bin/phoenix serve
