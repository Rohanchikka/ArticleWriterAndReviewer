#!/usr/bin/env bash

set -e

# Resolve project root (directory containing this script)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LOG_DIR="$PROJECT_ROOT/logs"
PID_DIR="$PROJECT_ROOT/.pids"

mkdir -p "$LOG_DIR" "$PID_DIR"

echo "=========================================="
echo " Starting Nova + Brown MCP Infrastructure"
echo "=========================================="

# Start a service in the background
start_service() {
    local NAME="$1"
    local DIR="$2"
    local PORT="$3"
    shift 3

    local PID_FILE="$PID_DIR/$NAME.pid"
    local LOG_FILE="$LOG_DIR/$NAME.log"

    # Avoid duplicate processes
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "[SKIP] $NAME is already running (PID: $(cat "$PID_FILE"))"
        return
    fi

    echo "[START] $NAME on port $PORT"

    (
        cd "$DIR"

        nohup env -u https_proxy -u HTTPS_PROXY "$@" \
            > "$LOG_FILE" 2>&1 &

        echo $! > "$PID_FILE"
    )

    sleep 3

    if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "[OK] $NAME started (PID: $(cat "$PID_FILE"))"
    else
        echo "[ERROR] $NAME failed to start. Check $LOG_FILE"
    fi
}

# 1. Nova Research MCP Server
start_service \
    "nova" \
    "$PROJECT_ROOT/nova-research-agent/mcp_server" \
    8001 \
    uv run python -m src.server --transport streamable-http --port 8001

# 2. Brown Writing MCP Server
start_service \
    "brown" \
    "$PROJECT_ROOT/brown-writing-agent" \
    8002 \
    env PYTHONPATH=./src uv run python -m brown.mcp.server --transport streamable-http --port 8002

# 3. Composed Nova + Brown MCP Server
start_service \
    "composed" \
    "$PROJECT_ROOT/nova-brown-integration/mcp_server" \
    8003 \
    uv run python -m src.main --transport streamable-http --port 8003

echo ""
echo "=========================================="
echo " All startup commands executed"
echo "=========================================="

echo ""
echo "Server endpoints:"
echo "Nova     : http://localhost:8001/mcp"
echo "Brown    : http://localhost:8002/mcp"
echo "Composed : http://localhost:8003/mcp"

echo ""
echo "Logs: $LOG_DIR/"
echo "PIDs: $PID_DIR/"

echo ""
echo "Check running ports:"
ss -ltn | grep -E ':8001|:8002|:8003' || true

echo ""
echo "Start your MCP client manually when ready."
