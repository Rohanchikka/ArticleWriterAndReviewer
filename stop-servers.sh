#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Stopping Nova, Brown and Composed MCP servers..."

# Stop processes listening on the three server ports
for PORT in 8001 8002 8003; do
    PID=$(sudo lsof -tiTCP:"$PORT" -sTCP:LISTEN)

    if [[ -n "$PID" ]]; then
        echo "Stopping service on port $PORT (PID: $PID)"
        sudo kill "$PID"
    else
        echo "Nothing running on port $PORT"
    fi
done

# Give processes time to shut down
sleep 3

# Verify
echo ""
echo "Checking server ports..."

for PORT in 8001 8002 8003; do
    if sudo ss -ltnp | grep -q ":$PORT "; then
        echo "[RUNNING] Port $PORT"
    else
        echo "[STOPPED] Port $PORT"
    fi
done

echo ""
echo "Server shutdown check complete."
