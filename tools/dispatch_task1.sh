#!/bin/bash
# OpenCode ACP dispatch for programmer A (Task 1: News/Sentiment)
# This script sends a task to OpenCode ACP via pipe

WORKDIR="/Users/liujingsheng/.openclaw/workspace/skills/sqp"
TASK_FILE="$WORKDIR/memory/task1_news_sentiment_refresh.md"
LOG_FILE="/tmp/opencode_task1_$(date +%Y%m%d_%H%M).log"

# Read the task content
TASK_CONTENT=$(cat "$TASK_FILE")

# Escape for JSON
escape_json() {
    python3 -c "import json,sys; print(json.dumps(sys.stdin.read()))" <<< "$1"
}

TASK_JSON=$(escape_json "$TASK_CONTENT")

# Build ACP commands with proper sessionId handling
{
    # initialize
    echo '{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1,"clientCapabilities":{"fs":{"readTextFile":true,"writeTextFile":true},"terminal":true},"clientInfo":{"name":"clawdbot","title":"Clawdbot","version":"1.0.0"}}}'
    # session/new - we'll parse the sessionId from the response
    echo '{"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd":"'"$WORKDIR"'","mcpServers":[]}}'
} | opencode acp 2>/dev/null | {
    session_id=""
    while IFS= read -r line; do
        echo "$line" | tee -a "$LOG_FILE"
        # Extract sessionId from the session/new response
        if [[ "$line" == *'"sessionId"'* ]]; then
            session_id=$(echo "$line" | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print(d['result']['sessionId'])" 2>/dev/null)
            if [ -n "$session_id" ]; then
                echo "GOT SESSION: $session_id" | tee -a "$LOG_FILE"
                
                # Switch model to flash
                echo '{"jsonrpc":"2.0","id":2,"method":"session/set_config_option","params":{"sessionId":"'"$session_id"'","configId":"model","value":"deepseek/deepseek-v4-flash"}}'
                
                # Send the task prompt
                cat <<ACPEOF
{"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":"$session_id","prompt":[{"type":"text","text":$TASK_JSON}]}}
ACPEOF
                # Wait for response
                while IFS= read -r resp_line; do
                    echo "$resp_line" | tee -a "$LOG_FILE"
                    # Check for stopReason
                    if [[ "$resp_line" == *'"stopReason"'* ]]; then
                        break
                    fi
                done
                break
            fi
        fi
    done
}

echo "[Task 1 dispatch complete]" | tee -a "$LOG_FILE"
