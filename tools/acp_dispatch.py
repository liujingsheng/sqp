#!/usr/bin/env python3
"""
OpenCode ACP 对话调度器
用于向OpenCode ACP发送任务并等待完成
"""
import subprocess
import json
import sys
import time
import os

WORKDIR = "/Users/liujingsheng/.openclaw/workspace/skills/sqp"

def send_acp(commands):
    """通过管道发送ACP命令并获取响应"""
    input_text = "\n".join(json.dumps(cmd) for cmd in commands) + "\n"
    
    proc = subprocess.Popen(
        ["opencode", "acp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        cwd=WORKDIR,
        text=True
    )
    
    try:
        out, _ = proc.communicate(input=input_text, timeout=300)
        return out.strip().split("\n")
    except subprocess.TimeoutExpired:
        proc.kill()
        return []
    except Exception as e:
        return [json.dumps({"error": str(e)})]

def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "status"
    
    if task == "status":
        print("ACP dispatcher ready")
        return
    
    prompt_text = sys.argv[2] if len(sys.argv) > 2 else ""
    
    commands = [
        {
            "jsonrpc": "2.0", "id": 0, "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}, "terminal": True},
                "clientInfo": {"name": "clawdbot", "title": "Clawdbot", "version": "1.0.0"}
            }
        },
        {
            "jsonrpc": "2.0", "id": 1, "method": "session/new",
            "params": {"cwd": WORKDIR, "mcpServers": []}
        },
        {
            "jsonrpc": "2.0", "id": 2, "method": "session/set_config_option",
            "params": {"sessionId": "PLACEHOLDER", "configId": "model", "value": "tencent-tokenhub/hy3-preview"}
        },
        {
            "jsonrpc": "2.0", "id": 3, "method": "session/prompt",
            "params": {"sessionId": "PLACEHOLDER", "prompt": [{"type": "text", "text": prompt_text}]}
        }
    ]
    
    lines = send_acp(commands)
    for line in lines:
        try:
            resp = json.loads(line)
            if "result" in resp and "sessionId" in resp["result"]:
                sid = resp["result"]["sessionId"]
                print(f"SESSION_ID={sid}")
            if "error" in resp:
                print(f"ERROR: {resp['error']}")
            if "result" in resp and "stopReason" in resp["result"]:
                print(f"STOP: {resp['result']['stopReason']}")
            # Print updates
            if "method" in resp and resp["method"] == "session/update":
                update = resp.get("params", {}).get("update", {})
                if "content" in update:
                    for piece in update.get("content", []):
                        if piece.get("type") == "text":
                            print(piece.get("text", ""), end="", flush=True)
        except json.JSONDecodeError:
            pass
    
    print("\n[DONE]")

if __name__ == "__main__":
    main()
