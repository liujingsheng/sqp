#!/bin/bash
# ngrok 保活脚本
# 5分钟检查一次，断了自动重连

while true; do
    if ! curl -s http://127.0.0.1:4040/api/tunnels > /dev/null 2>&1; then
        echo "[$(date)] ngrok断了，重启..."
        kill $(ps aux | grep ngrok3 | grep -v grep | awk '{print $2}') 2>/dev/null
        nohup ngrok3 http 18099 > /tmp/ngrok3.log 2>&1 &
        sleep 3
    fi
    sleep 300
done
