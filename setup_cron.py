#!/usr/bin/env python3
"""
定时任务安装器 - 创建自动预测 + 报告推送
"""

import os
import sys
from pathlib import Path

SKILL_DIR = Path(__file__).parent.absolute()


def install_launchd():
    """安装 macOS LaunchAgent 定时任务"""
    plist_dir = Path.home() / 'Library' / 'LaunchAgents'
    plist_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        {
            'name': 'ai.stock-quant-morning',
            'time': '09:00',
            'script': 'run_morning_report.py',
            'desc': '开盘预测 (9:00)'
        },
        {
            'name': 'ai.stock-quant-closing',
            'time': '15:30',
            'script': 'run_closing_report.py',
            'desc': '收盘报告 (15:30)'
        },
        {
            'name': 'ai.stock-quant-review',
            'time': '18:00',
            'script': 'run_review_report.py',
            'desc': '复盘报告 (18:00)'
        },
    ]

    print("📋 定时任务安装清单：")
    for task in tasks:
        plist_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{task['name']}</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/bin/python3</string>
        <string>{SKILL_DIR / task['script']}</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>{int(task['time'].split(':')[0])}</integer>
        <key>Minute</key>
        <integer>{int(task['time'].split(':')[1])}</integer>
    </dict>
    <key>WorkingDirectory</key>
    <string>{SKILL_DIR}</string>
    <key>StandardOutPath</key>
    <string>{SKILL_DIR}/logs/cron_{task["name"]}.log</string>
    <key>StandardErrorPath</key>
    <string>{SKILL_DIR}/logs/cron_{task["name"]}_error.log</string>
    <key>RunAtLoad</key>
    <false/>
    <key>KeepAlive</key>
    <false/>
</dict>
</plist>'''

        plist_path = plist_dir / f'{task["name"]}.plist'
        with open(plist_path, 'w') as f:
            f.write(plist_content)
        os.chmod(plist_path, 0o644)

        # Load
        os.system(f'launchctl load {plist_path} 2>/dev/null')
        print(f"  ✅ {task['desc']} → {plist_path}")

    print("\n🎯 定时任务已安装！")


def install_wechat_push():
    """配置微信推送（通过openclaw-weixin）"""
    config = '''# 微信推送配置
WECHAT_ENABLED: true
WECHAT_MODE: openclaw-weixin
WECHAT_RECIPIENT: auto
REPORT_FORMAT: markdown
SCHEDULE:
  - time: "09:00"
    task: morning_report
    title: "📈 早安！今日开盘预测"
  - time: "15:30"
    task: closing_report
    title: "📊 收盘快报"
  - time: "18:00"
    task: review_report
    title: "📋 今日复盘"
'''
    config_path = SKILL_DIR / 'wechat_push_config.yaml'
    with open(config_path, 'w') as f:
        f.write(config)
    print(f"✅ 微信推送配置: {config_path}")


if __name__ == '__main__':
    # 创建日志目录
    (SKILL_DIR / 'logs').mkdir(exist_ok=True)

    print("🦐 stock-quant-predict 定时任务安装\n")
    install_launchd()
    print()
    install_wechat_push()
    print("\n使用 launchctl list 查看状态")
    print("使用 launchctl unload ~/Library/LaunchAgents/ai.stock-quant-*.plist 卸载")
