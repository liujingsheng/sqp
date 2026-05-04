# 🚀 stock-quant-predict 部署指南

## 系统要求
- macOS / Linux
- Python 3.8+
- PyTorch 2.0+ (MPS/CUDA自动检测)

## 快速启动

```bash
# 1. 进入项目目录
cd ~/.openclaw/workspace/skills/stock-quant-predict

# 2. 启动API + Web面板
python3 api/server.py

# 3. 打开浏览器
open http://127.0.0.1:18099
```

## 日常操作

### 开盘前 (9:00)
```bash
# 自动执行（已配置LaunchAgent）
python3 run_morning_report.py
```

### 收盘后 (15:30)
```bash
python3 run_closing_report.py
```

### 复盘 (18:00)
```bash
python3 run_review_report.py
```

### 手动预测
```bash
python3 cli.py predict --symbol 301308.SZ
```

### 增量训练（收盘后）
```bash
python3 -c "from core.risk_manager import AutoRetrain; AutoRetrain().batch_retrain()"
```

## API端点

| 端点 | 说明 |
|:-----|:-----|
| `/` | Web仪表盘 |
| `/api/status` | 系统状态 |
| `/api/predict` | 预测 |
| `/api/portfolio` | 持仓 |
| `/api/trade` | 交易 |
| `/api/industry-rotation` | 行业轮动 |
| `/api/north-bound` | 北向资金 |
| `/api/market-global` | 全球市场 |
| `/api/risk/check-trade` | 风控检查 |
| `/api/monitor/health` | 健康检查 |

## 系统架构

```
stock-quant-predict/
├── api/          # FastAPI服务
│   ├── server.py # 主服务器
│   └── database.py # 数据库
├── core/         # 核心引擎
│   ├── risk_manager.py # 风控+增量训练
│   └── notifier.py # 通知+监控
├── web/          # Web面板
│   └── index.html # SPA前端
├── src/          # 预测引擎 (原有)
├── models/       # 136个已训练模型
├── data/         # 数据缓存 + 数据库
├── SKILL.md      # OpenClaw集成
├── cli.py        # 命令行接口
└── setup_cron.py # 定时任务安装
```

## 恢复指南

```bash
# 从备份恢复
cd ~/.openclaw/workspace/skills/stock-quant-predict
tar xzf /tmp/stock-quant-backup.tar.gz
```
