---
name: stock-quant-predict
version: 2.0.0
description: 基于深度学习的股票量化预测系统 - 支持预测/回测/持仓管理/行业轮动分析
---

# 🦐 股票量化预测 v2.0

基于 PyTorch 的四塔融合（LSTM+因子+舆情+Transformer）股票量化预测系统，128只A股模型已训练。

---

## 🤖 OpenClaw 命令

直接说以下自然语言即可调用：

| 你说 | 我做 |
|:----|:-----|
| "预测江波龙" | 预测301308.SZ，返回5天价格 |
| "预测联芸科技" | 预测688449.SH |
| "今天哪个板块最强" | 行业轮动排名TOP5 |
| "北向资金怎么样" | 北向资金流向 |
| "回测茅台" | 回测贵州茅台 |
| "我的持仓" | 查看模拟持仓 |
| "买入100股江波龙" | 模拟买入 |
| "卖出50股联芸" | 模拟卖出 |
| "开盘报" | 生成开盘报告 |
| "收盘报" | 生成收盘报告 |
| "系统状态" | 系统运行状态 |

## 🚀 API 服务 (Phase 1)

```bash
# 启动
cd stock-quant-predict && python3 api/server.py

# API文档
open http://127.0.0.1:18099/docs

# 预测示例
curl -X POST http://127.0.0.1:18099/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"301308.SZ"}'

# 行业轮动
curl http://127.0.0.1:18099/api/industry-rotation

# 北向资金
curl http://127.0.0.1:18099/api/north-bound
```

## API 端点一览

| 端点 | 方法 | 说明 |
|:-----|:----|:-----|
| `/api/stocks` | GET | 股票列表 |
| `/api/predict/{symbol}` | GET | 预测单股 |
| `/api/predict` | POST | 预测（JSON体） |
| `/api/portfolio` | GET | 持仓信息 |
| `/api/trade` | POST | 模拟交易 |
| `/api/industry-rotation` | GET | 行业轮动 |
| `/api/north-bound` | GET | 北向资金 |
| `/api/market-global` | GET | 全球市场 |
| `/api/predictions/history` | GET | 预测历史 |
| `/api/status` | GET | 系统状态 |

## CLI 使用

```bash
# 预测
python3 cli.py predict --symbol 301308.SZ

# 训练
python3 cli.py train --symbol 301308.SZ --epochs 80

# 回测
python3 cli.py backtest --symbol 301308.SZ --days 180

# 批量训练
python3 batch_train.py

# 定时任务安装
python3 setup_cron.py
```

## 系统架构

```
四塔融合（LSTM + Factor50 + Sentiment + Transformer）
        + 行业轮动 + 北向资金 + 全球市场联动
        + FastAPI服务 + SQLite数据库
```

## 数据

- `models/` - 136个已训练模型
- `data/quant.db` - 预测/持仓/交易数据库
- `stock_pool.json` - 128只A股股票池

## 环境要求

- Python 3.8+ / PyTorch 2.0+ / akshare
- FastAPI + uvicorn（API服务）
