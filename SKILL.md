---
name: sqp
version: 4.0.0
description: 基于深度学习的多Agent辩论股票量化预测系统 — P4 全面增强(Huber回归+联合训练+门控融合+基本面+情绪增强)
---

# SQP 股票量化预测系统

## 用户请求 → 执行命令

当用户提出以下请求时，直接执行对应命令（`cd` 到本 skill 目录后执行）：

### 预测类

| 用户说 | 执行 |
|--------|------|
| "预测XX股票"、"帮我看XX" | `python3 run.py predict <symbol>` （LLM辩论，约90s） |
| "看每个塔的原始输出" | 用 `StockPredictor(python3 -c "...")` 跑裸模型，打印每个塔的信号值 |
| "查XX新闻" | `python3 run.py news <symbol>` |

### 回测类

| 用户说 | 执行 |
|--------|------|
| "跑回测"、"回测一下" | `python3 run.py backtest` （20只核心股，多Agent规则回测） |
| "回测XX股票" | `python3 backtest_v3.py <symbol>` （四塔模型，无LLM，快） |
| "全量回测"、"128只全跑" | `python3 batch_backtest.py` |
| "分批回测" | `python3 run_batch_1_7.py` + `python3 run_batch_8_13.py`（ACP并行） |

### 训练类

| 用户说 | 执行 |
|--------|------|
| "重新训练所有模型" | `python3 retrain_all.py --quick` （全量127只，13分钟） |
| "完整重训核心股" | `python3 retrain_all.py` （20只，80+50epoch） |
| "重训因子模型" | `python3 tools/retrain_factor_models.py --force` （XGBoost） |
| "重训单只" | `python3 retrain_all.py --quick --codes 301308` |

### 数据类

| 用户说 | 执行 |
|--------|------|
| "清理数据缓存" | `python3 -c "from data_loader import DataLoader; DataLoader().cleanup_old_cache()"` |
| "刷新某股票数据" | `DataLoader().load_price_data(symbol, force_refresh=True)` |

数据默认 360 日 K 线。`DataLoader.incremental_update()` 自动增量拉取：首次全量，之后只拉最新几天合并去重。缓存路径 `data/canonical/{CODE}.pkl`。

### 系统类

| 用户说 | 执行 |
|--------|------|
| "系统状态"、"有多少模型" | `python3 run.py status` |
| "测试P4"、"验证模型" | `python3 test_p4_improvements.py` |

## 修改代码指南

当用户要求修改模型或策略时，按以下映射定位文件：

| 改什么 | 改哪个文件 |
|--------|-----------|
| 融合权重、信号阈值、止损止盈 | `config.yaml` |
| LSTM 模型结构/训练 | `src/sequence_tower.py` |
| 因子策略/XGBoost | `src/factor_tower.py` |
| Transformer 模型 | `src/transformer_tower_pytorch.py` |
| 新闻情绪分析 | `src/llm_sentiment_tower.py` |
| 融合逻辑/门控 | `src/fusion_model.py` |
| 回测引擎/交易成本 | `src/backtest_engine.py` |
| 进场时机优化 | `src/entry_optimizer.py` |
| 置信度校准 | `src/accuracy_enhancer.py` |
| 仓位管理/止损 | `src/position_sizer.py` |
| 数据加载/缓存 | `src/data_loader.py` |
| 多Agent辩论逻辑 | `src/debate_predictor.py` |
| Agent角色定义 | `agents/` 目录下各 `.md` 文件 |
| 股票池 | `stock_pool.json` |

## Python API 速查

```python
from predictor import StockPredictor
p = StockPredictor(verbose=True)
result = p.predict('301308.SZ', use_multi_agent=False)  # 裸模型，秒级
# result.signal, result.confidence, result.sequence_prediction,
# result.factor_signal, result.transformer_signal, result.sentiment_signal

# LLM辩论模式
result = p.predict('301308.SZ', use_multi_agent=True)  # 多Agent，较慢

# 直接回测
from backtest_v3 import V3Backtest
bt = V3Backtest(capital=100000)
report = bt.run_one('301308.SZ', days=360)
```

## 四塔模型

| 塔 | 权重 | 技术 | 文件 |
|:---|:----|:-----|:-----|
| Sequence | 45% | LSTM+Attention 60天×48特征 Huber回归 | `src/sequence_tower.py` |
| Factor | 20% | 多因子规则 + XGBoost | `src/factor_tower.py` |
| Transformer | 20% | PyTorch d_model=64 4heads 3layers | `src/transformer_tower_pytorch.py` |
| Sentiment | 15% | DeepSeek Flash 新闻情绪 | `src/llm_sentiment_tower.py` |
| GatedFusion | — | 9→16→4 MLP softmax门控 | `src/fusion_model.py` |

## 数据流

```
DataLoader 增量更新 (新浪→Baostock→akshare三级回退)
  └─ data/canonical/{CODE}.pkl  (每只股票一个规范缓存)
  → 四塔各自预测 (360日K线)
  → GatedFusion 门控融合
  → 置信度校准 (accuracy_enhancer)
  → [可选] 集成投票 (ensemble_voting)
  → [可选] LLM多Agent辩论
  → BUY/HOLD/SELL + 目标价 + 止损
```

## 关键文件

- `config.yaml` — 融合权重、交易阈值、后处理开关
- `stock_pool.json` — 128只A股股票池
- `live_trading_config.json` — 实盘风控参数
- `models/` — 训练好的模型 (137 Sequence + 137 Transformer + 127 Factor)
- `data/canonical/` — 增量价格缓存，每只股票一个 `.pkl`
- `retrain_all.py` — 全量模型重训 (默认快速模式 30+20 epoch，127只 ~13min)

## 环境

Python 3.12+ / PyTorch / xgboost / akshare / DeepSeek API / macOS MPS
