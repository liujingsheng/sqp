---
name: sqp
version: 4.0.0
description: 基于深度学习的多Agent辩论股票量化预测系统 — P4 全面增强(Huber回归+联合训练+门控融合+基本面+情绪增强)
---

# 股票量化预测 v4.0 — P4 生产级增强

## 架构

```
管理层 (2人) DeepSeek Pro
├── 分析主管 (AnalysisDirector)   ← 综合7人分析 → 买卖信号
└── 量化研发经理 (QuantRDDirector) ← 综合5人研发 → 代码指令

分析团队 (7人) → 每个作为独立SubAgent运行
├── 短线时序员 · 中线时序员 · 长线时序员
├── 因子分析员 · Transformer分析员
├── 情绪分析员 · 基本面分析员

研发团队 (5人) → 每个作为独立SubAgent运行
├── 回测分析员 · 模型改进员 · 预测改进员
├── 模型程序员 · 预测程序员

辩论主席 (Pro) · 记录员
```

## 所有可用命令

### 预测

| 命令 | 说明 |
|:------|:-----|
| `python3 run.py predict <symbol>` | LLM多Agent辩论预测（6轮辩论+主席裁决，约90s） |
| `python3 run.py debate <symbol>` | 单股完整辩论（含研报分析） |
| `python3 run.py news <symbol>` | 抓取最新新闻并缓存 |

### 回测

| 命令 | 说明 |
|:------|:-----|
| `python3 run.py backtest` | 多Agent规则回测（默认20只核心股） |
| `python3 backtest_v3.py <symbol>` | 四塔模型单股回测（无LLM，纯模型） |
| `python3 backtest_llm_debate.py <symbol>` | LLM辩论单股回测（每日调API，慢） |
| `python3 backtest_multi_agent.py` | 多Agent批量回测（可编程调用`run_one(symbol)`） |
| `python3 batch_backtest.py` | 全量128只批量回测 |
| `python3 run_batch_1_7.py` | 分批回测 1-7批（70只），ACP并行 |
| `python3 run_batch_8_13.py` | 分批回测 8-13批（58只），ACP并行 |

### 训练 & 测试

| 命令 | 说明 |
|:------|:-----|
| `python3 retrain_all.py` | 重训20只核心股票的 Sequence + Transformer 模型 |
| `python3 test_p4_improvements.py` | P4模块化验证（7项检查） |

### 系统

| 命令 | 说明 |
|:------|:-----|
| `python3 run.py status` | 系统状态（模型数量、最新回测结果） |

## 三种预测模式

| 模式 | 触发方式 | 说明 |
|:-----|:--------|:-----|
| **裸模型** | `predictor.predict(symbol, use_multi_agent=False)` | 四塔→GatedFusion→置信度校准，秒级 |
| **LLM辩论** | `python3 run.py predict <symbol>` | 6Agent多轮LLM辩论+主席裁决，约90s |
| **SubAgent辩论** | `src/agent_hub.py` → `sessions_spawn` × 14 | 14Agent并行+串行辩论，通过OpenClaw ACP执行 |

## 四塔模型 (P4)

| 塔 | 权重 | 技术 | 输出 |
|:---|:----|:-----|:-----|
| Sequence | 45% | LSTM+Attention, 60天×48特征, Huber回归 | 未来5日价格序列 + 方向信号 |
| Factor | 20% | 多因子规则 + XGBoost ML模型 | 因子综合得分 + ML上涨概率 |
| Transformer | 20% | PyTorch Transformer, d_model=64, 4heads, 3layers | 方向信号(-1~1) + 置信度 |
| Sentiment | 15% | DeepSeek Flash新闻情绪分析 | 情绪得分(-1~1) + 评分详情 |
| GatedFusion | — | 可学习9→16→4 MLP softmax门控 | 动态权重 × 各塔信号 → 融合得分 |

## src/ 核心模块

| 模块 | 职责 |
|:------|:-----|
| `predictor.py` | `StockPredictor` — 主预测接口，编排四塔+融合+后处理 |
| `fusion_model.py` | `FusionModel` + `GatedFusion` — 四塔加权融合+学习门控 |
| `sequence_tower.py` | LSTM+Attention 时序塔（含多策略ensemble） |
| `factor_tower.py` | 多因子塔 — 规则因子+XGBoost ML模型 |
| `transformer_tower_pytorch.py` | PyTorch Transformer 塔 |
| `llm_sentiment_tower.py` | DeepSeek Flash 新闻情绪塔 |
| `sentiment_tower.py` | 旧版关键词情绪塔（降级备用） |
| `data_loader.py` | 多源数据加载（新浪→Baostock→akshare 三级回退） |
| `backtest_engine.py` | `BacktestEngine` — 含进场优化+回撤控制+交易成本模拟 |
| `agent_hub.py` | 14Agent SubAgent编排（OpenClaw sessions_spawn/send） |
| `subagent_hub.py` | 14Agent精简角色定义（≤250字） |
| `debate_predictor.py` | LLM多轮辩论系统（6Agent+主席） |
| `multi_agent_predictor.py` | 规则版多Agent（7分析+主管+经理） |
| `entry_optimizer.py` | 进场时机优化（突破确认/均线回踩/限价单等待） |
| `ensemble_voting.py` | 集成投票 — 宏观市场择时 |
| `accuracy_enhancer.py` | 置信度校准 |
| `model_optimizer.py` | DB反馈动态权重 |
| `position_sizer.py` | Kelly公式+波动率调整+ATR止损+冷却期 |
| `cross_sectional.py` | 截面特征（波动率分位/均线偏离/量比/行业排名） |
| `fundamental_loader.py` | 基本面数据（PE/ROE/毛利率/营收增速/利润增速） |
| `joint_trainer.py` | 跨股票共享BiLSTM backbone+股票embedding |
| `walk_forward_backtest.py` | Purged splits + Bootstrap显著性检验 |
| `news_aggregator.py` | 新闻聚合（东方财富+新浪+CCTV+财新+Tavily） |
| `baostock_data.py` / `sina_data.py` / `tencent_data.py` | 多数据源后端 |

## tools/ 工具脚本

| 工具 | 用途 |
|:-----|:-----|
| `tools/acp_dispatch.py` | ACP Agent 调度分发 |
| `tools/batch_llm_sentiment.py` | 批量LLM情绪分析 |
| `tools/refresh_news_sentiment.py` | 刷新新闻情绪缓存 |
| `tools/retrain_factor_models.py` | 重训因子ML模型 |
| `tools/generate_diff_report.py` | 生成代码diff报告 |

## 数据流

```
DataLoader (新浪→Baostock→akshare三级回退)
  → FeatureEngineer (48维特征)
  → 四塔各自预测
  → GatedFusion (9→16→4 MLP 门控融合)
  → 置信度校准 (accuracy_enhancer)
  → [可选] 集成投票 (ensemble_voting)
  → [可选] LLM多Agent辩论
  → 最终 BUY/HOLD/SELL + 目标价 + 止损
```

## 配置

- **`config.yaml`** — 模型参数、融合权重、后处理开关、交易阈值、超参搜索
- **`config_simulation.yaml`** — 模拟交易专用配置
- **`stock_pool.json`** — 128只A股股票池（含watchlist/blacklist）
- **`live_trading_config.json`** — 实盘参数（仓位限制、风控阈值）
- **LLM配置** — `~/.openclaw/agents/main/agent/models.json`（DeepSeek API）

## 环境

Python 3.12+ / PyTorch / xgboost / akshare / OpenClaw 2026.5.19 / DeepSeek API / macOS MPS
