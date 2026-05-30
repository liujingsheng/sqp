# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

SQP (Stock Quant Predict) is a multi-agent LLM debate-based Chinese A-share quantitative prediction system. It combines four ML model towers (LSTM Sequence, Factor/XGBoost, LLM Sentiment, PyTorch Transformer) with a multi-agent debate architecture where 7+5+2 specialized agents (analysis + R&D + management) debate to produce BUY/HOLD/SELL signals. P4 upgrade (2026-05-24): Huber regression (replaces BCE), joint training, gated fusion, fundamental data, enhanced sentiment, walk-forward backtest, and dynamic position sizing — boosting avg return from +2.71% to +19.04%.

## Quick reference — user requests to commands

| User says | Execute |
|-----------|---------|
| "预测XX股票" / "帮我看XX" | `python3 run.py predict <symbol>` (LLM debate, ~90s) |
| "跑回测" / "回测一下" | `python3 run.py backtest` (20 core stocks, multi-agent rules) |
| "回测XX股票" | `python3 backtest_v3.py <symbol>` (four-tower, no LLM, fast) |
| "全量回测" / "128只全跑" | `python3 batch_backtest.py` |
| "重新训练所有模型" | `python3 retrain_all.py --quick` (127 stocks, ~13 min) |
| "完整重训核心股" | `python3 retrain_all.py` (20 stocks, 80+50 epochs) |
| "系统状态" | `python3 run.py status` |
| "测试P4" | `python3 test_p4_improvements.py` |

## Entry points

- **`run.py`** — Primary entry point (v3.0): `python3 run.py predict <symbol>`, `backtest`, `debate <symbol>`, `news <symbol>`, `status`
- **`batch_backtest.py`** — Batch backtest all stocks with trained models, exports `data/positive_stocks.json`
- **`run_batch_1_7.py`** / **`run_batch_8_13.py`** — Split batch backtest (70 + 58 stocks), designed for parallel ACP agent execution. Reads batch plan from `memory/batch_plan_*.json`, saves incremental results, supports resume
- **`backtest_multi_agent.py`** — Multi-agent rule-based backtest with `MultiAgentBacktest.run_one(symbol)` — used as library by batch scripts
- **`backtest_llm_debate.py`** — Single-stock LLM debate backtest (calls Hy3 for each prediction day)
- **`retrain_all.py`** — Retrains Sequence (LSTM, 80 epochs, lr=0.0003) + Transformer (50 epochs, lr=0.001) towers. Use `--quick` flag for 30+20 epochs on all 127 stocks (~13 min)
- **`test_p4_improvements.py`** — P4 modular tests (7 checks: Huber loss, joint training, gated fusion, fundamentals, cross-sectional, walk-forward, position sizing)
- **`backtest_v3.py`** — Four-tower model backtest (rules-based, no LLM), single-stock evaluation with `V3Backtest.run_one(symbol)`
- **`stock_screener.py`** — Screens stocks based on technical/fundamental criteria

## Architecture

### Main orchestrator (`src/predictor.py`)

`StockPredictor` is the primary prediction interface. It loads all four towers, the GatedFusion model, and orchestrates feature extraction → tower prediction → fusion → post-processing. Call `predictor.predict(symbol, use_multi_agent=False)` for rules-only or `use_multi_agent=True` for agent-based.

### Backtest engine (`src/backtest_engine.py`)

`BacktestEngine` is the formal backtest engine (Phase 5) with configurable commission (0.025%), slippage (0.1%), stamp tax (0.1% on sells), and 100-share minimum lot size. Used as a library by batch backtest scripts.

### Four-tower model ensemble

| Tower | Weight | Implementation | P4 Changes |
|-------|--------|----------------|-------------|
| Sequence | 45% | LSTM+Attention, 60-day × 48-feature, Huber regression | BCE→Huber, predicts 5d return |
| Transformer | 20% | PyTorch Transformer, d_model=64, 4 heads, 3 layers | BCE→Huber regression |
| Factor | 20% | Multi-factor rules + XGBoost (RSI, volatility, volume ratios) | Added fundamental factors (PE/ROE/毛利率) |
| Sentiment | 15% | Hy3 (Tencent TokenHub) news sentiment analysis | Time decay + burst weighting, 7%→15% |
| GatedFusion | — | Learnable 9→16→4 MLP softmax gate | New in P4: dynamically weights towers per prediction |

See `src/fusion_model.py` (FusionModel, GatedFusion), `src/sequence_tower.py`, `src/transformer_tower_pytorch.py`, `src/factor_tower.py`, `src/llm_sentiment_tower.py`.

Model files live in `models/` — currently 289 model files including `{stock_code}_sequence.pth`, `transformer_pytorch_{stock_code}.pth`, and `joint_model.pth`.

### Multi-agent system (`src/multi_agent_predictor.py`)

**Analysis team (7 agents):** ShortTermSeq, MidTermSeq, LongTermSeq, FactorAnalyst, TransformerAnalyst, SentimentAnalyst, FundamentalAnalyst — each produces `AgentOpinion` with signal/confidence/reasoning.

**Management layer:** `StockDirector` aggregates 7 analysis opinions → `DirectorReport` with consensus signal and risk level. `QuantManager` makes final decision.

**R&D team (5 agents):** BacktestAnalyst, ModelImprover, PredictionImprover, ModelCoder, PredictionCoder — diagnose backtest results and suggest code/model changes. `QuantRDDirector` synthesizes R&D findings.

### Agent hub (`src/agent_hub.py`)

Primary multi-agent orchestration hub. Uses OpenClaw `sessions_spawn` to create 14 subagents in parallel (Round 1), then `sessions_send` for cross-agent debate (Round 2), and finally Hy3 (Tencent TokenHub) for the final ruling. Simulates a "public channel" where all agents see each other's opinions.

### SubAgent hub (`src/subagent_hub.py`)

Compact role definitions (≤250 chars each) for all 14 agents, embedded directly into subagent task text. Used when spawning agents via OpenClaw `sessions_spawn`. Contains `get_agent_task()` to generate full task prompts with role + stock data + debate context. This is the role-definition layer consumed by `agent_hub.py`.

### Debate system (`src/debate_predictor.py`)

LLM-driven multi-round debate: 6 agents give initial opinions → DebateChair orchestrates rebuttal rounds where agents can change stance → final ruling. Uses `DebateRecorder` for logging.

### Agent role files (`agents/`)

Full-length role definitions in markdown: `agents/analysis_team/{role}.md` (7 files), `agents/dev_team/{role}.md` (5 files + rd_director), `agents/analysis_director.md`. Loaded when agents call LLM in non-subagent mode. Compact versions (≤250 chars) embedded in `src/subagent_hub.py` for subagent mode.

### P4 new modules

| Module | File | Purpose |
|--------|------|---------|
| Joint trainer | `src/joint_trainer.py` | Cross-stock shared BiLSTM backbone + stock embedding — solves ~389 sample overfitting |
| Gated fusion | `src/fusion_model.py` (GatedFusion class) | Learnable 9→16→4 MLP dynamically weights 4 towers per prediction |
| Fundamental loader | `src/fundamental_loader.py` | PE/ROE/毛利率/营收增速/利润增速 from akshare |
| Cross-sectional | `src/cross_sectional.py` | Volatility percentile, MA deviation, volume ratio, sector ranking |
| Walk-forward | `src/walk_forward_backtest.py` | Purged train/test splits + Bootstrap significance test |
| Position sizer | `src/position_sizer.py` | Kelly formula + volatility adjustment + ATR stop-loss + cooldown |
| Model optimizer | `src/model_optimizer.py` | DB-feedback dynamic weights, per-tower accuracy tracking |
| Entry optimizer | `src/entry_optimizer.py` | Optimizes entry timing based on intraday patterns |
| Accuracy enhancer | `src/accuracy_enhancer.py` | Post-prediction signal calibration |
| Ensemble voting | `src/ensemble_voting.py` | Multi-model voting for signal robustness |

### Data sources

Multiple data backends in `src/`: `data_loader.py` (primary, uses akshare), `sina_data.py`, `tencent_data.py`, `baostock_data.py`. News from `src/news_aggregator.py` (东方财富+新浪+CCTV+财新+Tavily). Cache in `data/` (Parquet) and `cache/` (news JSON).

**Data update strategy:** Default 360-day K-line. `DataLoader.incremental_update()` automatically performs incremental fetches: first time full, then only pulls latest days and merges with deduplication. Cache path: `data/canonical/{CODE}.pkl`.

## Configuration

- **`config.yaml`** — P4 model parameters: `use_regression: true` (Huber), `use_gated_fusion: true`, fusion weights, `postprocess.use_raw_model_only: true` (skip postprocessing), trading thresholds (2% trigger, 5% stop loss), hyperparameter search grid
- **`config_simulation.yaml`** — Separate config for simulated trading (do not edit for model changes)
- **`stock_pool.json`** — 128 A-share stock pool with watchlist, blacklist, and metadata
- **`live_trading_config.json`** — Live trading parameters: capital limits, risk controls (8% max loss/trade, 3% daily loss limit), take-profit tiers
- **LLM config** — Read from `~/.openclaw/agents/main/agent/models.json` (Tencent TokenHub API). Hy3-preview used for all agents.

## Key dependencies

`torch`, `numpy`, `pandas`, `scikit-learn`, `akshare` (data source), `yfinance`, `pyyaml`, `matplotlib`, `reportlab`, `xgboost`, `fastapi`, `uvicorn`, `requests`, `feedparser`

## Data flow

```
DataLoader incremental update (Sina → Baostock → akshare fallback)
  └─ data/canonical/{CODE}.pkl  (one cache per stock)
  → Four towers predict independently (360-day K-line)
  → GatedFusion gated fusion
  → Confidence calibration (accuracy_enhancer)
  → [optional] Ensemble voting (ensemble_voting)
  → [optional] LLM multi-agent debate
  → BUY/HOLD/SELL + target price + stop-loss
```

## Python API quick reference

```python
from predictor import StockPredictor
p = StockPredictor(verbose=True)
result = p.predict('301308.SZ', use_multi_agent=False)  # bare model, seconds
# result.signal, result.confidence, result.sequence_prediction,
# result.factor_signal, result.transformer_signal, result.sentiment_signal

# LLM debate mode
result = p.predict('301308.SZ', use_multi_agent=True)  # multi-agent, slower

# Direct backtest
from backtest_v3 import V3Backtest
bt = V3Backtest(capital=100000)
report = bt.run_one('301308.SZ', days=360)
```

## Test/backtest workflow

```bash
python3 run.py status                     # System health check
python3 run.py predict 688981.SH          # LLM debate prediction for single stock
python3 run.py backtest                   # Multi-agent rule backtest (20 stocks)
python3 backtest_llm_debate.py 688981.SH  # LLM debate backtest (single stock, calls API)
python3 batch_backtest.py                 # Batch backtest all stocks with models
python3 run_batch_1_7.py                  # Programmer A: batches 1-7 (70 stocks)
python3 run_batch_8_13.py                 # Programmer B: batches 8-13 (58 stocks)
python3 retrain_all.py --quick            # Retrain all 127 stocks quickly (30+20 epochs)
python3 retrain_all.py                    # Full retrain for 20 core stocks (80+50 epochs)
python3 test_p4_improvements.py           # P4 modular validation (7 checks)
```

## Notes

- Stock symbols use akshare format: `600519.SH` (Shanghai), `000858.SZ` (Shenzhen). Internally stripped to code-only for model filenames.
- Device selection prefers MPS (macOS) > CUDA > CPU. Batch scripts force CPU to avoid MPS memory leaks.
- The `data/` directory contains price caches (Parquet) and `quant.db` (SQLite prediction history for DB-feedback weighting).
- `models/` holds trained PyTorch models: `{code}_sequence.pth`, `transformer_pytorch_{code}.pth`, `joint_model.pth`.
- `cache/` holds news/API caches.
- Backtest results are saved as JSON files with timestamped names (e.g., `backtest_multi_agent_20260524_HHMM.json`). The `.gitignore` ignores `*.json` — config and stock pool JSONs were forced into git; result JSONs are not tracked.
- `memory/` directory: persistent project memory — batch plans, backtest results from parallel runs.
- `tools/` contains utility scripts: `acp_dispatch.py` (ACP agent dispatch), `batch_llm_sentiment.py` (batch sentiment analysis), `refresh_news_sentiment.py`, `retrain_factor_models.py`, `generate_diff_report.py`.
- `references/` contains external reference documents.
- The `postprocess.use_raw_model_only: true` flag in `config.yaml` bypasses all postprocessing (momentum filter, ensemble voting) — set to false to re-enable.
- P4 key behavioral changes: Huber loss (more robust to outliers), gated fusion (per-prediction dynamic weighting), joint model (`models/joint_model.pth`) shares backbone across stocks.
- When modifying code, use this file mapping:
  - Fusion weights, signal thresholds, stop-loss → `config.yaml`
  - LSTM model structure/training → `src/sequence_tower.py`
  - Factor strategy/XGBoost → `src/factor_tower.py`
  - Transformer model → `src/transformer_tower_pytorch.py`
  - News sentiment analysis → `src/llm_sentiment_tower.py`
  - Fusion logic/gating → `src/fusion_model.py`
  - Backtest engine/trading costs → `src/backtest_engine.py`
  - Entry timing optimization → `src/entry_optimizer.py`
  - Confidence calibration → `src/accuracy_enhancer.py`
  - Position sizing/stop-loss → `src/position_sizer.py`
  - Data loading/caching → `src/data_loader.py`
  - Multi-agent debate logic → `src/debate_predictor.py`
  - Agent role definitions → `agents/` directory (.md files)
  - Stock pool → `stock_pool.json`
