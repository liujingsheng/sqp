# 后端 API 测试计划 v1.0

## API 清单（按功能分组）

### P0 - 核心功能（必须通过）

| 序号 | 接口 | 方法 | 描述 | 测试结果 |
|------|------|------|------|---------|
| 1 | `/api/stocks` | GET | 候选池列表 | ☐ |
| 2 | `/api/stocks/search` | GET | 全局股票搜索 | ☐ |
| 3 | `/api/stocks/add` | POST | 添加股票到候选池 | ☐ |
| 4 | `/api/stocks/remove` | POST | 从候选池移除 | ☐ |
| 5 | `/api/predict` | POST | 单只股票预测 | ☐ |
| 6 | `/api/training/list` | GET | 待训练池列表 | ☐ |
| 7 | `/api/training/start` | POST | 启动单只训练 | ☐ |
| 8 | `/api/training/remove` | POST | 移除待训练股票 | ☐ |
| 9 | `/api/training/batch-start` | POST | 批量启动训练 | ☐ |
| 10 | `/api/training/progress` | GET | 训练进度 | ☐ |
| 11 | `/api/portfolio` | GET | 持仓列表 | ☐ |
| 12 | `/api/portfolio/update` | POST | 更新持仓 | ☐ |
| 13 | `/api/portfolio/balance` | POST | 更新余额 | ☐ |
| 14 | `/api/portfolio/trade` | POST | 执行交易 | ☐ |
| 15 | `/api/portfolio/trades` | GET | 交易记录 | ☐ |
| 16 | `/api/portfolio/positions` | DELETE | 清空持仓 | ☐ |
| 17 | `/api/market/realtime` | GET | 实时行情 | ☐ |
| 18 | `/api/kline/{symbol}` | GET | K线数据 | ☐ |
| 19 | `/api/industry-rotation` | GET | 行业轮动 | ☐ |

### P1 - 量化策略/回测

| 序号 | 接口 | 方法 | 描述 | 测试结果 |
|------|------|------|------|---------|
| 20 | `/api/strategies` | GET | 策略列表 | ☐ |
| 21 | `/api/strategies/templates` | GET | 策略模板 | ☐ |
| 22 | `/api/backtest/run` | POST | 运行回测 | ☐ |
| 23 | `/api/backtest/strategies` | GET | 回测策略列表 | ☐ |
| 24 | `/api/backtest/grid-search` | POST | 网格搜索 | ☐ |
| 25 | `/api/stats` | GET | 统计数据 | ☐ |

### P2 - 用户/配置/日志

| 序号 | 接口 | 方法 | 描述 | 测试结果 |
|------|------|------|------|---------|
| 26 | `/api/register` | POST | 注册 | ☐ |
| 27 | `/api/login` | POST | 登录 | ☐ |
| 28 | `/api/profile` | GET | 用户信息 | ☐ |
| 29 | `/api/config` | POST | 更新配置 | ☐ |
| 30 | `/api/log` | POST | 写入日志 | ☐ |
| 31 | `/api/log/history` | GET | 日志历史 | ☐ |

### P3 - 高级分析

| 序号 | 接口 | 方法 | 描述 | 测试结果 |
|------|------|------|------|---------|
| 32 | `/api/signals/scan` | GET | 信号扫描 | ☐ |
| 33 | `/api/signals/history` | GET | 信号历史 | ☐ |
| 34 | `/api/risk/check-trade` | GET | 交易风险检查 | ☐ |
| 35 | `/api/risk/positions` | GET | 风险持仓 | ☐ |
| 36 | `/api/north-bound` | GET | 北向资金 | ☐ |
| 37 | `/api/market-global` | GET | 全球行情 | ☐ |
| 38 | `/api/datasource/status` | GET | 数据源状态 | ☐ |

---

## 测试脚本

执行测试：`python3 /tmp/test_api.py`
