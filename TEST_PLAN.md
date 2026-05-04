# 🧪 系统测试计划

## 测试分两阶段
- **阶段1**: Phase 3 风控+通知+监控+增量训练 (稳定性和生产化)
- **阶段2**: Phase 4 多策略+A/B回测+灾备+绩效 (进阶功能)

---

## 阶段1 - Phase 3 测试项 (风控/通知/监控/增量训练)

### 1.1 风控引擎 (RiskManager)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC1 | 正常交易通过 | allowed=True | ✅ |
| TC2 | 现金不足自动调减 | 调整数量 | ✅ |
| TC3 | 仓位超限拒绝 | allowed=False | ✅ |
| TC4 | 黑名单拒绝 | allowed=False | ✅ |
| TC5 | 止损触发 | action='sell' | ✅ |
| TC6 | 止盈触发 | action='sell' | ✅ |
| TC7 | 凯利仓位计算 | 0.1~1.0 | ✅ |
| TC8 | 日亏损熔断 | status='stop_trading' | ✅ |

### 1.2 增量训练 (AutoRetrain)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC9 | 单只股票增量训练 | Loss下降 + 模型保存 | ✅ |
| TC10 | 模型文件更新 | 时间戳更新 | ✅ |

### 1.3 通知系统 (Notifier)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC11 | 交易信号通知 | 写入日志 | ✅ |
| TC12 | 止损告警 | 写入日志 | ✅ |
| TC13 | 每日报告 | 写入日志 | ✅ |

### 1.4 系统监控 (SystemMonitor)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC14 | API健康检查 | status='healthy/warning' | ✅ |
| TC15 | 模型数量检测 | model_count > 100 | ✅ |
| TC16 | 磁盘使用率 | disk_usage < 90% | ✅ |

### 1.5 API集成 (Phase 3路由)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC17 | GET /api/risk/check-trade | HTTP200 + JSON | ✅ |
| TC18 | GET /api/risk/positions | HTTP200 + JSON | ✅ |
| TC19 | GET /api/monitor/health | HTTP200 + JSON | ✅ |

---

## 阶段2 - Phase 4 测试项 (策略/回测/灾备/绩效)

### 2.1 多策略引擎 (StrategyEngine)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC20 | 趋势策略输出 | signal + confidence | ✅ |
| TC21 | 反转策略输出 | signal + confidence | ✅ |
| TC22 | 网格策略输出 | signal + confidence | ✅ |
| TC23 | 动量策略输出 | signal + confidence | ✅ |
| TC24 | 策略集成投票 | 5策略加权投票 | ✅ |
| TC25 | 5策略一致性分析 | agreement 0~1 | ✅ |

### 2.2 A/B回测 (BacktestAB)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC26 | trend vs reversal 回测 | 返回收益率/回撤/交易数 | ✅ |
| TC27 | 多只股票对比测试 | 3只以上股票结果 | ✅ |
| TC28 | 不同策略组合验证 | 结果有差异性 | ✅ |

### 2.3 数据源灾备 (DataFallback)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC29 | 主数据源获取数据 | 返回DataFrame | ✅ |
| TC30 | 数据源自动切换 | 故障后切换到下一源 | ✅ |
| TC31 | 数据源状态查询 | 返回5源状态 | ✅ |

### 2.4 绩效分析 (PerformanceAnalytics)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC32 | 空持仓分析 | status='empty' | ✅ |
| TC33 | 有持仓盈亏分析 | 返回pct+win_rate | ✅ |
| TC34 | 交易记录统计 | 返回交易次数/费用 | ✅ |

### 2.5 API集成 (Phase 4路由)
| # | 测试项 | 预期 | 状态 |
|:-:|:-------|:----|:----:|
| TC35 | GET /api/strategies | 5策略列表 | ✅ |
| TC36 | GET /api/strategies/ensemble/{symbol} | 投票结果 | ✅ |
| TC37 | GET /api/backtest/ab | A/B对比结果 | ✅ |
| TC38 | GET /api/datasource/status | 5源状态 | ✅ |
| TC39 | GET /api/performance | 绩效数据 | ✅ |

---

## 测试结果判定
- ✅ PASS: 符合预期
- ⚠️ WARN: 有偏差但可用
- ❌ FAIL: 不符合预期
