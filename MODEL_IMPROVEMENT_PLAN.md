# 股票预测模型准确率提升计划

## 现状分析

### 当前模型结构
```
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│ SequenceTower│  │ LSTM_SVR    │  │ FusionModel │
│ (LSTM+Attn) │ + │ (Ensemble)  │ → │ (加权融合)  │ → 信号+价格
│ 60天序列     │  │ 修正偏差     │  │ 投票+置信度  │
└─────────────┘  └─────────────┘  └─────────────┘
```

### 当前问题
1. **特征太少**: 只用了 OHLCV + 基础均线(15维)，缺少量价衍生因子
2. **训练epoch固定80**: 没有早停(early stopping)，容易过拟合
3. **序列长度60天固定**: 没有考虑不同的时间周期
4. **无因子工程**: 缺少换手率、波动率、量价背离等高级特征
5. **无行业/市场上下文**: 个股预测没有考虑大盘和板块影响
6. **无验证机制**: 训练后没有回测验证集评估真实准确率
7. **置信度校准**: 置信度分数可能不准（非概率校准）
8. **SVR权重固定**: FusionModel的权重是初始化写死的，没有自适应

---

## 改进计划（按优先级 P0-P2）

### P0 — 快速见效（1-2天）

#### 1.1 特征工程增强
将特征维度从15 → 35+，加载更多量价因子：

| 新增特征 | 计算方式 | 预期效果 |
|----------|----------|---------|
| 量比 | volume / MA(volume,5) | 识别放量/缩量 |
| 换手率 | volume /流通股本 | 衡量活跃度 |
| 波动率 | std(close, 20) / MA(close,20) | 衡量风险 |
| 价格位置 | (close - low_20) / (high_20 - low_20) | 判断超买超卖 |
| 量价背离 | sign(close_change) != sign(volume_change) | 信号反转预警 |
| MACD | 标准MACD(12,26,9) | 趋势指标 |
| RSI | 14日RSI | 超买超卖 |
| BOLL位置 | (close - boll_mid) / (boll_upper - boll_lower) | 通道位置 |
| 成交额变化 | amount / MA(amount,5) | 资金关注度 |

**代码位置**: `core/data_pipeline.py` → `build_technicals()` + `src/sequence_tower.py` → `extract_features()`
**影响**: SequenceTower `feature_size` 从30 → 35（默认）
**实装细节**:
- `data_pipeline.build_technicals()`: 37维特征（ma_dev_4 + price_pos_2 + volatility_3 + atr_14_ratio + rsi_2 + macd/signal/hist + kdj_3 + vol_ratio/ma5_ratio + turnover_est + net_money_flow + large_order_bias + price_vol_corr + obv_change_5d + vol_squeeze + adx_14 + trend_strength + ma_alignment + cvar_95_20d + max_drawdown + skewness + kurtosis + williams_r + cci + donchian_pos + vwap_dev = 37维)
- `sequence_tower.extract_features()`: 35维矩阵输出（方案A：检测pipeline特征列并裁剪至35维 + 补充收益序列；方案B：本地完整计算35维）
- 旧模型加载自动兼容（维度裁剪/padding）

#### 1.2 训练早停 + 验证集
```python
# 在 sequence_tower.py train() 中加
val_split = int(len(df) * 0.85)  # 15%验证集
train_df = df[:val_split]
val_df = df[val_split:]
best_val_loss = inf
patience = 10
for epoch in range(epochs):
    train_loss = train_one_epoch(train_df)
    val_loss = evaluate(val_df)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience = 10
        save_checkpoint()
    else:
        patience -= 1
        if patience <= 0:
            break  # early stop
load_best_checkpoint()
```

#### 1.3 置信度校准
当前置信度 = `1 / (1 + std)`。改为用验证集校准：
```python
# 在验证集上计算实际正确率 vs 预测置信度
binned_confidences = [0-0.1, 0.1-0.2, ..., 0.9-1.0]
binned_accuracies = [实际正确率]
calibrated_conf = map(uncalibrated_conf, binned_accuracies/binned_confidences)
```

---

### P1 — 核心提升（3-5天）

#### 2.1 多尺度时序
**问题**: 只看最后60天K线，中长趋势被忽略
**方案**: 三尺度输入
```
┌───────────┐
│ 短期 20天  │ → 捕获最近波动
├───────────┤
│ 中期 60天  │ → 捕获趋势（当前）
├───────────┤
│ 长期 120天 │ → 捕获大周期
└───────────┘
```
三组 LSTM 独立编码，输出拼接后预测

#### 2.2 行业/大盘上下文
```python
# 输入增加
features['market_return'] = 大盘指数日收益率
features['sector_return'] = 板块指数日收益率
features['sector_rank'] = 板块相对于全市场的百分位排名
```

#### 2.3 动态融合权重
当前 `FusionModel` 权重固定(LSTM:0.3, Attention:0.3, SVR:0.2, 趋势:0.2)
改为根据最近30天预测准确率动态调整：
```python
recent_errors = {
    'lstm': mean_error(lstm_pred[-30:], actual[-30:]),
    'attention': mean_error(attn_pred[-30:], actual[-30:]),
    'svr': mean_error(svr_pred[-30:], actual[-30:]),
    'trend': mean_error(trend_pred[-30:], actual[-30:]),
}
weights = softmax(1 / recent_errors)
```

#### 2.4 多任务学习
价格预测 + 涨跌方向 + 波动率预测三个任务联合训练：
```python
loss = lambda1 * mse_loss(price_pred, price_true) 
     + lambda2 * bce_loss(direction_pred, direction_true)
     + lambda3 * mse_loss(volatility_pred, volatility_true)
```

---

### P2 — 长期优化（1-2周）

#### 3.1 模型架构升级
- LSTM → GRU (更快, 参数更少)
- 增加残差连接 (Residual connections)
- Layer Normalization 替代 BatchNorm (更稳定)

#### 3.2 数据增强
- 时间序列反转 → 反向训练（对称性）
- 随机掩码 → 随机遮挡部分时间步（鲁棒性）
- 噪声注入 → 价格随机抖动±0.5%

#### 3.3 集成学习
多个不同随机种子的模型投票：
```python
model_1: seed=42
model_2: seed=123  
model_3: seed=456
final_signal = majority_vote([m1, m2, m3])
```

#### 3.4 回测跟踪准确率
实盘预测后记录预测值与实际值，建立回测数据库：
```
表: prediction_tracking
- symbol, predict_date, predicted_price, actual_price
- predicted_direction, actual_direction
- confidence
```
每月出具准确率报告。

---

## 进度时间线

| 阶段 | 内容 | 预计 | 效果估计 |
|------|------|------|---------|
| P0-1 | ✅ 特征工程增强(37维) | 已完成 | +5~8% |
| P0-2 | ✅ 早停+验证集* | (已内置于train) | +3~5% |
| P0-3 | ✅ 置信度校准 | 已完成 | -15%误报 |
| P1-1 | ✅ 多尺度时序(20/60/120天) | 已完成 | +8~12% |
| P1-2 | ✅ 行业/大盘上下文 | 已完成 | +3~5% |
| P1-3 | 动态融合权重 | 待办 | +3~5% |
| P2 | 多模型集成+架构升级 | 待办 | +10~20% |

*注：P0-2 早停逻辑在 `sequence_tower.py` 的 `train()` 方法中已经实现
  (val_check_interval=5, max_patience=15, 自动恢复最佳模型)，本次一并优化了验证集评估。
| P1-1 | 多尺度时序(3尺度) | 2天 | +8~12% |
| P1-2 | 行业/大盘上下文 | 1天 | +3~5% |
| P1-3 | 动态融合权重 | 1天 | +3~5% |
| P1-4 | 多任务学习 | 1天 | +5% |
| P2 | 架构升级+集成 | 3-7天 | +10~20% |

## 准确率估算

当前估计准确率：买入信号 ~55-65%（5日方向）
P0完成后：~65-70%
P1完成后：~70-78%
P2完成后：~78-85%
