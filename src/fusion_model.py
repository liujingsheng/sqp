"""
融合模型 - 四塔输出加权融合 (动态权重增强版)
支持基于市场状态和置信度的动态权重调整

四塔架构:
- Sequence Tower: LSTM/GRU 时序预测
- Factor Tower: 多因子分析
- Sentiment Tower: 新闻情绪分析
- Transformer Tower: 注意力机制模式识别
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class PredictionResult:
    """预测结果"""
    symbol: str
    current_price: float
    predicted_prices: np.ndarray
    predicted_returns: np.ndarray
    signal: str  # BUY/HOLD/SELL
    confidence: float
    sequence_prediction: np.ndarray
    sequence_confidence: float
    factor_signal: float
    factor_contributions: Dict
    sentiment_signal: float
    sentiment_analysis: Dict
    transformer_signal: float
    transformer_attention: Dict
    fused_score: float


class FusionModel:
    """四塔融合模型"""
    
    def __init__(self, weights: Dict[str, float] = None):
        """
        初始化融合模型
        
        Args:
            weights: 各塔权重 {'sequence': 0.30, 'factor': 0.30, 'sentiment': 0.20, 'transformer': 0.20}
        """
        self.weights = weights or {
            'sequence': 0.60,   # V6.1: 时序预测 (最稳定) 50%→60%
            'factor': 0.20,     # V6.1: 因子分析 30%→20%
            'sentiment': 0.00,  # 移除 (噪音太大)
            'transformer': 0.20 # Transformer 注意力 (模式识别)
        }
        
        # 验证权重和为 1
        total = sum(self.weights.values())
        if abs(total - 1.0) > 0.001:
            print(f"警告：权重和为{total}，将归一化")
            self.weights = {k: v/total for k, v in self.weights.items()}
        
        # 基础权重 (用于动态调整)
        self.base_weights = self.weights.copy()

        # P1-3: 历史表现跟踪
        self.performance_history = {
            'sequence': [],   # 每项: {'correct': 0/1, 'confidence': float}
            'factor': [],
            'sentiment': [],
            'transformer': [],
        }
        self.max_history = 50  # 保留最近50次
    
    def calculate_market_regime(self, price_df) -> str:
        """
        识别市场状态
        
        Returns:
            regime: 'bull' | 'bear' | 'sideways' | 'volatile'
        """
        close = price_df['close']
        
        # 趋势判断
        if len(close) >= 20:
            ma20 = close.iloc[-20:].mean()
            ma60 = close.iloc[-60:].mean() if len(close) >= 60 else ma20
            current = close.iloc[-1]
            
            # 20 日涨跌幅
            change_20d = (current - close.iloc[-20]) / close.iloc[-20] if len(close) >= 20 else 0
            
            # 波动率
            vol_20d = close.iloc[-20:].pct_change().std() if len(close) >= 20 else 0.02
        else:
            ma20 = current = close.iloc[-1]
            ma60 = ma20
            change_20d = 0
            vol_20d = 0.02
        
        # 市场状态判断
        if vol_20d > 0.04:  # 高波动
            return 'volatile'
        elif change_20d > 0.1 and current > ma20 > ma60:  # 强势上涨
            return 'bull'
        elif change_20d < -0.1 and current < ma20 < ma60:  # 强势下跌
            return 'bear'
        else:  # 震荡
            return 'sideways'
    
    def update_performance(self, tower_name: str, correct: bool, confidence: float):
        """
        更新某个塔的历史预测表现 (P1-3)

        Args:
            tower_name: 'sequence' / 'factor' / 'sentiment' / 'transformer'
            correct: 判断是否正确（方向正确）
            confidence: 该塔的置信度
        """
        if tower_name in self.performance_history:
            hist = self.performance_history[tower_name]
            hist.append({'correct': 1 if correct else 0, 'confidence': confidence})
            # 只保留最近 N 条
            if len(hist) > self.max_history:
                self.performance_history[tower_name] = hist[-self.max_history:]

    def get_tower_recent_accuracy(self, tower_name: str,
                                   window: int = 20) -> float:
        """获取某个塔最近的准确率"""
        hist = self.performance_history.get(tower_name, [])
        if len(hist) < 3:
            return 0.5  # 样本不足，用中性值
        recent = hist[-min(window, len(hist)):]
        return sum(h['correct'] for h in recent) / len(recent)

    def adjust_weights_dynamically(self, market_regime: str,
                                   confidence_scores: Dict[str, float] = None,
                                   volume_trend: str = 'normal',
                                   sentiment_strength: str = 'normal') -> Dict[str, float]:
        """
        动态调整权重（增强版 — P1-3: 基于历史表现）

        Args:
            market_regime: 市场状态 ('bull', 'bear', 'volatile', 'sideways')
            confidence_scores: 各塔置信度
            volume_trend: 成交量趋势
            sentiment_strength: 情绪强度

        Returns:
            adjusted_weights: 调整后的权重
        """
        # --- 步骤0: 基于历史表现计算权重偏移（P1-3 核心）---
        perf_weights = self._calc_performance_weights()

        # --- 步骤1: 从基础权重开始 ---
        weights = self.base_weights.copy()

        # --- 步骤2: 叠加历史表现偏移 ---
        for key in weights:
            weights[key] += perf_weights.get(key, 0.0)

        # --- 步骤3: 基于市场状态微调 ---
        if market_regime == 'bull':
            weights['factor'] += 0.08
            weights['sentiment'] -= 0.10
        elif market_regime == 'bear':
            weights['sequence'] += 0.08
            weights['sentiment'] -= 0.05
        elif market_regime == 'volatile':
            weights['sentiment'] += 0.10
            weights['sequence'] -= 0.08
        elif market_regime == 'sideways':
            weights['sequence'] = 0.30
            weights['factor'] = 0.30
            weights['sentiment'] = 0.25

        # --- 步骤4: 基于成交量 ---
        if volume_trend == 'surge':
            weights['sequence'] += 0.05
            weights['factor'] -= 0.03
        elif volume_trend == 'shrink':
            weights['factor'] += 0.05
            weights['sequence'] -= 0.03

        # --- 步骤5: 基于情绪 ---
        if sentiment_strength == 'strong':
            weights['sentiment'] += 0.08
            weights['factor'] -= 0.04
        elif sentiment_strength == 'weak':
            weights['sentiment'] -= 0.08
            weights['factor'] += 0.04

        # --- 步骤6: 基于置信度 ---
        if confidence_scores:
            avg_conf = np.mean(list(confidence_scores.values()))
            for key in weights:
                conf = confidence_scores.get(key, 0.5)
                rel_conf = conf - avg_conf
                weights[key] += rel_conf * 0.2

        # 确保非负 + 归一化
        weights = {k: max(0.08, v) for k, v in weights.items()}
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

        perf_summary = {k: f"{self.get_tower_recent_accuracy(k):.0%}" for k in weights}
        print(f"[动态权重] 市场={market_regime} 近20次准确率: {perf_summary}")
        print(f"[动态权重] seq={weights['sequence']:.2f} factor={weights['factor']:.2f} "
              f"sent={weights['sentiment']:.2f} trans={weights.get('transformer', 0):.2f}")

        return weights

    def _calc_performance_weights(self) -> Dict[str, float]:
        """
        基于历史表现计算权重偏移 (P1-3)

        思路：
        - 用最近 20 次预测准确率 vs 中性值 (0.5) 的差值作为偏移
        - 用 softmax/sigmoid 做平滑，避免跳变
        """
        towers = ['sequence', 'factor', 'sentiment', 'transformer']
        accuracies = {}
        has_data = False

        for tower in towers:
            acc = self.get_tower_recent_accuracy(tower, window=20)
            accuracies[tower] = acc
            if len(self.performance_history.get(tower, [])) >= 3:
                has_data = True

        if not has_data:
            return {}

        # 每个塔 vs 平均准确率
        avg_acc = np.mean(list(accuracies.values()))

        # 偏移量 = (该塔准确率 - 平均准确率) * 学习率
        lr = 0.4  # 学习率，控制调整幅度
        offsets = {}
        for tower in towers:
            delta = accuracies[tower] - avg_acc
            # 如果样本太少，衰减偏移
            n_samples = len(self.performance_history.get(tower, []))
            if n_samples < 5:
                delta *= n_samples / 5.0
            offsets[tower] = delta * lr

        # 总和归零偏移（增减必须平衡）
        total_offset = sum(offsets.values())
        if len(towers) > 0:
            zerosum = total_offset / len(towers)
            for tower in towers:
                offsets[tower] -= zerosum

        return offsets
    
    def fuse(self, 
             sequence_pred: np.ndarray,
             sequence_conf: float,
             factor_signal: float,
             factor_conf: float,
             sentiment_signal: float,
             sentiment_conf: float,
             current_price: float,
             price_df=None,
             use_dynamic_weights: bool = True,
             transformer_signal: float = 0.0,
             transformer_conf: float = 0.5,
             transformer_attention: Dict = None) -> Tuple[np.ndarray, float, float]:
        """
        融合四塔输出 (支持动态权重调整)
        
        Args:
            sequence_pred: 时序塔价格预测
            sequence_conf: 时序塔置信度
            factor_signal: 因子塔方向信号 (-1 到 1)
            factor_conf: 因子塔置信度
            sentiment_signal: 舆情塔情绪信号 (-1 到 1)
            sentiment_conf: 舆情塔置信度
            transformer_signal: Transformer 塔信号 (-1 到 1)
            transformer_conf: Transformer 塔置信度
            transformer_attention: Transformer 注意力分析结果
            current_price: 当前价格
            price_df: 历史价格数据 (用于识别市场状态)
            use_dynamic_weights: 是否使用动态权重调整
            
        Returns:
            fused_predictions: 融合后的价格预测
            fused_confidence: 融合置信度
            fused_score: 综合得分 (-1 到 1)
        """
        # 动态权重调整
        if use_dynamic_weights and price_df is not None:
            market_regime = self.calculate_market_regime(price_df)
            confidence_scores = {
                'sequence': sequence_conf,
                'factor': factor_conf,
                'sentiment': sentiment_conf,
                'transformer': transformer_conf
            }
            adjusted_weights = self.adjust_weights_dynamically(
                market_regime, 
                confidence_scores,
                sentiment_strength='normal'  # 可扩展为根据 transformer_attention 判断
            )
            print(f"🎯 市场状态：{market_regime}, 动态权重：{adjusted_weights}")
        else:
            adjusted_weights = self.weights
            market_regime = 'unknown'
        # 1. 时序塔提供价格预测 (基础)
        price_forecast = sequence_pred
        
        # 2. 因子塔提供方向信号 - 增强调整幅度
        # 高置信度时使用更大调整幅度
        factor_strength = 0.05 * (0.5 + factor_conf)  # 2.5%-7.5% 动态范围 (增强)
        factor_adjustment = 1 + factor_signal * factor_strength
        
        # 3. 舆情塔提供短期情绪调整 - 增强版 (影响前 5 天)
        sentiment_strength = 0.04 * sentiment_conf  # 最大 4% (原 2.5%) - 增强舆情影响
        
        # 4. 融合价格预测
        fused_prices = price_forecast.copy()
        
        # 应用因子和情绪调整 (随时间衰减 + 置信度加权)
        for i in range(len(fused_prices)):
            # 时间衰减：第 1 天 100%, 第 5 天 20%
            time_decay = max(0.2, 1 - i * 0.2)
            
            # 因子调整 (全周期，衰减较慢)
            factor_decay = time_decay ** 0.5  # 平方根衰减更慢
            factor_adj = 1 + (factor_adjustment - 1) * factor_decay
            
            # 情绪调整 (增强版 - 前 5 天有效，衰减更慢)
            sentiment_decay = max(0, 1 - i * 0.20)  # 5 天后归零 (原 3 天)
            sentiment_adj = 1 + sentiment_signal * sentiment_strength * sentiment_decay
            
            # 综合调整
            fused_prices[i] *= factor_adj * sentiment_adj
        
        # 5. 计算融合置信度 - 增强版 (使用动态权重)
        # 如果四塔方向一致，大幅提高置信度
        directions = [
            1 if sequence_pred[-1] > current_price else -1,
            1 if factor_signal > 0 else -1,
            1 if sentiment_signal > 0 else -1,
            1 if transformer_signal > 0 else -1
        ]
        agreement = sum(directions) / len(directions)  # -1 到 1
        agreement_bonus = max(0, agreement) * 0.25  # 提高一致奖励 (四塔一致性更珍贵)
        
        fused_confidence = (
            sequence_conf * adjusted_weights['sequence'] +
            factor_conf * adjusted_weights['factor'] +
            sentiment_conf * adjusted_weights['sentiment'] +
            transformer_conf * adjusted_weights['transformer']
        ) * (1 + agreement_bonus)
        fused_confidence = min(fused_confidence, 0.95)  # 提高上限 0.75→0.95
        
        # 6. 计算综合得分 - 考虑置信度加权
        expected_return = (fused_prices[-1] - current_price) / current_price
        fused_score = np.clip(expected_return * 10 * fused_confidence, -1, 1)
        
        return fused_prices, fused_confidence, fused_score
    
    def generate_signal(self, fused_score: float, confidence: float, 
                       threshold: float = 0.02) -> str:
        """
        生成交易信号
        
        Args:
            fused_score: 融合得分 (-1 到 1)
            confidence: 置信度 (0 到 1)
            threshold: 触发阈值
            
        Returns:
            signal: BUY/HOLD/SELL
        """
        # 置信度调整阈值 - 降低门槛
        adjusted_threshold = threshold / max(confidence, 0.4)
        
        if fused_score > adjusted_threshold:
            return "BUY"
        elif fused_score < -adjusted_threshold:
            return "SELL"
        else:
            return "HOLD"
    
    def predict(self,
                sequence_tower,
                factor_tower,
                sentiment_tower,
                transformer_tower=None,
                price_df=None,
                news_list: Optional[list] = None) -> PredictionResult:
        """
        完整预测流程 (四塔融合)
        
        Args:
            sequence_tower: 时序塔实例
            factor_tower: 因子塔实例
            sentiment_tower: 舆情塔实例
            transformer_tower: Transformer 塔实例 (可选)
            price_df: 价格数据 DataFrame
            news_list: 新闻列表
            
        Returns:
            PredictionResult
        """
        symbol = price_df.get('symbol', 'UNKNOWN') if price_df is not None else 'UNKNOWN'
        if hasattr(symbol, 'iloc'):
            symbol = symbol.iloc[-1] if len(symbol) > 0 else 'UNKNOWN'
        current_price = price_df['close'].iloc[-1] if price_df is not None else 0.0
        
        # 1. 时序塔预测
        seq_pred, seq_conf = sequence_tower.predict(price_df)
        
        # 2. 因子塔预测
        factor_sig, factor_contrib, factor_conf = factor_tower.predict(price_df)
        
        # 3. 舆情塔预测
        if news_list is None:
            news_list = []
        sent_sig, sent_analysis, sent_conf = sentiment_tower.predict(news_list)
        
        # 4. Transformer 塔预测 (新增)
        transformer_sig = 0.0
        transformer_conf = 0.5
        transformer_attn = {}
        
        if transformer_tower is not None and price_df is not None:
            try:
                # 从 symbol 推断股票代码
                symbol_str = str(symbol)
                if not symbol_str.startswith(('sh', 'sz', 'hk', 'gb_')):
                    # 尝试转换为标准格式
                    if len(symbol_str) == 6:
                        symbol_str = 'sz' + symbol_str  # 默认 A 股
                
                tf_result = transformer_tower.analyze(symbol_str, days=60)
                
                if tf_result.get('status') == 'success':
                    analysis = tf_result.get('analysis', {})
                    # 将信号转换为 -1 到 1
                    signal_map = {'bullish': 1.0, 'bearish': -1.0, 'neutral': 0.0}
                    transformer_sig = signal_map.get(analysis.get('signal', 'neutral'), 0.0)
                    transformer_conf = analysis.get('confidence', 0.5)
                    transformer_attn = analysis.get('attention_summary', {})
                    
                    print(f"🧠 Transformer 塔：{analysis.get('signal', 'neutral')} "
                          f"(置信度：{transformer_conf:.1%}, 趋势强度：{analysis.get('trend_strength', 0):+.2f}%)")
            except Exception as e:
                print(f"⚠️ Transformer 塔分析失败：{e}")
        
        # 5. 融合（四塔融合）
        fused_prices, fused_conf, fused_score = self.fuse(
            sequence_pred=seq_pred,
            sequence_conf=seq_conf,
            factor_signal=factor_sig,
            factor_conf=factor_conf,
            sentiment_signal=sent_sig,
            sentiment_conf=sent_conf,
            current_price=current_price,
            price_df=price_df,
            transformer_signal=transformer_sig,
            transformer_conf=transformer_conf,
            transformer_attention=transformer_attn
        )
        
        # 5.5 LSTM → SVR 两阶段修正
        try:
            from src.lstm_svr import LSTM_SVR_Ensemble
            _svr = LSTM_SVR_Ensemble()
            if price_df is not None and len(price_df) >= 50:
                hist = price_df.copy().reset_index(drop=True)
                closes = hist['close'].values
                n_train = min(40, len(closes) - 5)
                if n_train > 20:
                    # 用简化方法：直接用最近价格模拟 "LSTM 预测" 序列
                    lstm_sim = np.array([closes[max(0,i-5)] for i in range(len(closes))])
                    train_result = _svr.train(hist, lstm_sim, validation_split=0.2)
                    if train_result.get('trained'):
                        corrected, mag = _svr.correct(fused_prices, hist.tail(20).copy())
                        if mag < 0.5:
                            fused_prices = corrected
                            print(f"✅ LSTM→SVR: val_MAE={train_result.get('val_mae',0):.2f}, val_R2={train_result.get('val_r2',0):.3f}, 修正幅度={mag*100:.1f}%")
        except Exception as e:
            print(f"⚠️ SVR 修正跳过: {e}")
        
        # 6. 生成信号
        signal = self.generate_signal(fused_score, fused_conf)
        
        # 7. 计算预期收益率
        predicted_returns = (fused_prices - current_price) / current_price
        
        return PredictionResult(
            symbol=symbol,
            current_price=current_price,
            predicted_prices=fused_prices,
            predicted_returns=predicted_returns,
            signal=signal,
            confidence=fused_conf,
            sequence_prediction=seq_pred,
            sequence_confidence=seq_conf,
            factor_signal=factor_sig,
            factor_contributions=factor_contrib,
            sentiment_signal=sent_sig,
            sentiment_analysis=sent_analysis,
            transformer_signal=transformer_sig,
            transformer_attention=transformer_attn,
            fused_score=fused_score
        )
