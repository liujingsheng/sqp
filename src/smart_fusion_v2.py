#!/usr/bin/env python3
"""
股票量化预测系统 - 智能融合模型 v2
优化点:
1. 动态权重调整 (根据市场状态)
2. 板块特性识别 (白酒/科技/金融等)
3. 情绪权重自适应
4. 置信度校准
5. 止损/止盈信号
"""

import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime


class SmartFusionModel:
    """智能融合模型 v2"""
    
    # 板块分类
    SECTOR_MAP = {
        '白酒': ['600519.SH', '000858.SZ', '000568.SZ', '002304.SZ'],
        '科技': ['00700.HK', '300750.SZ', '002415.SZ', '600271.SH'],
        '金融': ['601318.SH', '600036.SH', '601166.SH', '600000.SH'],
        '消费': ['000333.SZ', '000651.SZ', '600887.SH'],
        '医药': ['000538.SZ', '300122.SZ', '600276.SH'],
    }
    
    # 板块特性配置
    SECTOR_CONFIG = {
        '白酒': {
            'sentiment_weight': 0.45,    # 白酒受情绪/政策影响大
            'momentum_weight': 0.35,     # 动量效应强
            'value_weight': 0.10,        # 估值参考性弱
            'quality_weight': 0.10,
        },
        '科技': {
            'sentiment_weight': 0.30,
            'momentum_weight': 0.40,     # 科技股动量强
            'value_weight': 0.15,
            'quality_weight': 0.15,
        },
        '金融': {
            'sentiment_weight': 0.15,    # 金融股相对稳定
            'momentum_weight': 0.25,
            'value_weight': 0.35,        # 估值重要
            'quality_weight': 0.25,
        },
        'default': {
            'sentiment_weight': 0.25,
            'momentum_weight': 0.30,
            'value_weight': 0.25,
            'quality_weight': 0.20,
        }
    }
    
    def __init__(self):
        self.default_weights = {
            'sequence': 0.45,
            'factor': 0.35,
            'sentiment': 0.20,
        }
    
    def detect_sector(self, symbol: str) -> str:
        """检测股票所属板块"""
        for sector, symbols in self.SECTOR_MAP.items():
            if symbol in symbols:
                return sector
        return 'default'
    
    def get_sector_weights(self, symbol: str) -> Dict:
        """获取板块特定权重"""
        sector = self.detect_sector(symbol)
        return self.SECTOR_CONFIG.get(sector, self.SECTOR_CONFIG['default'])
    
    def calculate_dynamic_weights(self, 
                                   seq_conf: float, 
                                   factor_conf: float,
                                   sentiment: float,
                                   volatility: float = 0.0) -> Dict:
        """
        动态计算融合权重
        
        Args:
            seq_conf: 时序置信度
            factor_conf: 因子置信度
            sentiment: 情绪分数 (-1 to 1)
            volatility: 波动率 (可选)
        
        Returns:
            动态权重字典
        """
        weights = self.default_weights.copy()
        
        # 规则 1: 如果时序置信度很高 (>0.85),增加时序权重
        if seq_conf > 0.85:
            weights['sequence'] = min(0.60, weights['sequence'] + 0.10)
            weights['factor'] = max(0.20, weights['factor'] - 0.05)
            weights['sentiment'] = max(0.15, weights['sentiment'] - 0.05)
        
        # 规则 2: 如果情绪极端 (>0.5 或 <-0.5),增加情绪权重
        if abs(sentiment) > 0.5:
            sentiment_boost = min(0.15, abs(sentiment) * 0.25)
            weights['sentiment'] = min(0.40, weights['sentiment'] + sentiment_boost)
            weights['sequence'] = max(0.25, weights['sequence'] - sentiment_boost * 0.6)
            weights['factor'] = max(0.15, weights['factor'] - sentiment_boost * 0.4)
        
        # 规则 3: 如果因子置信度低 (<0.5),降低因子权重
        if factor_conf < 0.5:
            factor_reduction = 0.10
            weights['factor'] = max(0.15, weights['factor'] - factor_reduction)
            weights['sequence'] = min(0.55, weights['sequence'] + factor_reduction * 0.6)
            weights['sentiment'] = min(0.35, weights['sentiment'] + factor_reduction * 0.4)
        
        # 归一化确保总和为 1
        total = weights['sequence'] + weights['factor'] + weights['sentiment']
        weights = {k: v / total for k, v in weights.items()}
        
        return weights
    
    def fuse(self, 
             seq_pred: List[float], 
             seq_conf: float,
             factor_signal: float,
             factor_conf: float,
             sentiment: float,
             sentiment_conf: float = 0.5,
             current_price: float = 0,
             symbol: str = '',
             volatility: float = 0.0) -> Tuple[List[float], float, float]:
        """
        智能融合预测
        
        Returns:
            (fused_pred, fused_conf, fused_score)
        """
        # 1. 获取动态权重
        dynamic_weights = self.calculate_dynamic_weights(
            seq_conf, factor_conf, sentiment, volatility
        )
        
        # 2. 如果是特定板块，应用板块权重调整
        if symbol:
            sector_weights = self.get_sector_weights(symbol)
            # 板块权重主要影响因子预测部分
            dynamic_weights['factor'] *= (1 + sector_weights.get('momentum_weight', 0.3) - 0.25)
        
        # 3. 计算融合预测
        # 时序预测 (价格序列)
        seq_array = np.array(seq_pred)
        
        # 因子预测 (转换为价格变化率)
        # factor_signal: -1 to 1, 转换为预期涨跌幅
        factor_return = factor_signal * 0.03  # 假设因子信号对应最大 3% 日涨跌
        
        # 情绪预测 (转换为价格变化率)
        sentiment_return = sentiment * 0.02  # 情绪对应最大 2% 影响
        
        # 融合价格预测
        if current_price > 0:
            # 基于当前价格计算预期价格
            seq_return = (seq_array[-1] - current_price) / current_price if len(seq_array) > 0 else 0
            
            fused_return = (
                dynamic_weights['sequence'] * seq_return +
                dynamic_weights['factor'] * factor_return +
                dynamic_weights['sentiment'] * sentiment_return
            )
            
            fused_pred = current_price * (1 + fused_return)
            fused_pred_array = [current_price * (1 + fused_return * (i + 1) / len(seq_pred)) 
                               for i in range(len(seq_pred))]
        else:
            fused_pred_array = seq_array.tolist()
            fused_pred = seq_array[-1] if len(seq_array) > 0 else 0
        
        # 4. 计算融合置信度
        # 加权平均置信度 + 一致性奖励
        base_conf = (
            dynamic_weights['sequence'] * seq_conf +
            dynamic_weights['factor'] * factor_conf +
            dynamic_weights['sentiment'] * sentiment_conf
        )
        
        # 一致性检查：如果三个信号方向一致，增加置信度
        seq_direction = 1 if seq_array[-1] > current_price else -1 if current_price > 0 else 0
        factor_direction = 1 if factor_signal > 0 else -1 if factor_signal < 0 else 0
        sentiment_direction = 1 if sentiment > 0 else -1 if sentiment < 0 else 0
        
        agreement = sum([
            seq_direction == factor_direction if seq_direction != 0 and factor_direction != 0 else 0,
            seq_direction == sentiment_direction if seq_direction != 0 and sentiment_direction != 0 else 0,
            factor_direction == sentiment_direction if factor_direction != 0 and sentiment_direction != 0 else 0,
        ]) / 3  # 0 to 1
        
        # 一致性奖励 (最多 +0.15)
        consistency_bonus = agreement * 0.15
        
        # 置信度校准 (避免过高估计)
        calibrated_conf = min(0.95, base_conf + consistency_bonus)
        
        # 5. 计算融合得分 (-1 to 1)
        fused_score = (
            dynamic_weights['sequence'] * (2 * seq_conf - 1) +
            dynamic_weights['factor'] * factor_signal +
            dynamic_weights['sentiment'] * sentiment
        )
        
        return fused_pred_array, calibrated_conf, fused_score
    
    def generate_signals(self, 
                         fused_pred: float, 
                         current_price: float,
                         confidence: float,
                         stop_loss_pct: float = 0.05,
                         take_profit_pct: float = 0.10) -> Dict:
        """
        生成交易信号
        
        Args:
            fused_pred: 融合预测价格
            current_price: 当前价格
            confidence: 置信度
            stop_loss_pct: 止损百分比
            take_profit_pct: 止盈百分比
        
        Returns:
            交易信号字典
        """
        expected_return = (fused_pred - current_price) / current_price
        
        # 基础信号
        if expected_return > 0.02:  # 预期涨幅>2%
            signal = 'BUY'
        elif expected_return < -0.02:  # 预期跌幅>2%
            signal = 'SELL'
        else:
            signal = 'HOLD'
        
        # 置信度过滤
        if confidence < 0.6:
            signal = 'HOLD'  # 置信度低时不操作
        
        # 止损/止盈位
        stop_loss = current_price * (1 - stop_loss_pct)
        take_profit = current_price * (1 + take_profit_pct)
        
        return {
            'signal': signal,
            'expected_return': expected_return * 100,
            'confidence': confidence,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'risk_reward': (take_profit_pct / stop_loss_pct) if expected_return > 0 else 0,
        }


def test_smart_fusion():
    """测试智能融合模型"""
    print("🧪 测试智能融合模型 v2")
    print("=" * 60)
    
    model = SmartFusionModel()
    
    # 测试不同板块
    test_cases = [
        ('600519.SH', '贵州茅台', '白酒'),
        ('00700.HK', '腾讯控股', '科技'),
        ('601318.SH', '中国平安', '金融'),
        ('UNKNOWN', '未知股票', 'default'),
    ]
    
    for symbol, name, expected_sector in test_cases:
        sector = model.detect_sector(symbol)
        weights = model.get_sector_weights(symbol)
        
        print(f"\n{symbol} ({name}):")
        print(f"  板块：{sector} (预期：{expected_sector}) {'✅' if sector == expected_sector else '❌'}")
        print(f"  权重配置:")
        for k, v in weights.items():
            print(f"    {k}: {v:.2f}")
    
    # 测试动态权重
    print(f"\n\n📊 动态权重测试:")
    print("-" * 60)
    
    scenarios = [
        ("高置信度", 0.90, 0.70, 0.2, 0.02),
        ("极端情绪", 0.70, 0.60, 0.7, 0.03),
        ("低因子置信", 0.75, 0.40, 0.1, 0.02),
        ("正常情况", 0.75, 0.65, 0.1, 0.02),
    ]
    
    for name, seq_conf, factor_conf, sentiment, vol in scenarios:
        weights = model.calculate_dynamic_weights(seq_conf, factor_conf, sentiment, vol)
        print(f"\n{name}:")
        print(f"  输入：seq_conf={seq_conf}, factor_conf={factor_conf}, sentiment={sentiment}")
        print(f"  输出：{weights}")
    
    # 测试融合预测
    print(f"\n\n🎯 融合预测测试:")
    print("-" * 60)
    
    seq_pred = [100, 101, 102, 103, 104]
    current_price = 100
    
    result = model.fuse(
        seq_pred=seq_pred,
        seq_conf=0.85,
        factor_signal=0.3,
        factor_conf=0.70,
        sentiment=0.5,
        sentiment_conf=0.6,
        current_price=current_price,
        symbol='600519.SH'
    )
    
    print(f"时序预测：{seq_pred}")
    print(f"当前价格：{current_price}")
    print(f"融合结果：{result[0][-1]:.2f}")
    print(f"融合置信度：{result[1]:.2f}")
    print(f"融合得分：{result[2]:.3f}")
    
    # 测试交易信号
    signals = model.generate_signals(result[0][-1], current_price, result[1])
    print(f"\n交易信号:")
    for k, v in signals.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}" if 'loss' in k or 'profit' in k or 'return' in k else f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")


if __name__ == '__main__':
    test_smart_fusion()
