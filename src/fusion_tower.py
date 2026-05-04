#!/usr/bin/env python3
"""
三塔融合架构 - 技术塔 + 情绪塔 + 基本面塔

融合三个维度的分析结果，生成综合交易信号。
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path


class FusionTower:
    """三塔融合分析器"""
    
    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent
        
        # 三塔权重（可根据市场状态动态调整）
        self.weights = {
            'technical': 0.40,   # 技术面 40%
            'sentiment': 0.35,   # 情绪面 35%
            'fundamental': 0.25  # 基本面 25%
        }
        
        # 市场状态权重调整规则
        self.market_state_adjustments = {
            'bull': {      # 牛市
                'technical': 0.35,
                'sentiment': 0.40,  # 牛市情绪更重要
                'fundamental': 0.25
            },
            'bear': {      # 熊市
                'technical': 0.45,  # 熊市技术面更重要
                'sentiment': 0.25,
                'fundamental': 0.30
            },
            '震荡': {
                'technical': 0.50,  # 震荡市技术面最重要
                'sentiment': 0.25,
                'fundamental': 0.25
            }
        }
    
    def load_technical_analysis(self, symbol: str) -> Optional[Dict]:
        """加载技术分析结果"""
        tech_file = self.data_dir / 'data' / f'{symbol}_technical.json'
        if tech_file.exists():
            with open(tech_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def load_sentiment_analysis(self, symbol: str) -> Optional[Dict]:
        """加载情绪分析结果"""
        sentiment_file = self.data_dir / 'data' / f'{symbol}_sentiment.json'
        if sentiment_file.exists():
            with open(sentiment_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def load_fundamental_analysis(self, symbol: str) -> Optional[Dict]:
        """加载基本面分析结果"""
        fundamental_file = self.data_dir / 'data' / f'{symbol}_fundamental.json'
        if fundamental_file.exists():
            with open(fundamental_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def detect_market_state(self, symbol: str, tech_data: Dict = None) -> str:
        """
        检测市场状态
        
        Returns:
            'bull' | 'bear' | '震荡'
        """
        if tech_data:
            # 根据均线判断
            ma_data = tech_data.get('ma', {})
            if ma_data.get('signal') in ['strong_bullish', 'golden_cross']:
                return 'bull'
            elif ma_data.get('signal') in ['strong_bearish', 'death_cross']:
                return 'bear'
        
        # 默认震荡市
        return '震荡'
    
    def adjust_weights(self, market_state: str) -> Dict:
        """根据市场状态调整权重"""
        if market_state in self.market_state_adjustments:
            return self.market_state_adjustments[market_state]
        return self.weights
    
    def calculate_confidence(self, components: Dict) -> float:
        """
        计算置信度
        
        基于：
        1. 三塔一致性
        2. 各塔置信度
        3. 数据完整性
        """
        scores = []
        confidences = []
        
        # 收集各塔得分和置信度
        for tower_name, data in components.items():
            if data and data.get('score') is not None:
                scores.append(data['score'])
                confidences.append(data.get('confidence', 0.5))
        
        if len(scores) < 2:
            return 0.3  # 数据不足，置信度低
        
        # 一致性检测（三塔方向是否一致）
        positive_count = sum(1 for s in scores if s > 0.1)
        negative_count = sum(1 for s in scores if s < -0.1)
        
        if positive_count == len(scores) or negative_count == len(scores):
            consistency = 1.0  # 完全一致
        elif positive_count == 0 or negative_count == 0:
            consistency = 0.7  # 部分一致
        else:
            consistency = 0.4  # 分歧
        
        # 平均置信度
        avg_confidence = sum(confidences) / len(confidences)
        
        # 综合置信度
        final_confidence = avg_confidence * 0.6 + consistency * 0.4
        
        return min(1.0, max(0.0, final_confidence))
    
    def generate_signal(self, composite_score: float, confidence: float, 
                       components: Dict) -> Dict:
        """
        生成最终交易信号
        
        Args:
            composite_score: 综合得分 (-1.0 ~ 1.0)
            confidence: 置信度 (0.0 ~ 1.0)
            components: 各塔详细数据
        
        Returns:
            交易信号字典
        """
        # 基础信号判断
        if composite_score > 0.5:
            signal = 'strong_buy'
            action = '强烈建议买入'
            strength = 'strong'
        elif composite_score > 0.2:
            signal = 'buy'
            action = '建议买入'
            strength = 'medium'
        elif composite_score > 0.05:
            signal = 'weak_buy'
            action = '谨慎买入'
            strength = 'weak'
        elif composite_score > -0.05:
            signal = 'hold'
            action = '持有/观望'
            strength = 'neutral'
        elif composite_score > -0.2:
            signal = 'weak_sell'
            action = '谨慎卖出'
            strength = 'weak'
        elif composite_score > -0.5:
            signal = 'sell'
            action = '建议卖出'
            strength = 'medium'
        else:
            signal = 'strong_sell'
            action = '强烈建议卖出'
            strength = 'strong'
        
        # 置信度调整信号强度
        if confidence < 0.4:
            strength = 'weak'
            action = f"低置信度 - {action}"
        
        # 检测反转信号
        reversal = self._detect_reversal(components)
        if reversal:
            signal = f"reversal_{signal}"
            action = f"⚠️ 反转信号：{action}"
        
        # 生成推理依据
        reasoning = self._generate_reasoning(composite_score, confidence, components)
        
        return {
            'signal': signal,
            'action': action,
            'strength': strength,
            'confidence': round(confidence, 4),
            'composite_score': round(composite_score, 4),
            'reasoning': reasoning,
            'components': {
                'technical': components.get('technical', {}).get('score', 0),
                'sentiment': components.get('sentiment', {}).get('score', 0),
                'fundamental': components.get('fundamental', {}).get('score', 0)
            },
            'weights': self.weights.copy(),
            'timestamp': datetime.now().isoformat()
        }
    
    def _detect_reversal(self, components: Dict) -> bool:
        """检测反转信号"""
        # 检查情绪动量是否与技术面背离
        sentiment = components.get('sentiment', {})
        technical = components.get('technical', {})
        
        if not sentiment or not technical:
            return False
        
        sentiment_momentum = sentiment.get('momentum_detail', {})
        tech_signal = technical.get('signal', '')
        
        # 底部反转：技术面看空但情绪动量加速看多
        if tech_signal in ['strong_bearish', 'death_cross']:
            if sentiment_momentum.get('signal') == 'accelerating_bullish':
                return True
        
        # 顶部反转：技术面看多但情绪动量加速看空
        if tech_signal in ['strong_bullish', 'golden_cross']:
            if sentiment_momentum.get('signal') == 'accelerating_bearish':
                return True
        
        return False
    
    def _generate_reasoning(self, composite_score: float, confidence: float, 
                           components: Dict) -> List[str]:
        """生成推理依据列表"""
        reasons = []
        
        # 综合得分说明
        if composite_score > 0.3:
            reasons.append(f"综合得分强烈看多 ({composite_score:+.4f})")
        elif composite_score > 0:
            reasons.append(f"综合得分看多 ({composite_score:+.4f})")
        elif composite_score > -0.3:
            reasons.append(f"综合得分看空 ({composite_score:+.4f})")
        else:
            reasons.append(f"综合得分强烈看空 ({composite_score:+.4f})")
        
        # 置信度说明
        if confidence > 0.8:
            reasons.append("三塔高度一致，置信度极高")
        elif confidence > 0.6:
            reasons.append("三塔方向基本一致，置信度较高")
        elif confidence > 0.4:
            reasons.append("三塔存在分歧，置信度中等")
        else:
            reasons.append("三塔分歧较大，置信度较低")
        
        # 各塔贡献
        tech = components.get('technical', {})
        if tech:
            tech_score = tech.get('score', 0)
            if tech_score > 0.3:
                reasons.append(f"技术面强烈看多 ({tech_score:+.4f})")
            elif tech_score > 0:
                reasons.append(f"技术面看多 ({tech_score:+.4f})")
            elif tech_score > -0.3:
                reasons.append(f"技术面看空 ({tech_score:+.4f})")
            else:
                reasons.append(f"技术面强烈看空 ({tech_score:+.4f})")
        
        sentiment = components.get('sentiment', {})
        if sentiment:
            sent_score = sentiment.get('composite_score', 0)
            if sent_score > 0.3:
                reasons.append(f"情绪面强烈看多 ({sent_score:+.4f})")
            elif sent_score > 0:
                reasons.append(f"情绪面看多 ({sent_score:+.4f})")
            elif sent_score > -0.3:
                reasons.append(f"情绪面看空 ({sent_score:+.4f})")
            else:
                reasons.append(f"情绪面强烈看空 ({sent_score:+.4f})")
        
        return reasons
    
    def analyze(self, symbol: str, quote: Dict = None, 
               tech_data: Dict = None, sentiment_data: Dict = None,
               fundamental_data: Dict = None) -> Dict:
        """
        三塔融合分析
        
        Args:
            symbol: 股票代码
            quote: 实时行情
            tech_data: 技术分析数据（可选，不提供则尝试从文件加载）
            sentiment_data: 情绪分析数据（可选）
            fundamental_data: 基本面数据（可选）
        
        Returns:
            融合分析结果
        """
        # 加载数据（如果未提供）
        if tech_data is None:
            tech_data = self.load_technical_analysis(symbol) or {}
        if sentiment_data is None:
            sentiment_data = self.load_sentiment_analysis(symbol) or {}
        if fundamental_data is None:
            fundamental_data = self.load_fundamental_analysis(symbol) or {}
        
        # 检测市场状态
        market_state = self.detect_market_state(symbol, tech_data)
        
        # 调整权重
        adjusted_weights = self.adjust_weights(market_state)
        self.weights = adjusted_weights
        
        # 收集各塔得分
        components = {}
        
        # 技术塔
        if tech_data:
            components['technical'] = {
                'score': tech_data.get('score', 0),
                'confidence': tech_data.get('confidence', 0.5),
                'signal': tech_data.get('signal', 'unknown')
            }
        
        # 情绪塔
        if sentiment_data:
            components['sentiment'] = {
                'score': sentiment_data.get('composite_score', 0),
                'confidence': sentiment_data.get('confidence', 0.5),
                'signal': sentiment_data.get('signal', 'unknown'),
                'momentum_detail': sentiment_data.get('momentum_detail', {})
            }
        
        # 基本面塔（简化版，待完善）
        if fundamental_data:
            components['fundamental'] = {
                'score': fundamental_data.get('score', 0),
                'confidence': fundamental_data.get('confidence', 0.5)
            }
        else:
            # 如果没有基本面数据，使用中性值
            components['fundamental'] = {
                'score': 0,
                'confidence': 0.3
            }
        
        # 计算加权综合得分
        composite_score = 0
        total_weight = 0
        
        for tower_name, weight in self.weights.items():
            if tower_name in components:
                score = components[tower_name].get('score', 0)
                composite_score += score * weight
                total_weight += weight
        
        if total_weight > 0:
            composite_score /= total_weight
        
        # 计算置信度
        confidence = self.calculate_confidence(components)
        
        # 生成交易信号
        signal_result = self.generate_signal(composite_score, confidence, components)
        
        # 添加市场状态信息
        signal_result['market_state'] = market_state
        signal_result['adjusted_weights'] = adjusted_weights
        
        return signal_result
    
    def save_fusion_result(self, symbol: str, result: Dict):
        """保存融合分析结果"""
        output_file = self.data_dir / 'data' / f'{symbol}_fusion.json'
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    # 测试
    fusion = FusionTower()
    result = fusion.analyze('sh600519')
    print(json.dumps(result, ensure_ascii=False, indent=2))
