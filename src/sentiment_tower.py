#!/usr/bin/env python3
"""
情绪分析塔 - Phase 2 核心模块
实现情绪动量分析、消息面重要性分级、社交媒体情绪
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import re


class SentimentTower:
    """
    情绪分析塔
    三层结构：
    1. 基础层：新闻情绪评分
    2. 中间层：情绪动量分析
    3. 顶层：综合情绪指数
    """
    
    # 利好关键词
    POSITIVE_KEYWORDS = [
        '利好', '增长', '上涨', '突破', '创新高', '业绩大增', '扭亏为盈',
        '重组', '并购', '分红', '回购', '中标', '签约', '订单', '产能扩张',
        '技术突破', '专利', '新产品', '市场份额', '行业龙头', '政策扶持',
        '补贴', '减税', '降息', '降准', '刺激', '复苏', '回暖', '强劲',
        '超预期', '预增', '预盈', '大增', '飙升', '暴涨', '涨停', '主力流入'
    ]
    
    # 利空关键词
    NEGATIVE_KEYWORDS = [
        '利空', '下滑', '下跌', '跌破', '新低', '业绩下滑', '亏损', '巨亏',
        '减持', '抛售', '违约', '债务危机', '诉讼', '处罚', '调查', '退市',
        '停产', '裁员', '破产', '重组失败', '订单取消', '产能过剩', '价格战',
        '政策收紧', '加息', '通胀', '衰退', '疲软', '低迷', '不及预期',
        '预亏', '预减', '大减', '暴跌', '跌停', '主力流出', '爆仓', '穿仓'
    ]
    
    # 高重要性关键词（权重更高）
    HIGH_IMPACT_KEYWORDS = [
        '业绩', '财报', '重组', '并购', '退市', '破产', '调查', '处罚',
        '专利', '技术突破', '政策', '利率', '央行', 'GDP', 'CPI',
        '涨停', '跌停', '爆仓', '违约', '债务危机'
    ]
    
    def __init__(self):
        self.sentiment_history = []
        self.news_cache = []
    
    def predict(self, news_items: List[Dict]) -> Tuple[float, Dict, float]:
        """
        融合模型兼容接口 - 预测情绪信号
        
        Args:
            news_items: 新闻列表
            
        Returns:
            (signal, analysis, confidence)
            signal: -1 到 1 的情绪信号
            analysis: 分析详情字典
            confidence: 0 到 1 的置信度
        """
        result = self.analyze_news_sentiment(news_items)
        signal = result.get('overall_score', 0)
        confidence = min(abs(signal) + 0.3, 0.85)
        return signal, result, confidence
    
    def analyze_news_sentiment(self, news_items: List[Dict]) -> Dict[str, float]:
        """
        分析新闻情绪
        
        Args:
            news_items: 新闻列表，每项包含 {title, content, source, time}
            
        Returns:
            情绪指标字典
        """
        if not news_items:
            return self._empty_sentiment()
        
        # 1. 逐条分析新闻情绪
        sentiment_scores = []
        importance_scores = []
        
        for news in news_items:
            title = news.get('title', '')
            content = news.get('content', '')
            text = f"{title} {content}"
            
            # 基础情绪评分
            score = self._score_sentiment(text)
            sentiment_scores.append(score)
            
            # 重要性评分
            importance = self._score_importance(text)
            importance_scores.append(importance)
        
        # 2. 计算综合情绪指标
        sentiment_array = np.array(sentiment_scores)
        importance_array = np.array(importance_scores)
        
        # 加权情绪（重要性高的新闻权重更大）
        weighted_sentiment = np.average(sentiment_array, weights=importance_array + 0.1)
        
        # 情绪极性分布
        positive_count = np.sum(sentiment_array > 0.3)
        negative_count = np.sum(sentiment_array < -0.3)
        neutral_count = len(sentiment_array) - positive_count - negative_count
        
        # 情绪强度
        sentiment_intensity = np.mean(np.abs(sentiment_array))
        
        # 情绪一致性（标准差越小越一致）
        sentiment_consistency = 1 - min(1, np.std(sentiment_array))
        
        return {
            'sentiment_score': float(weighted_sentiment),  # -1 到 1
            'sentiment_intensity': float(sentiment_intensity),  # 0 到 1
            'sentiment_consistency': float(sentiment_consistency),  # 0 到 1
            'positive_ratio': float(positive_count / len(news_items)),
            'negative_ratio': float(negative_count / len(news_items)),
            'neutral_ratio': float(neutral_count / len(news_items)),
            'avg_importance': float(np.mean(importance_array)),
            'total_news': len(news_items)
        }
    
    def _score_sentiment(self, text: str) -> float:
        """
        给文本打分（-1 到 1）
        """
        text_lower = text.lower()
        
        positive_matches = sum(1 for kw in self.POSITIVE_KEYWORDS if kw in text_lower)
        negative_matches = sum(1 for kw in self.NEGATIVE_KEYWORDS if kw in text_lower)
        
        total = positive_matches + negative_matches
        if total == 0:
            return 0.0
        
        # 计算净情绪
        net_score = (positive_matches - negative_matches) / total
        
        # 考虑程度词强化
        intensifiers = ['大幅', '显著', '强烈', '急剧', '暴涨', '暴跌', '巨幅']
        for intensifier in intensifiers:
            if intensifier in text_lower:
                net_score *= 1.3  # 强化 30%
        
        return max(-1, min(1, net_score))
    
    def _score_importance(self, text: str) -> float:
        """
        给新闻重要性打分（0 到 1）
        """
        text_lower = text.lower()
        
        # 高重要性关键词匹配
        high_impact_matches = sum(1 for kw in self.HIGH_IMPACT_KEYWORDS if kw in text_lower)
        
        # 来源权重
        source = text.split('\n')[0] if '\n' in text else ''
        source_weight = 1.0
        if any(s in text_lower for s in ['财联社', '东方财富', '新浪', '腾讯']):
            source_weight = 1.2
        
        # 标题长度（重要新闻通常标题更具体）
        title_len_weight = min(1.5, len(text.split('\n')[0]) / 20) if '\n' in text else 1.0
        
        # 计算重要性
        base_score = min(1.0, high_impact_matches / 3)
        final_score = base_score * source_weight * title_len_weight
        
        return min(1.0, final_score)
    
    def calculate_sentiment_momentum(self, historical_sentiment: List[Dict]) -> Dict[str, float]:
        """
        计算情绪动量
        
        Args:
            historical_sentiment: 历史情绪数据列表，每项包含 {date, sentiment_score}
            
        Returns:
            情绪动量指标
        """
        if len(historical_sentiment) < 2:
            return {
                'sentiment_momentum': 0.0,
                'sentiment_acceleration': 0.0,
                'sentiment_trend': 0.0
            }
        
        # 按时间排序
        sorted_data = sorted(historical_sentiment, key=lambda x: x.get('date', ''))
        scores = [item['sentiment_score'] for item in sorted_data[-10:]]  # 最近 10 期
        
        if len(scores) < 2:
            return {
                'sentiment_momentum': 0.0,
                'sentiment_acceleration': 0.0,
                'sentiment_trend': 0.0
            }
        
        # 情绪动量（一阶导数）
        momentum = scores[-1] - scores[0]
        
        # 情绪加速度（二阶导数）
        if len(scores) >= 3:
            prev_momentum = scores[len(scores)//2] - scores[0]
            acceleration = momentum - prev_momentum
        else:
            acceleration = 0
        
        # 情绪趋势（线性回归斜率）
        x = np.arange(len(scores))
        if len(x) >= 2:
            slope = np.polyfit(x, scores, 1)[0]
            trend = slope * len(scores)  # 标准化
        else:
            trend = 0
        
        return {
            'sentiment_momentum': float(momentum),
            'sentiment_acceleration': float(acceleration),
            'sentiment_trend': float(trend)
        }
    
    def calculate_market_sentiment_index(self, sentiment_data: Dict, momentum_data: Dict) -> float:
        """
        计算综合市场情绪指数
        
        综合基础情绪、动量、一致性等因素
        """
        # 基础情绪（权重 40%）
        base_score = sentiment_data.get('sentiment_score', 0) * 0.4
        
        # 情绪动量（权重 25%）
        momentum_score = np.clip(momentum_data.get('sentiment_momentum', 0), -1, 1) * 0.25
        
        # 情绪趋势（权重 20%）
        trend_score = np.clip(momentum_data.get('sentiment_trend', 0), -1, 1) * 0.2
        
        # 情绪一致性（权重 15%）
        consistency_score = (sentiment_data.get('sentiment_consistency', 0.5) - 0.5) * 0.3
        
        # 综合指数
        total_index = base_score + momentum_score + trend_score + consistency_score
        
        return float(np.clip(total_index, -1, 1))
    
    def _empty_sentiment(self) -> Dict[str, float]:
        """返回空情绪指标"""
        return {
            'sentiment_score': 0.0,
            'sentiment_intensity': 0.0,
            'sentiment_consistency': 0.0,
            'positive_ratio': 0.0,
            'negative_ratio': 0.0,
            'neutral_ratio': 1.0,
            'avg_importance': 0.0,
            'total_news': 0
        }
    
    def generate_sentiment_signals(self, sentiment_data: Dict, momentum_data: Dict) -> List[str]:
        """
        根据情绪数据生成交易信号
        
        Returns:
            信号列表
        """
        signals = []
        
        sentiment_score = sentiment_data.get('sentiment_score', 0)
        momentum = momentum_data.get('sentiment_momentum', 0)
        consistency = sentiment_data.get('sentiment_consistency', 0)
        
        # 强烈看多信号
        if sentiment_score > 0.6 and momentum > 0.2 and consistency > 0.7:
            signals.append("强烈看多：情绪高涨且一致")
        
        # 看多信号
        elif sentiment_score > 0.3 and momentum > 0:
            signals.append("看多：情绪积极且改善")
        
        # 强烈看空信号
        elif sentiment_score < -0.6 and momentum < -0.2 and consistency > 0.7:
            signals.append("强烈看空：情绪悲观且一致")
        
        # 看空信号
        elif sentiment_score < -0.3 and momentum < 0:
            signals.append("看空：情绪消极且恶化")
        
        # 情绪反转信号
        if sentiment_score > 0.5 and momentum < -0.3:
            signals.append("警惕：情绪见顶回落")
        elif sentiment_score < -0.5 and momentum > 0.3:
            signals.append("机会：情绪触底反弹")
        
        # 情绪分歧信号
        if consistency < 0.4 and sentiment_data.get('total_news', 0) > 5:
            signals.append("注意：市场情绪分歧较大")
        
        return signals
    
    def analyze_text(self, text: str) -> dict:
        """
        分析单条文本的情绪（兼容 test_optimization.py）
        
        Args:
            text: 待分析的文本
            
        Returns:
            dict: 包含 score, confidence, intensity, topic 的字典
        """
        score = self._score_sentiment(text)
        importance = self._score_importance(text)
        
        # 判断情绪标签
        if score > 0.2:
            topic = 'positive'
        elif score < -0.2:
            topic = 'negative'
        else:
            topic = 'neutral'
        
        # 计算置信度（基于情绪强度和重要性）
        confidence = np.clip(0.5 + abs(score) * 0.5 + importance * 0.3, 0.5, 0.95)
        
        # 情绪强度
        intensity = abs(score)
        
        return {
            'score': score,
            'confidence': confidence,
            'intensity': intensity,
            'topic': topic
        }


def test_sentiment_tower():
    """测试情绪分析塔"""
    print("\n" + "="*60)
    print("情绪分析塔测试")
    print("="*60)
    
    tower = SentimentTower()
    
    # 测试新闻
    test_news = [
        {
            'title': '公司业绩大增，净利润翻倍',
            'content': '今日发布财报显示，公司净利润同比增长 100%，超预期',
            'source': '财联社',
            'time': datetime.now()
        },
        {
            'title': '行业政策利好，市场回暖',
            'content': '新政策出台，将大幅促进行业发展',
            'source': '东方财富',
            'time': datetime.now()
        },
        {
            'title': '某公司业绩下滑，股价大跌',
            'content': '财报不及预期，股价跌停',
            'source': '新浪',
            'time': datetime.now()
        }
    ]
    
    # 分析情绪
    sentiment = tower.analyze_news_sentiment(test_news)
    print("\n情绪分析结果:")
    for k, v in sentiment.items():
        print(f"  {k}: {v:.3f}")
    
    # 测试情绪动量
    historical = [
        {'date': '2024-01-01', 'sentiment_score': -0.2},
        {'date': '2024-01-02', 'sentiment_score': -0.1},
        {'date': '2024-01-03', 'sentiment_score': 0.1},
        {'date': '2024-01-04', 'sentiment_score': 0.3},
        {'date': '2024-01-05', 'sentiment_score': 0.5},
    ]
    
    momentum = tower.calculate_sentiment_momentum(historical)
    print("\n情绪动量:")
    for k, v in momentum.items():
        print(f"  {k}: {v:.3f}")
    
    # 综合情绪指数
    index = tower.calculate_market_sentiment_index(sentiment, momentum)
    print(f"\n综合情绪指数：{index:.3f}")
    
    # 生成信号
    signals = tower.generate_sentiment_signals(sentiment, momentum)
    print("\n交易信号:")
    for signal in signals:
        print(f"  - {signal}")
    
    print("\n✅ 情绪分析塔测试完成")


if __name__ == '__main__':
    test_sentiment_tower()
