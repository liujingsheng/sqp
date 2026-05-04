#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版情绪分析塔
整合新闻情绪、社交媒体、资金流向等多维度情绪信号
"""

import numpy as np
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


class EnhancedSentimentTower:
    """增强版情绪分析塔"""
    
    def __init__(self, data_dir: str = None):
        self.data_dir = data_dir or os.path.dirname(os.path.dirname(__file__))
        self.sentiment_cache = {}
        self.cache_timeout = 300  # 5 分钟缓存
        
        # 情绪权重配置
        self.weights = {
            'news': 0.35,        # 新闻情绪
            'social': 0.20,      # 社交媒体（暂未实现）
            'capital_flow': 0.30,  # 资金流向
            'market_sentiment': 0.15,  # 市场整体情绪
        }
        
        # 消息面重要性分级权重
        self.importance_weights = {
            'national': 2.0,     # 国家级政策（央行降准、国务院政策等）
            'industry': 1.5,     # 行业级政策（行业监管、补贴政策等）
            'company': 1.0,      # 公司级公告（财报、重组、高管变动等）
            'market': 1.2,       # 市场消息（大盘走势、外资流向等）
            'rumor': 0.3,        # 传闻消息（权重降低）
        }
        
        # 高影响关键词（国家级）
        self.national_keywords = [
            '央行', '国务院', '发改委', '财政部', '降准', '降息',
            '刺激经济', '财政政策', '货币政策', '国家战略', '十四五'
        ]
        
        # 行业级关键词
        self.industry_keywords = [
            '工信部', '银保监会', '证监会', '行业政策', '监管',
            '补贴', '税收优惠', '行业标准的', '产能限制', '环保要求'
        ]
        
        # 传闻过滤词
        self.rumor_keywords = [
            '传闻', '或', '可能', '疑似', '据悉', '曝', '疑',
            '网传', '爆料', '未经证实'
        ]
    
    def analyze(self, symbol: str, quote: Dict, 
                news_data: Optional[List[Dict]] = None,
                capital_flow: Optional[Dict] = None,
                index_data: Optional[Dict] = None) -> Dict:
        """分析情绪信号
        
        Args:
            symbol: 股票代码
            quote: 实时行情
            news_data: 新闻数据列表
            capital_flow: 资金流向数据
            index_data: 大盘数据
        
        Returns:
            {
                'sentiment_score': -1.0 ~ 1.0,
                'confidence': 0.0 ~ 1.0,
                'components': {...},
                'signal': 'bullish' | 'bearish' | 'neutral'
            }
        """
        components = {}
        confidences = {}
        
        # 1. 新闻情绪分析
        if news_data:
            news_score, news_conf = self._analyze_news_sentiment(news_data)
            components['news'] = news_score
            confidences['news'] = news_conf
        else:
            components['news'] = 0.0
            confidences['news'] = 0.0
        
        # 2. 资金流向分析
        if capital_flow:
            flow_score, flow_conf = self._analyze_capital_flow(capital_flow)
            components['capital_flow'] = flow_score
            confidences['capital_flow'] = flow_conf
        else:
            # 从 quote 中推断简化资金流
            flow_score = self._infer_capital_flow(quote)
            components['capital_flow'] = flow_score
            confidences['capital_flow'] = 0.5
        
        # 3. 市场情绪
        if index_data:
            market_score = self._analyze_market_sentiment(index_data)
            components['market_sentiment'] = market_score
            confidences['market_sentiment'] = 0.7
        else:
            components['market_sentiment'] = 0.0
            confidences['market_sentiment'] = 0.0
        
        # 4. 社交媒体情绪（预留）
        components['social'] = 0.0
        confidences['social'] = 0.0
        
        # 加权融合
        final_score, final_confidence = self._fuse_sentiments(
            components, confidences
        )
        
        # 生成信号
        if final_score > 0.2:
            signal = 'bullish'
        elif final_score < -0.2:
            signal = 'bearish'
        else:
            signal = 'neutral'
        
        return {
            'sentiment_score': final_score,
            'confidence': final_confidence,
            'components': components,
            'signal': signal,
            'timestamp': datetime.now().isoformat()
        }
    
    def _analyze_news_sentiment(self, news_list: List[Dict]) -> Tuple[float, float]:
        """分析新闻情绪
        
        基于新闻标题和内容的关键词分析
        """
        if not news_list:
            return 0.0, 0.0
        
        positive_words = [
            '上涨', '大涨', '暴涨', '利好', '突破', '创新高', '强势',
            '买入', '推荐', '看好', '增长', '盈利', '超预期', '丰收',
            '涨停', '拉升', '反弹', '反转', '机会', '潜力', '价值'
        ]
        
        negative_words = [
            '下跌', '大跌', '暴跌', '利空', '跌破', '新低', '弱势',
            '卖出', '风险', '看空', '下滑', '亏损', '不及预期', '暴雷',
            '跌停', '跳水', '回调', '崩盘', '警惕', '泡沫', '危机'
        ]
        
        positive_count = 0
        negative_count = 0
        total_weight = 0
        
        for news in news_list:
            title = news.get('title', '')
            content = news.get('content', '')
            text = title + ' ' + content
            
            # 时间权重（越近越重要）
            time_weight = 1.0
            pub_time = news.get('publish_time', '')
            if pub_time:
                try:
                    pub_dt = datetime.fromisoformat(pub_time.replace('Z', '+00:00'))
                    hours_ago = (datetime.now(pub_dt.tzinfo) - pub_dt).total_seconds() / 3600
                    time_weight = max(0.3, 1.0 - hours_ago / 24)  # 24 小时内有效
                except:
                    pass
            
            # 标题权重更高
            title_weight = 2.0
            
            # 统计关键词
            for word in positive_words:
                if word in title:
                    positive_count += title_weight * time_weight
                    total_weight += title_weight * time_weight
                elif word in text:
                    positive_count += time_weight
                    total_weight += time_weight
            
            for word in negative_words:
                if word in title:
                    negative_count += title_weight * time_weight
                    total_weight += title_weight * time_weight
                elif word in text:
                    negative_count += time_weight
                    total_weight += time_weight
        
        if total_weight == 0:
            return 0.0, 0.0
        
        # 计算情绪得分 (-1 ~ 1)
        score = (positive_count - negative_count) / total_weight
        
        # 置信度基于新闻数量
        confidence = min(1.0, len(news_list) / 10) * 0.8
        
        return score, confidence
    
    def _analyze_capital_flow(self, capital_flow: Dict) -> Tuple[float, float]:
        """分析资金流向"""
        score = 0.0
        confidence = 0.5
        
        # 北向资金
        northbound = capital_flow.get('northbound', 0)
        if northbound > 0:
            score += 0.3 * min(northbound / 1e9, 1.0)  # 10 亿封顶
            confidence += 0.1
        elif northbound < 0:
            score -= 0.3 * min(abs(northbound) / 1e9, 1.0)
            confidence += 0.1
        
        # 主力流入
        main_inflow = capital_flow.get('main_inflow', 0)
        if main_inflow > 0:
            score += 0.4 * min(main_inflow / 1e8, 1.0)  # 1 亿封顶
            confidence += 0.15
        elif main_inflow < 0:
            score -= 0.4 * min(abs(main_inflow) / 1e8, 1.0)
            confidence += 0.15
        
        # 大单净流入
        large_order = capital_flow.get('large_order_net', 0)
        if large_order > 0:
            score += 0.3 * min(large_order / 1e7, 1.0)
            confidence += 0.1
        elif large_order < 0:
            score -= 0.3 * min(abs(large_order) / 1e7, 1.0)
            confidence += 0.1
        
        return np.clip(score, -1, 1), min(confidence, 1.0)
    
    def _infer_capital_flow(self, quote: Dict) -> float:
        """从行情数据推断资金流向（简化版）"""
        score = 0.0
        
        # 涨跌幅
        change_pct = quote.get('change_pct', 0)
        score += 0.3 * np.tanh(change_pct / 5)  # 5% 为基准
        
        # 量比（简化）
        volume = quote.get('volume', 0)
        if volume > 0:
            # 假设高成交量配合上涨是积极信号
            if change_pct > 0:
                score += 0.2
            elif change_pct < 0:
                score -= 0.2
        
        # 买卖盘压力
        bid_pressure = quote.get('bid_pressure', 0.5)
        score += 0.2 * (bid_pressure - 0.5) * 2
        
        return np.clip(score, -1, 1)
    
    def _analyze_market_sentiment(self, index_data: Dict) -> float:
        """分析市场整体情绪"""
        index_change = index_data.get('change_pct', 0)
        
        # 大盘涨跌幅映射到情绪
        if index_change > 2:
            return 0.8
        elif index_change > 1:
            return 0.5
        elif index_change > 0:
            return 0.2
        elif index_change > -1:
            return -0.2
        elif index_change > -2:
            return -0.5
        else:
            return -0.8
    
    def _fuse_sentiments(self, components: Dict, confidences: Dict) -> Tuple[float, float]:
        """融合多源情绪"""
        weighted_score = 0.0
        total_weight = 0.0
        total_confidence = 0.0
        
        for source, weight in self.weights.items():
            if source in components:
                score = components[source]
                conf = confidences.get(source, 0.5)
                
                # 根据置信度调整权重
                adjusted_weight = weight * conf
                
                weighted_score += score * adjusted_weight
                total_weight += adjusted_weight
                total_confidence += conf
        
        if total_weight == 0:
            return 0.0, 0.0
        
        final_score = weighted_score / total_weight
        final_confidence = total_confidence / len(self.weights)
        
        return final_score, final_confidence
    
    def load_news_from_file(self, filepath: str) -> List[Dict]:
        """从文件加载新闻数据"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    
    def save_sentiment_history(self, symbol: str, sentiment: Dict):
        """保存情绪历史"""
        history_file = os.path.join(self.data_dir, 'data', 'sentiment_history.json')
        
        try:
            if os.path.exists(history_file):
                with open(history_file, 'r', encoding='utf-8') as f:
                    history = json.load(f)
            else:
                history = {}
            
            if symbol not in history:
                history[symbol] = []
            
            history[symbol].append(sentiment)
            
            # 保留最近 100 条
            history[symbol] = history[symbol][-100:]
            
            os.makedirs(os.path.dirname(history_file), exist_ok=True)
            with open(history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存情绪历史失败：{e}")
    
    def analyze_sentiment_momentum(self, symbol: str, history_days: int = 5) -> Dict:
        """分析情绪动量（一阶导数、二阶导数、趋势斜率）
        
        Args:
            symbol: 股票代码
            history_days: 历史天数
        
        Returns:
            {
                'momentum_1st': float,  # 一阶导数（情绪变化速度）
                'momentum_2nd': float,  # 二阶导数（加速度）
                'trend_slope': float,   # 趋势斜率
                'signal': str           # 动量信号
            }
        """
        history_file = os.path.join(self.data_dir, 'data', 'sentiment_history.json')
        
        try:
            if not os.path.exists(history_file):
                return {'momentum_1st': 0.0, 'momentum_2nd': 0.0, 'trend_slope': 0.0, 'signal': 'neutral'}
            
            with open(history_file, 'r', encoding='utf-8') as f:
                history = json.load(f)
            
            if symbol not in history or len(history[symbol]) < 2:
                return {'momentum_1st': 0.0, 'momentum_2nd': 0.0, 'trend_slope': 0.0, 'signal': 'neutral'}
            
            # 获取最近 N 天的情绪得分
            recent = history[symbol][-history_days:]
            scores = [item.get('sentiment_score', 0.0) for item in recent]
            
            if len(scores) < 2:
                return {'momentum_1st': 0.0, 'momentum_2nd': 0.0, 'trend_slope': 0.0, 'signal': 'neutral'}
            
            # 一阶导数（情绪变化速度）
            momentum_1st = scores[-1] - scores[0]
            
            # 二阶导数（加速度）
            if len(scores) >= 3:
                prev_momentum = scores[-2] - scores[0]
                momentum_2nd = momentum_1st - prev_momentum
            else:
                momentum_2nd = 0.0
            
            # 趋势斜率（线性回归简化版）
            n = len(scores)
            x_mean = (n - 1) / 2
            y_mean = sum(scores) / n
            numerator = sum((i - x_mean) * (scores[i] - y_mean) for i in range(n))
            denominator = sum((i - x_mean) ** 2 for i in range(n))
            trend_slope = numerator / denominator if denominator != 0 else 0.0
            
            # 生成动量信号
            if momentum_1st > 0.3 and momentum_2nd > 0:
                signal = 'accelerating_bullish'  # 加速看多
            elif momentum_1st > 0.1:
                signal = 'bullish'  # 看多
            elif momentum_1st < -0.3 and momentum_2nd < 0:
                signal = 'accelerating_bearish'  # 加速看空
            elif momentum_1st < -0.1:
                signal = 'bearish'  # 看空
            else:
                signal = 'neutral'  # 震荡
            
            return {
                'momentum_1st': round(momentum_1st, 4),
                'momentum_2nd': round(momentum_2nd, 4),
                'trend_slope': round(trend_slope, 4),
                'signal': signal
            }
        
        except Exception as e:
            print(f"情绪动量分析失败：{e}")
            return {'momentum_1st': 0.0, 'momentum_2nd': 0.0, 'trend_slope': 0.0, 'signal': 'neutral'}
    
    def calculate_composite_sentiment(self, symbol: str, current_sentiment: Dict) -> Dict:
        """计算综合情绪指数（基础情绪 + 动量 + 一致性）
        
        Args:
            symbol: 股票代码
            current_sentiment: 当前情绪分析结果
        
        Returns:
            {
                'composite_score': float,  # 综合得分 -1~1
                'confidence': float,       # 置信度 0~1
                'signal': str,             # 交易信号
                'components': Dict         # 各组成部分
            }
        """
        # 1. 基础情绪得分
        base_score = current_sentiment.get('sentiment_score', 0.0)
        base_confidence = current_sentiment.get('confidence', 0.5)
        
        # 2. 情绪动量
        momentum = self.analyze_sentiment_momentum(symbol)
        momentum_score = momentum['momentum_1st'] * 0.5  # 动量权重 0.5
        
        # 3. 情绪一致性（各分项的一致性）
        components = current_sentiment.get('components', {})
        if components:
            values = [v for v in components.values() if v != 0.0]
            if len(values) >= 2:
                # 计算标准差，标准差越小一致性越高
                mean_val = sum(values) / len(values)
                variance = sum((v - mean_val) ** 2 for v in values) / len(values)
                consistency = 1.0 / (1.0 + np.sqrt(variance))
            else:
                consistency = 0.5
        else:
            consistency = 0.5
        
        # 4. 融合综合得分
        composite_score = (
            base_score * 0.5 +      # 基础情绪权重 50%
            momentum_score * 0.3 +  # 动量权重 30%
            (consistency - 0.5) * 0.4  # 一致性权重 20%（归一化到 -0.2~0.2）
        )
        composite_score = np.clip(composite_score, -1.0, 1.0)
        
        # 5. 综合置信度
        composite_confidence = (
            base_confidence * 0.5 +
            min(1.0, len(components) / 4) * 0.3 +
            consistency * 0.2
        )
        
        # 6. 生成交易信号
        if composite_score > 0.4:
            signal = 'strong_buy'  # 强烈看多
        elif composite_score > 0.15:
            signal = 'buy'  # 看多
        elif composite_score < -0.4:
            signal = 'strong_sell'  # 强烈看空
        elif composite_score < -0.15:
            signal = 'sell'  # 看空
        else:
            signal = 'hold'  # 持有/观望
        
        # 检测反转信号
        if momentum['signal'] == 'accelerating_bullish' and base_score < 0:
            signal = 'reversal_buy'  # 底部反转
        elif momentum['signal'] == 'accelerating_bearish' and base_score > 0:
            signal = 'reversal_sell'  # 顶部反转
        
        return {
            'composite_score': round(composite_score, 4),
            'confidence': round(composite_confidence, 4),
            'signal': signal,
            'components': {
                'base_sentiment': base_score,
                'momentum': momentum_score,
                'consistency': consistency,
                'momentum_detail': momentum
            },
            'timestamp': datetime.now().isoformat()
        }
    
    def generate_trading_signal(self, symbol: str, quote: Dict, 
                                 sentiment_result: Dict) -> Dict:
        """生成交易信号（看多/看空/反转/分歧）
        
        Args:
            symbol: 股票代码
            quote: 实时行情
            sentiment_result: 情绪分析结果
        
        Returns:
            {
                'signal': str,           # 交易信号
                'strength': str,         # 信号强度
                'confidence': float,     # 置信度
                'reasoning': List[str],  # 推理依据
                'action': str            # 建议操作
            }
        """
        reasoning = []
        strength = 'weak'
        action = 'hold'
        
        # 获取综合情绪
        composite = self.calculate_composite_sentiment(symbol, sentiment_result)
        composite_score = composite['composite_score']
        confidence = composite['confidence']
        
        # 价格位置分析
        change_pct = quote.get('change_pct', 0)
        
        # 量价分析
        volume = quote.get('volume', 0)
        avg_volume = quote.get('avg_volume', volume)
        volume_ratio = volume / avg_volume if avg_volume > 0 else 1.0
        
        # 信号强度判断
        if abs(composite_score) > 0.6:
            strength = 'strong'
        elif abs(composite_score) > 0.3:
            strength = 'medium'
        
        # 生成信号和推理
        signal = composite['signal']
        
        if signal == 'strong_buy':
            reasoning.append('综合情绪强烈看多')
            reasoning.append(f'情绪得分：{composite_score:.2f}')
            if volume_ratio > 1.5:
                reasoning.append(f'成交量放大 {volume_ratio:.1f}倍，确认信号')
                strength = 'strong'
            action = 'buy'
        
        elif signal == 'buy':
            reasoning.append('综合情绪看多')
            reasoning.append(f'情绪得分：{composite_score:.2f}')
            action = 'buy'
        
        elif signal == 'strong_sell':
            reasoning.append('综合情绪强烈看空')
            reasoning.append(f'情绪得分：{composite_score:.2f}')
            if volume_ratio > 1.5:
                reasoning.append(f'成交量放大 {volume_ratio:.1f}倍，确认信号')
                strength = 'strong'
            action = 'sell'
        
        elif signal == 'sell':
            reasoning.append('综合情绪看空')
            reasoning.append(f'情绪得分：{composite_score:.2f}')
            action = 'sell'
        
        elif signal == 'reversal_buy':
            reasoning.append('情绪动量显示底部反转信号')
            reasoning.append('虽然当前情绪偏空，但动量加速向好')
            strength = 'medium'
            action = 'watch'
        
        elif signal == 'reversal_sell':
            reasoning.append('情绪动量显示顶部反转信号')
            reasoning.append('虽然当前情绪偏多，但动量加速向空')
            strength = 'medium'
            action = 'watch'
        
        elif signal == 'hold':
            reasoning.append('情绪震荡，方向不明')
            reasoning.append('建议观望')
            action = 'hold'
        
        # 检测分歧信号（各分项情绪不一致）
        components = sentiment_result.get('components', {})
        if components:
            values = [v for v in components.values() if v != 0.0]
            if len(values) >= 2:
                pos_count = sum(1 for v in values if v > 0.2)
                neg_count = sum(1 for v in values if v < -0.2)
                if pos_count > 0 and neg_count > 0:
                    reasoning.append('⚠️ 情绪分歧：多空信号并存')
                    if strength == 'strong':
                        strength = 'medium'
        
        return {
            'signal': signal,
            'strength': strength,
            'confidence': round(confidence, 4),
            'reasoning': reasoning,
            'action': action,
            'composite_score': composite_score,
            'timestamp': datetime.now().isoformat()
        }


if __name__ == '__main__':
    # 测试
    tower = EnhancedSentimentTower()
    
    mock_quote = {
        'change_pct': 2.5,
        'volume': 1000000,
        'bid_pressure': 0.6,
    }
    
    mock_news = [
        {'title': '某某股票大涨 5%，突破历史新高', 'content': '市场表现强势...', 'publish_time': datetime.now().isoformat()},
        {'title': '分析师看好该股后续表现', 'content': '盈利超预期...', 'publish_time': datetime.now().isoformat()},
    ]
    
    result = tower.analyze('sh600519', mock_quote, news_data=mock_news)
    print(json.dumps(result, indent=2, ensure_ascii=False))
