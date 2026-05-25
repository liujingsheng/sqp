#!/usr/bin/env python3
"""
情绪分析塔 - Phase 2 核心模块 (P1-C 增强版)
实现情绪动量分析、消息面重要性分级、宏观市场情绪、北向资金情绪

增强内容:
- 北向资金流向作为情绪指标
- 大盘涨跌情绪
- 市场广度情绪
- 从 akshare 获取新闻情绪数据
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import re
import warnings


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
        self._market_cache = {}  # 缓存大盘数据
        self._northbound_cache = {}  # 缓存北向资金数据
        self._breadth_cache = {}  # 缓存市场广度数据 (性能优化)
        self._cache_ttl = 300  # 缓存5分钟
        self._verbose = False  # 性能优化：减少打印

    def get_market_sentiment(self, market_index: str = '000001') -> Tuple[float, Dict]:
        """
        获取大盘情绪信号 (P1-C 新增)
        
        从 akshare 获取上证/深证指数短期走势作为市场情绪指标
        
        Args:
            market_index: 指数代码 (000001=上证, 399001=深证)
            
        Returns:
            (signal, info_dict)
            signal: -1~1 市场情绪信号
        """
        cache_key = f'market_{market_index}'
        now = datetime.now()
        if cache_key in self._market_cache:
            cached_time, cached_data = self._market_cache[cache_key]
            if (now - cached_time).total_seconds() < self._cache_ttl:
                return cached_data
        
        try:
            import akshare as ak
            df = ak.stock_zh_index_daily(symbol=f'sh{market_index}')
            if df is None or len(df) < 5:
                return 0.0, {'source': 'none', 'reason': '数据不足'}
            
            # 短期动量
            ret_1d = (df['close'].iloc[-1] - df['close'].iloc[-2]) / df['close'].iloc[-2]
            ret_5d = (df['close'].iloc[-1] - df['close'].iloc[-5]) / df['close'].iloc[-5]
            ret_20d = (df['close'].iloc[-1] - df['close'].iloc[-20]) / df['close'].iloc[-20] if len(df) >= 20 else 0
            
            # 波动率
            vol_5d = df['close'].pct_change().tail(5).std()
            
            # 综合市场情绪信号 (加权)
            signal = np.clip(ret_1d * 30 + ret_5d * 15 + ret_20d * 5, -1, 1)
            
            info = {
                'source': f'指数{market_index}',
                'ret_1d': float(ret_1d),
                'ret_5d': float(ret_5d),
                'ret_20d': float(ret_20d),
                'volatility': float(vol_5d),
                'signal': float(signal),
            }
            self._market_cache[cache_key] = (now, (signal, info))
            return signal, info
            
        except Exception as e:
            print(f'[市场情绪] 获取失败: {e}')
            return 0.0, {'source': 'error', 'reason': str(e)}

    def get_northbound_sentiment(self) -> Tuple[float, Dict]:
        """
        获取北向资金情绪信号 (P1-C 新增)
        
        北向资金（沪深港通）流向是重要的市场情绪指标
        大量净流入通常看多，大量净流出看空
        
        Returns:
            (signal, info_dict)
            signal: -1~1 北向资金情绪信号
        """
        cache_key = 'northbound'
        now = datetime.now()
        if cache_key in self._northbound_cache:
            cached_time, cached_data = self._northbound_cache[cache_key]
            if (now - cached_time).total_seconds() < self._cache_ttl:
                return cached_data
        
        try:
            import akshare as ak
            df = ak.stock_hsgt_hist_em(symbol='北向资金')
            if df is None or len(df) < 3:
                return 0.0, {'source': 'none', 'reason': '北向数据不足'}
            
            # 最近几天净流入
            recent = df.tail(5)
            net_flow = recent['净买入额'].sum() if '净买入额' in recent.columns else 0
            avg_daily = recent['当日成交净买额'].mean() if '当日成交净买额' in recent.columns else 0
            
            # 归一化为信号 (-1 到 1)
            # 假设日净买入 > 50亿 为强烈看多, < -50亿 为强烈看空
            signal = np.clip(net_flow / 50e8, -1, 1) if net_flow else 0
            
            info = {
                'source': '北向资金',
                'net_flow_5d': float(net_flow),
                'avg_daily_flow': float(avg_daily),
                'signal': float(signal),
                'days': len(recent),
            }
            self._northbound_cache[cache_key] = (now, (signal, info))
            return signal, info
            
        except Exception as e:
            print(f'[北向资金] 获取失败: {e}')
            return 0.0, {'source': 'error', 'reason': str(e)}

    def get_market_breadth(self) -> Tuple[float, Dict]:
        """
        市场广度情绪 (P1-C 新增)
        
        通过涨跌家数比判断市场整体情绪
        上涨家数 > 下跌家数 → 积极情绪
        
        Returns:
            (signal, info_dict)
        """
        # 性能优化：缓存检查（包括失败结果）
        cache_key = 'breadth'
        now = datetime.now()
        if cache_key in self._breadth_cache:
            cached_time, cached_data = self._breadth_cache[cache_key]
            if (now - cached_time).total_seconds() < self._cache_ttl:
                return cached_data
        
        # 性能优化：使用信号超时避免长时间阻塞（akshare不可用时最多等1.5s）
        import signal as _signal
        
        def _timeout_handler(signum, frame):
            raise TimeoutError('akshare market breadth timeout')
        
        try:
            import akshare as ak
            # 设置1.5秒超时（仅在类Unix系统）
            old_handler = _signal.signal(_signal.SIGALRM, _timeout_handler) if hasattr(_signal, 'SIGALRM') else None
            if hasattr(_signal, 'SIGALRM'):
                _signal.alarm(2)  # 2秒超时
            df = ak.stock_zh_a_spot_em()
            if hasattr(_signal, 'SIGALRM'):
                _signal.alarm(0)  # 清除超时
            
            if df is None or len(df) < 100:
                result = (0.0, {'source': 'none', 'reason': '数据不足'})
                self._breadth_cache[cache_key] = (datetime.now(), result)
                return result
            
            # 涨跌统计
            up_count = (df['涨跌幅'] > 0).sum()
            down_count = (df['涨跌幅'] < 0).sum()
            total = up_count + down_count
            
            if total == 0:
                result = (0.0, {'source': 'none'})
                self._breadth_cache[cache_key] = (datetime.now(), result)
                return result
            
            # 涨跌比归一化到 -1~1
            breadth_ratio = (up_count - down_count) / total
            signal = np.clip(breadth_ratio * 2, -1, 1)  # 放大到 -1~1
            
            info = {
                'source': '市场广度',
                'up_count': int(up_count),
                'down_count': int(down_count),
                'breadth_ratio': float(breadth_ratio),
                'signal': float(signal),
            }
            result = (signal, info)
            self._breadth_cache[cache_key] = (datetime.now(), result)
            return result
            
        except Exception as e:
            if hasattr(_signal, 'SIGALRM'):
                _signal.alarm(0)  # 清除超时
            if self._verbose:
                print(f'[市场广度] 获取失败: {e}')
            # 性能优化：缓存失败结果，避免短时间内重试
            error_result = (0.0, {'source': 'error', 'reason': str(e)})
            self._breadth_cache[cache_key] = (datetime.now(), error_result)
            return 0.0, {'source': 'error', 'reason': str(e)}

    def get_macro_sentiment_signal(self) -> Tuple[float, Dict]:
        """
        综合宏观情绪信号 (P1-C 新增)
        
        融合大盘走势 + 北向资金 + 市场广度
        
        Returns:
            (signal, info_dict)
            signal: -1~1 综合宏观情绪
        """
        signals = []
        weights = []
        all_info = {}
        
        # 大盘情绪 (权重 40%)
        market_sig, market_info = self.get_market_sentiment('000001')
        if market_info.get('source') != 'error':
            signals.append(market_sig)
            weights.append(0.4)
            all_info['market'] = market_info
        
        # 北向资金 (权重 35%)
        north_sig, north_info = self.get_northbound_sentiment()
        if north_info.get('source') != 'error':
            signals.append(north_sig)
            weights.append(0.35)
            all_info['northbound'] = north_info
        
        # 市场广度 (权重 25%)
        breadth_sig, breadth_info = self.get_market_breadth()
        if breadth_info.get('source') != 'error':
            signals.append(breadth_sig)
            weights.append(0.25)
            all_info['breadth'] = breadth_info
        
        if not signals:
            return 0.0, {'source': 'none'}
        
        # 加权平均
        total_w = sum(weights)
        weights = [w / total_w for w in weights]
        final_signal = sum(s * w for s, w in zip(signals, weights))
        
        all_info['final_signal'] = float(final_signal)
        all_info['source'] = 'macro_sentiment'
        
        return float(final_signal), all_info
    
    def predict(self, news_items: List[Dict]) -> Tuple[float, Dict, float]:
        """
        融合模型兼容接口 - 预测情绪信号 (P1-C 增强版)
        
        融合三层情绪:
          1. 新闻情绪 (个股层面)
          2. 宏观情绪 (大盘+北向+广度)
          3. 情绪动量
        
        Args:
            news_items: 新闻列表
            
        Returns:
            (signal, analysis, confidence)
            signal: -1 到 1 的情绪信号
            analysis: 分析详情字典
            confidence: 0 到 1 的置信度
        """
        # === 1. 新闻情绪 (个股层面) ===
        if news_items:
            news_result = self.analyze_news_sentiment(news_items)
            news_signal = news_result.get('sentiment_score', 0)
            news_intensity = news_result.get('sentiment_intensity', 0)
            news_consistency = news_result.get('sentiment_consistency', 0.5)
        else:
            news_result = self._empty_sentiment()
            news_signal = 0.0
            news_intensity = 0.0
            news_consistency = 0.5
        
        # === 2. 宏观情绪 (P1-C 新增) ===
        try:
            macro_signal, macro_info = self.get_macro_sentiment_signal()
        except Exception as e:
            if self._verbose:
                print(f'[Sentiment] 宏观情绪获取失败: {e}')
            macro_signal = 0.0
            macro_info = {'source': 'error', 'reason': str(e)}
        
        # === 3. 情绪动量 ===
        if self.sentiment_history:
            momentum = self.calculate_sentiment_momentum(self.sentiment_history)
            momentum_signal = momentum.get('sentiment_momentum', 0)
        else:
            momentum = {}
            momentum_signal = 0.0
        
        # === 4. 三层融合 (P1-C: 合理权重) ===
        # 个股新闻: 45% - 直接相关
        # 宏观情绪: 35% - 市场大环境影响
        # 情绪动量: 20% - 趋势变化
        fused_signal = (
            news_signal * 0.45 +
            macro_signal * 0.35 +
            np.clip(momentum_signal, -1, 1) * 0.20
        )
        fused_signal = np.clip(fused_signal, -1.0, 1.0)
        
        # === 5. 置信度计算 (P1-C 增强) ===
        # 基础置信度
        base_conf = 0.4
        
        # 新闻置信度分量
        news_conf = abs(news_signal) * 0.15 + news_intensity * 0.10 + news_consistency * 0.05
        
        # 宏观信号强度分量 (宏观情绪绝对值越大，置信度越高)
        macro_conf = abs(macro_signal) * 0.15
        
        # 动量分量
        momentum_conf = abs(momentum_signal) * 0.10
        
        # 一致性奖励: 新闻与宏观方向一致时加分
        if news_signal * macro_signal > 0:
            agreement_bonus = 0.05
        else:
            agreement_bonus = 0.0
        
        confidence = base_conf + news_conf + macro_conf + momentum_conf + agreement_bonus
        confidence = min(confidence, 0.85)  # ���幅上限，避免过度自信
        
        # 保存历史用于动量计算
        result = news_result.copy()
        result.update({
            'macro_signal': float(macro_signal),
            'macro_info': macro_info,
            'momentum_signal': float(momentum_signal),
            'fused_signal': float(fused_signal),
            'news_contribution': float(news_signal * 0.45),
            'macro_contribution': float(macro_signal * 0.35),
            'momentum_contribution': float(np.clip(momentum_signal, -1, 1) * 0.20),
        })
        
        self.sentiment_history.append({
            'date': datetime.now().strftime('%Y-%m-%d'),
            'sentiment_score': float(fused_signal),
        })
        if len(self.sentiment_history) > 50:
            self.sentiment_history = self.sentiment_history[-50:]
        
        return float(fused_signal), result, float(confidence)
    
    def analyze_news_sentiment(self, news_items: List[Dict]) -> Dict[str, float]:
        """
        分析新闻情绪（简化版 - 直接计算信号）
        """
        if not news_items:
            return self._empty_sentiment()
        
        # 1. 逐条分析新闻情绪
        sentiment_scores = []
        importance_scores = []
        
        for news in news_items:
            title = news.get('title', '')
            content_text = news.get('content', '')
            text = f"{title} {content_text}"
            
            # 基础情绪评分
            score = self._score_sentiment(text)
            sentiment_scores.append(score)
            
            # 重要性评分
            importance = self._score_importance(text)
            importance_scores.append(importance)
        
        # 2. 计算综合情绪指标
        sentiment_array = np.array(sentiment_scores)
        importance_array = np.array(importance_scores)
        
        # ✅ 简化：直接使用 (正面 - 负面) / 总数
        positive_count = np.sum(sentiment_array > 0.1)
        negative_count = np.sum(sentiment_array < -0.1)
        neutral_count = len(sentiment_array) - positive_count - negative_count
        
        # 核心信号：正面比例 - 负面比例
        if len(sentiment_array) > 0:
            signal = (positive_count - negative_count) / len(sentiment_array)
        else:
            signal = 0.0
        
        # 情绪强度
        sentiment_intensity = np.mean(np.abs(sentiment_array))
        
        # 情绪一致性（标准差越小越一致）
        sentiment_std = np.std(sentiment_array)
        sentiment_consistency = max(0, 1 - sentiment_std * 2)
        
        return {
            'sentiment_score': float(signal),  # -1 到 1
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
