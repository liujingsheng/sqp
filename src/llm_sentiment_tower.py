#!/usr/bin/env python3
"""
大模型情绪分析塔 — 替换关键词匹配的 SentimentTower
使用 LLM 分析新闻情绪，缓存结果复用
"""
import sys, os, json, warnings, hashlib, time
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

from data_loader import DataLoader

class LLMSentimentTower:
    """
    LLM 情绪分析塔
    用大模型判断每条新闻的真实情绪，替代简单关键词匹配
    
    两层情绪:
    1. LLM缓存的逐条新闻打分 (-1 到 +1)
    2. 宏观市场情绪（保持不变，来自指数/北向资金）
    """
    
    # 本地缓存
    CACHE_DIR = Path(__file__).parent / 'data' / 'llm_sentiment'
    
    # 当 LLM 不可用时的 fallback（基础版关键词，比原版少不会那么偏空）
    SIMPLE_POSITIVE = ['增长','上涨','突破','创新高','利好','回购','中标','分红','超预期','扭亏','预增','预盈','大增','复苏','回暖','政策扶持','研发成功','订单增长','签约']
    SIMPLE_NEGATIVE = ['亏损','减持','退市','立案','调查','处罚','违约','暴跌','跌停','预亏','预减','大减','疲软','衰退','停产','裁员','爆仓']
    
    def __init__(self, news_weight: float = 0.70, time_decay_lambda: float = 0.05):
        """
        Args:
            news_weight: 新闻信号权重 (P4: 从0.70提升)
            time_decay_lambda: 新闻时间衰减系数 (每小时衰减率)
        """
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        self._macro_signal = 0.0
        self._verbose = False
        self.news_weight = news_weight
        self.time_decay_lambda = time_decay_lambda
    
    def predict(self, news_items: List[Dict], symbol: str = '') -> Tuple[float, Dict, float]:
        """
        预测情绪信号 P4: 新闻时间衰减 + 置信度增强

        Returns:
            (signal, analysis_dict, confidence)
        """
        news_signal = 0.0
        news_analysis = {}

        if news_items:
            scores, analysis = self.analyze_news(news_items, symbol)
            if scores:
                # 计算时间衰减权重
                now = datetime.now()
                weights = []
                for news in news_items:
                    w = 1.0
                    pub_time = news.get('date') or news.get('publish_time') or news.get('time')
                    if pub_time:
                        try:
                            if isinstance(pub_time, str):
                                pub_dt = datetime.fromisoformat(pub_time[:19])
                            else:
                                pub_dt = pub_time
                            hours_ago = (now - pub_dt).total_seconds() / 3600
                            w = np.exp(-self.time_decay_lambda * max(hours_ago, 0))
                        except Exception:
                            pass
                    weights.append(w)

                total_weight = sum(weights) + 1e-8
                # 加权信号
                weighted_signal = sum(s * w for s, w in zip(scores, weights)) / total_weight

                positives = sum(w for s, w in zip(scores, weights) if s > 0.1)
                negatives = sum(w for s, w in zip(scores, weights) if s < -0.1)
                news_signal = (positives - negatives) / total_weight

                if analysis.get('llm_ratio', 0) > 0.5:
                    active_scores = [s for s in scores if abs(s) > 0.05]
                    news_signal = float(np.mean(active_scores)) if active_scores else weighted_signal

                news_analysis = {
                    'sentiment_score': float(news_signal),
                    'positive_ratio': positives / total_weight,
                    'negative_ratio': negatives / total_weight,
                    'neutral_ratio': max(0, 1 - (positives + negatives) / total_weight),
                    'total_news': len(scores),
                    'llm_ratio': analysis.get('llm_ratio', 0),
                    'time_weighted': True,
                }
            else:
                news_analysis = {'total_news': 0}
        else:
            news_analysis = {'total_news': 0}

        macro_signal = self._macro_signal

        # P4: 提高新闻权重
        fused = news_signal * self.news_weight + macro_signal * (1 - self.news_weight)
        fused = float(np.clip(fused, -1.0, 1.0))

        # 增强置信度计算
        total_news = news_analysis.get('total_news', 0)
        sentiment_intensity = abs(fused)
        conf = 0.35 + min(total_news / 20, 1.0) * 0.20 + sentiment_intensity * 0.20
        # 突发新闻加分
        if total_news >= 5 and sentiment_intensity > 0.3:
            conf = min(conf + 0.05, 0.85)
        conf = min(conf, 0.85)

        analysis = {
            'sentiment_score': float(news_signal),
            'sentiment_intensity': sentiment_intensity,
            'sentiment_consistency': 0.5,
            **news_analysis,
            'macro_signal': macro_signal,
            'fused_signal': fused,
            'news_contribution': news_signal * self.news_weight,
            'macro_contribution': macro_signal * (1 - self.news_weight),
        }

        return (fused, analysis, conf)
    
    def analyze_news(self, news_items: List[Dict], symbol: str = '') -> Tuple[List[float], Dict]:
        """
        分析新闻情绪：优先用缓存，否则用简单 fallback
        """
        scores = []
        llm_count = 0
        
        # 加载此股票的缓存
        cache = self._load_cache(symbol)
        
        for news in news_items:
            title = news.get('title', '')
            cache_key = self._cache_key(title)
            
            if cache_key in cache:
                # 命中缓存
                scores.append(cache[cache_key]['score'])
                llm_count += 1
            else:
                # fallback: 简单关键词
                score = self._simple_score(news)
                scores.append(score)
        
        llm_ratio = llm_count / max(len(scores), 1)
        return scores, {'llm_ratio': llm_ratio, 'llm_count': llm_count}
    
    def _simple_score(self, news: Dict) -> float:
        """简单关键词打分（比原版保守，不会那么偏空）"""
        text = (news.get('title', '') + ' ' + news.get('content', '')).lower()
        pos = sum(1 for kw in self.SIMPLE_POSITIVE if kw in text)
        neg = sum(1 for kw in self.SIMPLE_NEGATIVE if kw in text)
        total = pos + neg
        if total == 0:
            return 0.0
        return (pos - neg) / total
    
    def _cache_key(self, title: str) -> str:
        """生成缓存键"""
        return hashlib.md5(title[:80].encode()).hexdigest()
    
    def _load_cache(self, symbol: str) -> Dict:
        """加载 LLM 情绪缓存"""
        if symbol in self.cache:
            return self.cache[symbol]
        
        cache_file = self.CACHE_DIR / f'{symbol.replace(".","_")}.json'
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    self.cache[symbol] = json.load(f)
                return self.cache[symbol]
            except:
                pass
        
        self.cache[symbol] = {}
        return {}
    
    def load_llm_cache(self, symbol: str):
        """手动批量加载 LLM 分析结果"""
        cache_file = self.CACHE_DIR / f'{symbol.replace(".","_")}.json'
        data = {}
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    data = json.load(f)
            except:
                pass
        self.cache[symbol] = data


# 测试
if __name__ == '__main__':
    print('=== LLM Sentiment Tower Test ===')
    tower = LLMSentimentTower()
    
    loader = DataLoader(cache_dir='data')
    news = loader.load_news('600519.SH', days=30)
    
    signal, analysis, conf = tower.predict(news, symbol='600519.SH')
    print(f'Signal: {signal:+.3f}')
    print(f'Confidence: {conf:.3f}')
    print(f'Analysis: pos={analysis.get("positive_ratio",0):.1%} '
          f'neg={analysis.get("negative_ratio",0):.1%} '
          f'total={analysis.get("total_news",0)}')
