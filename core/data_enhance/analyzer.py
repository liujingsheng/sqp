"""
财报分析引擎 - 基本面因子增强
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime


class FinancialAnalyzer:
    """基本面分析"""

    def analyze(self, symbol: str) -> Dict:
        """财报分析"""
        code = symbol.replace('.SH', '').replace('.SZ', '')
        result = {
            'symbol': symbol,
            'status': 'success',
            'fundamentals': {},
            'growth': {},
            'valuation': {},
            'score': 0,
        }

        try:
            import akshare as ak

            # 1. 财务指标
            try:
                df = ak.stock_financial_abstract_ths(symbol=code)
                if df is not None and len(df) > 0:
                    latest = df.iloc[0]
                    result['fundamentals'] = {
                        'eps': float(latest.get('基本每股收益', 0)),
                        'roe': float(latest.get('净资产收益率', 0)),
                        'revenue': float(latest.get('营业收入', 0)),
                        'profit': float(latest.get('净利润', 0)),
                        'total_assets': float(latest.get('总资产', 0)),
                    }
            except:
                pass

            # 2. 估值指标
            try:
                df_val = ak.stock_a_lg_indicator(symbol=code)
                if df_val is not None and len(df_val) > 0:
                    latest = df_val.iloc[-1]
                    result['valuation'] = {
                        'pe': float(latest.get('pe', 0)),
                        'pb': float(latest.get('pb', 0)),
                        'pe_ttm': float(latest.get('pe_ttm', 0)),
                    }
            except:
                pass

            # 3. 综合评分
            score = 50  # 基础分
            f = result['fundamentals']
            if f.get('roe', 0) > 15:
                score += 15
            elif f.get('roe', 0) > 10:
                score += 10
            if f.get('eps', 0) > 1:
                score += 10
            result['score'] = min(score, 100)

        except Exception as e:
            result['status'] = 'error'
            result['error'] = str(e)[:80]

        return result


class NewsNLPAnalyzer:
    """新闻NLP增强分析"""

    def __init__(self):
        self.keywords = {
            '利好': ['增长', '突破', '中标', '签约', '回购', '增持', '利好', '新高', '放量', '突破'],
            '利空': ['下跌', '减持', '亏损', '诉讼', '处罚', '风险', '降级', '利空', '预警'],
            '政策': ['政策', '扶持', '补贴', '减税', '降准', '降息', '改革'],
            '财报': ['营收', '净利润', '毛利率', 'ROE', 'EPS', '分红', '送转'],
        }

    def analyze_news_batch(self, news_list: list) -> Dict:
        """批量分析新闻情绪"""
        if not news_list:
            return {'sentiment': 'neutral', 'score': 0.5, 'hot_topics': [], 'news_count': 0}

        total_sentiment = 0
        topics = {}
        positive_count = 0
        negative_count = 0

        for news in news_list:
            title = news.get('title', '') + ' ' + news.get('content', '')[:200]
            sentiment = self._analyze_single(title)

            if sentiment['score'] > 0.6:
                positive_count += 1
            elif sentiment['score'] < 0.4:
                negative_count += 1

            total_sentiment += sentiment['score']
            for topic in sentiment['topics']:
                topics[topic] = topics.get(topic, 0) + 1

        avg_sentiment = total_sentiment / len(news_list)

        if avg_sentiment > 0.55:
            sentiment_label = 'positive'
        elif avg_sentiment < 0.45:
            sentiment_label = 'negative'
        else:
            sentiment_label = 'neutral'

        return {
            'sentiment': sentiment_label,
            'score': round(avg_sentiment, 3),
            'positive_count': positive_count,
            'negative_count': negative_count,
            'news_count': len(news_list),
            'hot_topics': sorted(topics.items(), key=lambda x: -x[1])[:5],
        }

    def _analyze_single(self, text: str) -> Dict:
        """单条新闻分析"""
        if not text:
            return {'score': 0.5, 'topics': []}

        text_lower = text.lower()
        score = 0.5
        found_topics = []

        for category, words in self.keywords.items():
            for word in words:
                if word in text_lower:
                    if category == '利好':
                        score += 0.05
                    elif category == '利空':
                        score -= 0.05
                    found_topics.append(category)
                    break

        return {
            'score': np.clip(score, 0, 1),
            'topics': list(set(found_topics)),
        }


class DataEnhancer:
    """数据增强 - 多源数据聚合"""

    def __init__(self):
        self.news_nlp = NewsNLPAnalyzer()
        self.finance = FinancialAnalyzer()

    def enhance_prediction(self, symbol: str, current_prediction: Dict) -> Dict:
        """增强预测结果 - 加入基本面+新闻NLP"""
        # 基本面分析
        financial = self.finance.analyze(symbol)

        # 获取新闻
        from src.data_loader import DataLoader
        loader = DataLoader()
        news_data = loader.load_news(symbol, days=30)
        if isinstance(news_data, dict):
            news_list = news_data.get('news', [])
        else:
            news_list = news_data or []

        # NLP分析
        nlp_result = self.news_nlp.analyze_news_batch(news_list)

        # 综合调整
        confidence_adjust = 0
        if nlp_result['sentiment'] == 'positive':
            confidence_adjust += 0.03
        elif nlp_result['sentiment'] == 'negative':
            confidence_adjust -= 0.03

        if financial['score'] > 70:
            confidence_adjust += 0.02

        return {
            'symbol': symbol,
            'base_prediction': current_prediction,
            'financial_score': financial['score'],
            'news_sentiment': nlp_result['sentiment'],
            'news_score': nlp_result['score'],
            'news_topics': nlp_result['hot_topics'],
            'confidence_adjustment': round(confidence_adjust, 3),
        }


if __name__ == '__main__':
    print("📊 数据增强引擎测试")

    # 基本面
    fa = FinancialAnalyzer()
    r = fa.analyze('600519.SH')
    print(f"  茅台基本面: 评分{r.get('score',0)}")

    # NLP
    nlp = NewsNLPAnalyzer()
    news = [
        {'title': '贵州茅台营收增长15%，净利润创新高'},
        {'title': '白酒行业迎来政策利好，龙头持续受益'},
    ]
    nr = nlp.analyze_news_batch(news)
    print(f"  新闻NLP: {nr['sentiment']}({nr['score']:.0%}) 热点: {[t[0] for t in nr['hot_topics']]}")

    # 增强
    de = DataEnhancer()
    er = de.enhance_prediction('600519.SH', {})
    print(f"  增强调整: {er['confidence_adjustment']:+.1%}")
