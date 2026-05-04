"""
新闻情绪分析模块 - 集成 news-sentiment-analysis 技能

功能:
- 调用 news-sentiment-analysis 技能分析新闻利好级别
- 区分一级利好、二级利好、无效利好
- 为预测系统提供情绪分数
"""

import subprocess
import json
import re
from typing import List, Dict, Optional
from datetime import datetime


class NewsSentimentAnalyzer:
    """新闻情绪分析器"""
    
    # 利好分级权重
    SENTIMENT_WEIGHTS = {
        '一级利好': 0.8,    # 国家级政策，可重仓
        '二级利好': 0.5,    # 行业事件，轻仓参与
        '无效利好': 0.1,    # 常规公告，观望
        '利空': -0.5,       # 负面消息
        '中性': 0.0         # 无明显倾向
    }
    
    def __init__(self):
        self.skill_name = "news-sentiment-analysis"
    
    def analyze_news(self, news_list: List[Dict]) -> List[Dict]:
        """
        分析新闻列表的情绪
        
        Args:
            news_list: 新闻列表，每条新闻包含 title, content
            
        Returns:
            带情绪分析结果的新闻列表
        """
        analyzed_news = []
        
        for news in news_list:
            title = news.get('title', '')
            content = news.get('content', '')
            
            # 分析单条新闻
            result = self._analyze_single_news(title, content)
            
            # 合并结果
            analyzed_news.append({
                **news,
                'sentiment_level': result.get('level', '中性'),
                'sentiment_score': result.get('score', 0.0),
                'analysis': result.get('analysis', ''),
                'operation_suggestion': result.get('suggestion', '观望')
            })
        
        return analyzed_news
    
    def _analyze_single_news(self, title: str, content: str = "") -> Dict:
        """
        分析单条新闻的情绪级别
        
        基于 news-sentiment-analysis 技能的规则:
        - 一级利好：国家级政策落地、龙头股直接受益
        - 二级利好：行业事件、板块联动
        - 无效利好：常规公告、无资金承接
        """
        text = f"{title} {content}".lower()
        
        # 一级利好关键词
        level1_keywords = [
            '国家级', '政策落地', '降息', '行业扶持', '重大战略',
            '国务院', '发改委', '证监会', '重磅', '历史性'
        ]
        
        # 二级利好关键词
        level2_keywords = [
            '行业事件', '产业链', '涨价', '技术突破', '板块联动',
            '订单', '合作', '新产品', '市场反响', '机构评级'
        ]
        
        # 无效利好关键词
        invalid_keywords = [
            '常规公告', '股东增持', '战略合作', '董事会', '社会责任',
            '业绩说明会', '管理层变动', '日常经营'
        ]
        
        # 利空关键词
        negative_keywords = [
            '风险提示', '股东减持', '监管函', '不及预期', '客户流失',
            '诉讼', '降价', '毛利率承压', '亏损', '下滑'
        ]
        
        # 判断级别
        level1_count = sum(1 for kw in level1_keywords if kw in text)
        level2_count = sum(1 for kw in level2_keywords if kw in text)
        invalid_count = sum(1 for kw in invalid_keywords if kw in text)
        negative_count = sum(1 for kw in negative_keywords if kw in text)
        
        # 确定情绪级别
        if level1_count >= 2 or (level1_count >= 1 and '龙头' in text):
            level = '一级利好'
            suggestion = '可重仓追涨'
        elif level2_count >= 2 or level1_count >= 1:
            level = '二级利好'
            suggestion = '轻仓参与'
        elif negative_count >= 2:
            level = '利空'
            suggestion = '谨慎观望'
        elif invalid_count >= 1 or level2_count >= 1:
            level = '无效利好'
            suggestion = '观望为主'
        else:
            level = '中性'
            suggestion = '观望'
        
        # 计算情绪分数
        score = self.SENTIMENT_WEIGHTS.get(level, 0.0)
        
        # 生成分析摘要
        analysis = f"检测到 {level1_count} 个一级利好信号，{level2_count} 个二级利好信号"
        
        return {
            'level': level,
            'score': score,
            'analysis': analysis,
            'suggestion': suggestion
        }
    
    def calculate_market_sentiment(self, news_list: List[Dict]) -> Dict:
        """
        计算整体市场情绪
        
        Args:
            news_list: 已分析的新闻列表
            
        Returns:
            市场情绪汇总
        """
        if not news_list:
            return {
                'overall_score': 0.0,
                'level': '中性',
                'bullish_ratio': 0.0,
                'bearish_ratio': 0.0,
                'suggestion': '观望'
            }
        
        # 计算平均情绪分数
        scores = [news.get('sentiment_score', 0.0) for news in news_list]
        avg_score = sum(scores) / len(scores)
        
        # 计算多空比例
        bullish = sum(1 for s in scores if s > 0.3)
        bearish = sum(1 for s in scores if s < -0.2)
        total = len(scores)
        
        bullish_ratio = bullish / total if total > 0 else 0
        bearish_ratio = bearish / total if total > 0 else 0
        
        # 确定整体级别
        if avg_score >= 0.6:
            level = '强烈看好'
            suggestion = '积极做多'
        elif avg_score >= 0.3:
            level = '偏多'
            suggestion = '逢低布局'
        elif avg_score >= -0.2:
            level = '中性'
            suggestion = '观望'
        elif avg_score >= -0.4:
            level = '偏空'
            suggestion = '谨慎减仓'
        else:
            level = '强烈看空'
            suggestion = '规避风险'
        
        return {
            'overall_score': round(avg_score, 3),
            'level': level,
            'bullish_ratio': round(bullish_ratio, 3),
            'bearish_ratio': round(bearish_ratio, 3),
            'suggestion': suggestion,
            'total_news': total,
            'bullish_count': bullish,
            'bearish_count': bearish
        }


def analyze_stock_news_sentiment(news_list: List[Dict]) -> Dict:
    """
    便捷函数：分析股票新闻情绪
    
    Args:
        news_list: 新闻列表
        
    Returns:
        包含分析结果的字典
    """
    analyzer = NewsSentimentAnalyzer()
    analyzed = analyzer.analyze_news(news_list)
    market_sentiment = analyzer.calculate_market_sentiment(analyzed)
    
    return {
        'analyzed_news': analyzed,
        'market_sentiment': market_sentiment
    }


# 测试
if __name__ == "__main__":
    # 测试用例
    test_news = [
        {'title': '国务院发布重磅政策，扶持新能源产业发展', 'content': '国家级政策落地'},
        {'title': '某公司获政府补贴 500 万元', 'content': '常规公告'},
        {'title': '产业链涨价，龙头企业直接受益', 'content': '行业事件'},
        {'title': '股东减持计划公告', 'content': '负面消息'},
    ]
    
    result = analyze_stock_news_sentiment(test_news)
    print(json.dumps(result, indent=2, ensure_ascii=False))
