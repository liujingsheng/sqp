#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
股票智能推荐系统
基于上涨概率、技术面、情绪面等多维度评分，自动推荐优质股票
推荐列表最多保留 10 支股票
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
import numpy as np

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

class StockRecommender:
    """股票智能推荐器"""
    
    def __init__(self):
        self.recommendation_file = PROJECT_ROOT / 'recommended_stocks.json'
        self.recommendation_log = PROJECT_ROOT / 'recommendation.log'
        self.max_recommendations = 10  # 最多推荐 10 支股票
        
        # 推荐评分权重配置
        self.weights = {
            'prediction_score': 0.35,      # 预测分数权重 35%
            'confidence': 0.25,            # 置信度权重 25%
            'momentum': 0.20,              # 动量指标权重 20%
            'sentiment': 0.15,             # 情绪面权重 15%
            'volume_trend': 0.05           # 成交量趋势权重 5%
        }
        
        # 加载现有推荐列表
        self.recommendations = self._load_recommendations()
    
    def log(self, message: str, level: str = 'INFO'):
        """记录日志"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] [{level}] {message}\n"
        print(log_entry.strip())
        with open(self.recommendation_log, 'a', encoding='utf-8') as f:
            f.write(log_entry)
    
    def _load_recommendations(self) -> List[Dict]:
        """加载现有推荐列表"""
        if self.recommendation_file.exists():
            try:
                with open(self.recommendation_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.log(f"已加载推荐列表：{len(data)} 支股票")
                    return data
            except Exception as e:
                self.log(f"加载推荐列表失败：{e}", 'ERROR')
                return []
        return []
    
    def _save_recommendations(self):
        """保存推荐列表"""
        try:
            # 只保留前 10 支
            self.recommendations = self.recommendations[:self.max_recommendations]
            
            with open(self.recommendation_file, 'w', encoding='utf-8') as f:
                json.dump(self.recommendations, f, ensure_ascii=False, indent=2)
            
            self.log(f"✅ 推荐列表已保存：{len(self.recommendations)} 支股票")
        except Exception as e:
            self.log(f"保存推荐列表失败：{e}", 'ERROR')
    
    def calculate_recommendation_score(self, prediction: Dict) -> float:
        """
        计算股票推荐分数（0-100）
        
        Args:
            prediction: 预测结果字典，包含 score, confidence, news 等信息
        
        Returns:
            推荐分数（0-100）
        """
        score = 0.0
        
        # 1. 预测分数（归一化到 0-100）
        pred_score = prediction.get('score', 0)
        # 将 -0.1 到 0.1 的分数映射到 0-100
        normalized_pred = ((pred_score + 0.1) / 0.2) * 100
        normalized_pred = max(0, min(100, normalized_pred))
        score += normalized_pred * self.weights['prediction_score']
        
        # 2. 置信度（已经是 0-100）
        confidence = prediction.get('confidence', 50)
        score += confidence * self.weights['confidence']
        
        # 3. 动量指标（基于预测价格趋势）
        predicted_prices = prediction.get('predicted_prices', [])
        if len(predicted_prices) >= 5:
            # 计算前 5 天的平均涨幅
            momentum = (predicted_prices[4] - predicted_prices[0]) / predicted_prices[0] * 100 if predicted_prices[0] > 0 else 0
            momentum_score = max(0, min(100, momentum * 5 + 50))  # 映射到 0-100
            score += momentum_score * self.weights['momentum']
        else:
            score += 50 * self.weights['momentum']  # 默认中性
        
        # 4. 情绪面（基于新闻 sentiment）
        news_list = prediction.get('news', [])
        if news_list and len(news_list) > 0:
            positive_count = sum(1 for n in news_list if n.get('sentiment', {}).get('level') == 'positive')
            neutral_count = sum(1 for n in news_list if n.get('sentiment', {}).get('level') == 'neutral')
            negative_count = sum(1 for n in news_list if n.get('sentiment', {}).get('level') == 'negative')
            
            total = len(news_list)
            sentiment_score = ((positive_count * 100 + neutral_count * 50 + negative_count * 0) / total)
            score += sentiment_score * self.weights['sentiment']
        else:
            score += 50 * self.weights['sentiment']  # 无新闻时默认中性
        
        # 5. 成交量趋势（简化版，基于预测结果中的成交量信息）
        volume_trend = prediction.get('volume_trend', 'neutral')
        if volume_trend == 'increasing':
            volume_score = 80
        elif volume_trend == 'decreasing':
            volume_score = 30
        else:
            volume_score = 50
        score += volume_score * self.weights['volume_trend']
        
        return round(score, 2)
    
    def generate_recommendation(self, prediction: Dict) -> Optional[Dict]:
        """
        基于预测结果生成推荐条目
        
        Args:
            prediction: 预测结果字典
        
        Returns:
            推荐条目字典，如果不符合推荐条件则返回 None
        """
        # 只推荐预测成功的股票
        if prediction.get('status') != 'success':
            return None
        
        # 只推荐看涨或强烈看涨的股票（score > 0.01）
        if prediction.get('score', 0) <= 0.01:
            return None
        
        # 计算推荐分数
        rec_score = self.calculate_recommendation_score(prediction)
        
        # 只推荐分数 >= 60 的股票
        if rec_score < 60:
            return None
        
        # 生成推荐等级
        if rec_score >= 85:
            rating = "⭐⭐⭐⭐⭐ 强烈推荐"
        elif rec_score >= 75:
            rating = "⭐⭐⭐⭐ 推荐"
        elif rec_score >= 65:
            rating = "⭐⭐⭐ 关注"
        else:
            rating = "⭐⭐ 观察"
        
        recommendation = {
            'symbol': prediction['symbol'],
            'name': prediction['name'],
            'sector': prediction.get('sector', '未知'),
            'recommendation_score': rec_score,
            'rating': rating,
            'prediction_score': prediction.get('score', 0),
            'confidence': prediction.get('confidence', 50),
            'current_price': prediction.get('current_price', 0),
            'predicted_direction': prediction.get('direction', '未知'),
            'added_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'reason': self._generate_recommendation_reason(prediction, rec_score)
        }
        
        return recommendation
    
    def _generate_recommendation_reason(self, prediction: Dict, score: float) -> str:
        """生成推荐理由"""
        reasons = []
        
        # 预测分数高
        if prediction.get('score', 0) > 0.03:
            reasons.append("预测上涨概率高")
        
        # 置信度高
        if prediction.get('confidence', 0) > 70:
            reasons.append("模型置信度高")
        
        # 动量好
        predicted_prices = prediction.get('predicted_prices', [])
        if len(predicted_prices) >= 3 and predicted_prices[2] > predicted_prices[0] * 1.02:
            reasons.append("短期动量强劲")
        
        # 情绪面好
        news_list = prediction.get('news', [])
        if news_list:
            positive_count = sum(1 for n in news_list if n.get('sentiment', {}).get('level') == 'positive')
            if positive_count > len(news_list) * 0.5:
                reasons.append("新闻情绪偏多")
        
        if not reasons:
            reasons.append("综合评分良好")
        
        return " | ".join(reasons)
    
    def update_recommendations(self, predictions: List[Dict]) -> List[Dict]:
        """
        更新推荐列表
        
        Args:
            predictions: 所有股票的预测结果列表
        
        Returns:
            更新后的推荐列表
        """
        self.log("🔄 开始更新推荐列表...")
        
        new_recommendations = []
        
        # 为每只股票生成推荐
        for pred in predictions:
            rec = self.generate_recommendation(pred)
            if rec:
                new_recommendations.append(rec)
                self.log(f"✅ 新增推荐：{rec['name']} ({rec['symbol']}) - 分数：{rec['recommendation_score']}")
        
        # 按推荐分数降序排序
        new_recommendations.sort(key=lambda x: x['recommendation_score'], reverse=True)
        
        # 合并现有推荐和新推荐（去重）
        existing_symbols = {rec['symbol'] for rec in self.recommendations}
        
        for rec in new_recommendations:
            if rec['symbol'] not in existing_symbols:
                self.recommendations.append(rec)
            else:
                # 更新已有推荐
                for i, existing in enumerate(self.recommendations):
                    if existing['symbol'] == rec['symbol']:
                        # 如果新分数更高，则更新
                        if rec['recommendation_score'] > existing['recommendation_score']:
                            self.recommendations[i] = rec
                            self.log(f"🔄 更新推荐：{rec['name']} - 新分数：{rec['recommendation_score']}")
                        break
        
        # 重新排序并截取前 10 支
        self.recommendations.sort(key=lambda x: x['recommendation_score'], reverse=True)
        self.recommendations = self.recommendations[:self.max_recommendations]
        
        # 保存
        self._save_recommendations()
        
        return self.recommendations
    
    def get_recommendations(self) -> List[Dict]:
        """获取当前推荐列表"""
        return self.recommendations
    
    def generate_recommendation_report(self) -> str:
        """生成推荐报告（Markdown 格式）"""
        report = []
        
        report.append("# 🌟 智能股票推荐\n\n")
        report.append(f"**更新时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.append(f"**推荐数量**: {len(self.recommendations)} / {self.max_recommendations}\n\n")
        report.append("---\n\n")
        
        if not self.recommendations:
            report.append("😕 暂无推荐股票\n\n")
            report.append("当前没有符合推荐条件的股票，请等待下次预测更新。\n")
        else:
            report.append("## 📊 推荐列表\n\n")
            
            for i, rec in enumerate(self.recommendations, 1):
                report.append(f"### {i}. {rec['name']} ({rec['symbol']})\n\n")
                report.append(f"- **推荐等级**: {rec['rating']}\n")
                report.append(f"- **推荐分数**: {rec['recommendation_score']:.1f} / 100\n")
                report.append(f"- **所属板块**: {rec['sector']}\n")
                report.append(f"- **预测方向**: {rec['predicted_direction']}\n")
                report.append(f"- **当前价格**: ¥{rec['current_price']:.2f}\n")
                report.append(f"- **预测分数**: {rec['prediction_score']:.4f}\n")
                report.append(f"- **置信度**: {rec['confidence']:.1f}%\n")
                report.append(f"- **推荐理由**: {rec['reason']}\n")
                report.append(f"- **加入时间**: {rec['added_time']}\n")
                report.append("\n")
            
            report.append("---\n\n")
            report.append("## 💡 使用说明\n\n")
            report.append("- 推荐列表每日更新，保留前 10 支评分最高的股票\n")
            report.append("- 推荐分数 >= 85：强烈推荐，可重点关注\n")
            report.append("- 推荐分数 75-84：推荐，值得关注\n")
            report.append("- 推荐分数 65-74：关注，保持观察\n")
            report.append("- 推荐分数 60-64：观察，谨慎考虑\n\n")
            report.append("**风险提示**:\n")
            report.append("- 以上推荐仅供参考，不构成投资建议\n")
            report.append("- 请结合个人风险承受能力决策\n")
            report.append("- 市场有风险，投资需谨慎\n")
        
        return ''.join(report)
    
    def remove_stock(self, symbol: str) -> bool:
        """
        手动移除某支股票
        
        Args:
            symbol: 股票代码
        
        Returns:
            是否成功移除
        """
        for i, rec in enumerate(self.recommendations):
            if rec['symbol'] == symbol:
                removed = self.recommendations.pop(i)
                self._save_recommendations()
                self.log(f"❌ 已移除推荐：{removed['name']} ({symbol})")
                return True
        return False
    
    def clear_recommendations(self):
        """清空推荐列表"""
        self.recommendations = []
        self._save_recommendations()
        self.log("🗑️ 已清空推荐列表")


if __name__ == '__main__':
    # 测试代码
    recommender = StockRecommender()
    
    # 模拟预测数据
    mock_predictions = [
        {
            'symbol': '600519.SH',
            'name': '贵州茅台',
            'sector': '白酒',
            'status': 'success',
            'score': 0.045,
            'confidence': 78.5,
            'current_price': 1750.00,
            'direction': '上涨',
            'predicted_prices': [1750, 1765, 1780, 1795, 1810],
            'news': [
                {'sentiment': {'level': 'positive'}},
                {'sentiment': {'level': 'positive'}},
                {'sentiment': {'level': 'neutral'}}
            ],
            'volume_trend': 'increasing'
        },
        {
            'symbol': '00700.HK',
            'name': '腾讯控股',
            'sector': '互联网',
            'status': 'success',
            'score': 0.038,
            'confidence': 72.0,
            'current_price': 380.50,
            'direction': '上涨',
            'predicted_prices': [380.5, 385, 390, 395, 400],
            'news': [
                {'sentiment': {'level': 'positive'}},
                {'sentiment': {'level': 'neutral'}}
            ],
            'volume_trend': 'neutral'
        }
    ]
    
    # 更新推荐
    recommendations = recommender.update_recommendations(mock_predictions)
    
    # 生成报告
    report = recommender.generate_recommendation_report()
    print("\n" + "="*60 + "\n")
    print(report)
