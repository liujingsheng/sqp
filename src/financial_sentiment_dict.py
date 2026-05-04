"""
中文金融情感词典 - 优化的舆情分析
基于专业金融术语的情感极性标注
"""

from typing import Dict, List, Tuple
import json
import os


class FinancialSentimentDictionary:
    """中文金融情感词典"""
    
    def __init__(self):
        self.positive_words = self._load_positive_dict()
        self.negative_words = self._load_negative_dict()
        self.intensifiers = self._load_intensifiers()  # 程度副词
        self.negators = self._load_negators()  # 否定词
        self.sector_specific = self._load_sector_specific()
    
    def _load_positive_dict(self) -> Dict[str, float]:
        """加载正面词汇及其权重"""
        return {
            # 强烈正面 (权重 1.0)
            '暴涨': 1.0, '涨停': 1.0, '创新高': 1.0, '重大利好': 1.0, 
            '重组成功': 1.0, '业绩暴增': 1.0, '超预期': 1.0,
            
            # 中等正面 (权重 0.7)
            '上涨': 0.7, '增长': 0.7, '盈利': 0.7, '突破': 0.7,
            '收购': 0.7, '中标': 0.7, '签约': 0.7, '分红': 0.7,
            '回购': 0.7, '预增': 0.7, '扭亏': 0.7, '放量': 0.7,
            
            # 轻微正面 (权重 0.4)
            '反弹': 0.4, '回升': 0.4, '企稳': 0.4, '向好': 0.4,
            '乐观': 0.4, '看好': 0.4, '上调': 0.4, '增持': 0.4,
            '买入': 0.4, '推荐': 0.4, '符合预期': 0.4, '稳健': 0.4
        }
    
    def _load_negative_dict(self) -> Dict[str, float]:
        """加载负面词汇及其权重"""
        return {
            # 强烈负面 (权重 -1.0)
            '暴跌': -1.0, '跌停': -1.0, '崩盘': -1.0, '重大利空': -1.0,
            '退市': -1.0, '亏损': -1.0, '违约': -1.0, '调查': -1.0,
            '立案': -1.0, '处罚': -1.0, '诉讼': -1.0, '业绩暴雷': -1.0,
            
            # 中等负面 (权重 -0.7)
            '下跌': -0.7, '下滑': -0.7, '亏损': -0.7, '风险': -0.7,
            '减持': -0.7, '抛售': -0.7, '下调': -0.7, '降级': -0.7,
            '卖出': -0.7, '谨慎': -0.7, '担忧': -0.7, '缩量': -0.7,
            
            # 轻微负面 (权重 -0.4)
            '回调': -0.4, '调整': -0.4, '承压': -0.4, '波动': -0.4,
            '悲观': -0.4, '看空': -0.4, '减持': -0.4, '观望': -0.4
        }
    
    def _load_intensifiers(self) -> Dict[str, float]:
        """加载程度副词及其强度"""
        return {
            '大幅': 1.5, '显著': 1.3, '明显': 1.2, '持续': 1.2,
            '快速': 1.2, '强劲': 1.3, '强劲': 1.3, '急剧': 1.4,
            '小幅': 0.7, '略有': 0.6, '有所': 0.8, '略微': 0.6,
            '非常': 1.4, '极其': 1.5, '特别': 1.4, '相当': 1.2
        }
    
    def _load_negators(self) -> List[str]:
        """加载否定词"""
        return ['不', '未', '没有', '无', '非', '莫', '勿', '别', '未能', '无法']
    
    def _load_sector_specific(self) -> Dict[str, Dict[str, float]]:
        """加载行业特定术语"""
        return {
            'banking': {
                '不良贷款': -0.8, '拨备': -0.3, '息差': 0.5, '资本充足': 0.6
            },
            'tech': {
                '研发': 0.5, '专利': 0.6, '创新': 0.7, '迭代': 0.4
            },
            'real_estate': {
                '去化': 0.5, '土储': 0.4, '预售': 0.3, '负债': -0.6
            }
        }
    
    def analyze(self, text: str) -> Tuple[float, Dict]:
        """
        分析文本情感
        
        Args:
            text: 待分析的文本
            
        Returns:
            sentiment_score: 情感得分 (-1 到 1)
            details: 详细分析结果
        """
        if not text:
            return 0, {'words_found': [], 'intensifiers': [], 'negators': []}
        
        # 分词（简化版本，实际应该用 jieba）
        words = self._simple_tokenize(text)
        
        total_score = 0
        found_positive = []
        found_negative = []
        found_intensifiers = []
        found_negators = []
        
        i = 0
        while i < len(words):
            word = words[i]
            
            # 检查否定词
            is_negated = False
            if i > 0 and words[i-1] in self.negators:
                is_negated = True
                found_negators.append(words[i-1])
            
            # 检查程度副词
            intensifier = 1.0
            if i > 0 and words[i-1] in self.intensifiers:
                intensifier = self.intensifiers[words[i-1]]
                found_intensifiers.append(words[i-1])
            
            # 检查情感词
            if word in self.positive_words:
                score = self.positive_words[word] * intensifier
                if is_negated:
                    score = -score * 0.5  # 否定后减弱
                total_score += score
                found_positive.append((word, score))
            
            elif word in self.negative_words:
                score = self.negative_words[word] * intensifier
                if is_negated:
                    score = -score * 0.5
                total_score += score
                found_negative.append((word, score))
            
            i += 1
        
        # 归一化到 [-1, 1]
        if total_score > 1:
            total_score = 1
        elif total_score < -1:
            total_score = -1
        
        details = {
            'words_found': {
                'positive': found_positive,
                'negative': found_negative
            },
            'intensifiers': found_intensifiers,
            'negators': found_negators,
            'raw_score': total_score
        }
        
        return total_score, details
    
    def _simple_tokenize(self, text: str) -> List[str]:
        """简单分词（按长度匹配）"""
        # 实际应该使用 jieba 分词
        # 这里使用简化版本
        words = []
        i = 0
        while i < len(text):
            matched = False
            # 尝试匹配 4 字词
            if i + 4 <= len(text):
                word = text[i:i+4]
                if word in self.positive_words or word in self.negative_words:
                    words.append(word)
                    i += 4
                    matched = True
            
            # 尝试匹配 3 字词
            if not matched and i + 3 <= len(text):
                word = text[i:i+3]
                if word in self.positive_words or word in self.negative_words:
                    words.append(word)
                    i += 3
                    matched = True
            
            # 尝试匹配 2 字词
            if not matched and i + 2 <= len(text):
                word = text[i:i+2]
                if (word in self.positive_words or word in self.negative_words or 
                    word in self.intensifiers or word in self.negators):
                    words.append(word)
                    i += 2
                    matched = True
            
            # 单字
            if not matched:
                words.append(text[i])
                i += 1
        
        return words
    
    def get_sentiment_label(self, score: float) -> str:
        """将情感得分转换为标签"""
        if score > 0.3:
            return "强烈正面"
        elif score > 0.1:
            return "正面"
        elif score > -0.1:
            return "中性"
        elif score > -0.3:
            return "负面"
        else:
            return "强烈负面"


# 便捷函数
def analyze_financial_sentiment(text: str) -> Tuple[float, str, Dict]:
    """
    分析金融文本情感的便捷函数
    
    Returns:
        score: 情感得分
        label: 情感标签
        details: 详细分析
    """
    dictionary = FinancialSentimentDictionary()
    score, details = dictionary.analyze(text)
    label = dictionary.get_sentiment_label(score)
    return score, label, details
