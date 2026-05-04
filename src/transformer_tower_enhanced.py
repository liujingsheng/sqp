#!/usr/bin/env python3
"""
Transformer 塔 - 增强版

使用自注意力机制捕捉长距离依赖关系，识别关键时间点的模式。
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime


class TransformerTowerEnhanced:
    """增强版 Transformer 分析塔"""
    
    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent
        self.data_cache = {}
        
    def load_price_data(self, symbol: str, days: int = 60) -> Optional[pd.DataFrame]:
        """加载价格数据"""
        # 尝试多种文件名格式
        possible_files = [
            self.data_dir / 'data' / f'{symbol}_daily.csv',
            self.data_dir / 'data' / f'{symbol.replace(".", "_")}_price_{days}d.parquet',
            self.data_dir / 'data' / f'{symbol}_price_{days}d.parquet',
        ]
        
        for data_file in possible_files:
            if data_file.exists():
                if data_file.suffix == '.parquet':
                    df = pd.read_parquet(data_file)
                    if 'date' not in df.columns and 'trade_date' in df.columns:
                        df['date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
                    elif 'date' not in df.columns:
                        df['date'] = pd.to_datetime(df.index)
                else:
                    df = pd.read_csv(data_file, parse_dates=['date'])
                
                df = df.sort_values('date').tail(days)
                return df
        
        return None
    
    def compute_positional_encoding(self, seq_len: int, d_model: int = 64) -> np.ndarray:
        """计算位置编码"""
        position = np.arange(seq_len).reshape(-1, 1)
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        
        pe = np.zeros((seq_len, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        return pe
    
    def compute_attention_weights(self, features: np.ndarray) -> np.ndarray:
        """
        计算简化的自注意力权重
        
        Args:
            features: 特征矩阵 (seq_len, feature_dim)
            
        Returns:
            attention_weights: 注意力权重矩阵 (seq_len, seq_len)
        """
        # 简化的注意力机制：计算特征之间的相关性
        # 实际生产环境应该使用完整的 QKV 注意力
        
        # 归一化特征
        features_norm = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
        
        # 计算注意力分数（余弦相似度）
        norm = np.linalg.norm(features_norm, axis=1, keepdims=True)
        features_unit = features_norm / (norm + 1e-8)
        
        # 注意力权重矩阵
        attention = np.dot(features_unit, features_unit.T)
        
        # Softmax 归一化
        attention_exp = np.exp(attention - attention.max(axis=1, keepdims=True))
        attention_weights = attention_exp / (attention_exp.sum(axis=1, keepdims=True) + 1e-8)
        
        return attention_weights
    
    def identify_key_patterns(self, df: pd.DataFrame, attention_weights: np.ndarray) -> List[Dict]:
        """
        识别关键模式
        
        Returns:
            关键时间点及其重要性
        """
        # 计算每个时间点的总注意力
        attention_sum = attention_weights.sum(axis=1)
        
        # 找出注意力最高的时间点
        top_indices = np.argsort(attention_sum)[-5:][::-1]  # 前 5 个关键点
        
        patterns = []
        for idx in top_indices:
            if idx < len(df):
                row = df.iloc[idx]
                patterns.append({
                    'date': str(row['date'])[:10],
                    'attention_score': float(attention_sum[idx]),
                    'price': float(row['close']),
                    'change_pct': float(row['pct_change']) if 'pct_change' in row else 0.0,
                    'volume': float(row['volume']) if 'volume' in row else 0.0,
                    'pattern_type': self._classify_pattern(df, idx)
                })
        
        return patterns
    
    def _classify_pattern(self, df: pd.DataFrame, idx: int) -> str:
        """分类模式类型"""
        if idx >= len(df) - 1:
            return 'current'
        
        current = df.iloc[idx]
        next_day = df.iloc[idx + 1]
        
        # 判断是转折点还是延续点
        if 'pct_change' in current:
            if abs(current['pct_change']) > 5:
                return 'large_move'
            elif current['pct_change'] * next_day.get('pct_change', 0) < 0:
                return 'reversal'
            else:
                return 'continuation'
        
        return 'normal'
    
    def detect_trend_changes(self, df: pd.DataFrame, window: int = 5) -> List[Dict]:
        """检测趋势变化点"""
        changes = []
        
        if len(df) < window * 2:
            return changes
        
        # 计算移动平均
        df['ma_short'] = df['close'].rolling(window=window).mean()
        df['ma_long'] = df['close'].rolling(window=window*2).mean()
        
        # 检测金叉/死叉
        for i in range(window, len(df) - 1):
            prev_diff = df.iloc[i-1]['ma_short'] - df.iloc[i-1]['ma_long']
            curr_diff = df.iloc[i]['ma_short'] - df.iloc[i]['ma_long']
            
            if prev_diff < 0 and curr_diff > 0:
                changes.append({
                    'date': str(df.iloc[i]['date'])[:10],
                    'type': 'golden_cross',
                    'signal': 'bullish'
                })
            elif prev_diff > 0 and curr_diff < 0:
                changes.append({
                    'date': str(df.iloc[i]['date'])[:10],
                    'type': 'death_cross',
                    'signal': 'bearish'
                })
        
        return changes
    
    def analyze(self, symbol: str, days: int = 60) -> Dict:
        """
        完整分析流程
        
        Returns:
            分析结果字典
        """
        # 加载数据
        df = self.load_price_data(symbol, days)
        if df is None or len(df) < 20:
            return {
                'symbol': symbol,
                'status': 'error',
                'message': '数据不足'
            }
        
        # 计算涨跌幅
        df['pct_change'] = df['close'].pct_change() * 100
        
        # 准备特征
        feature_cols = ['open', 'high', 'low', 'close', 'volume']
        available_cols = [c for c in feature_cols if c in df.columns]
        features = df[available_cols].values
        
        # 归一化特征
        features_norm = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
        
        # 计算注意力权重
        attention_weights = self.compute_attention_weights(features_norm)
        
        # 识别关键模式
        key_patterns = self.identify_key_patterns(df, attention_weights)
        
        # 检测趋势变化
        trend_changes = self.detect_trend_changes(df)
        
        # 计算趋势强度
        recent_prices = df['close'].tail(20)
        trend_strength = (recent_prices.iloc[-1] - recent_prices.iloc[0]) / recent_prices.iloc[0] * 100
        
        # 生成预测信号
        if trend_strength > 5:
            signal = 'bullish'
            confidence = min(abs(trend_strength) / 10, 0.8)
        elif trend_strength < -5:
            signal = 'bearish'
            confidence = min(abs(trend_strength) / 10, 0.8)
        else:
            signal = 'neutral'
            confidence = 0.5
        
        result = {
            'symbol': symbol,
            'status': 'success',
            'timestamp': datetime.now().isoformat(),
            'analysis': {
                'trend_strength': float(trend_strength),
                'trend_direction': 'up' if trend_strength > 0 else 'down',
                'signal': signal,
                'confidence': float(confidence),
                'key_patterns': key_patterns,
                'trend_changes': trend_changes,
                'attention_summary': {
                    'most_important_day': key_patterns[0]['date'] if key_patterns else None,
                    'avg_attention': float(attention_weights.mean()),
                    'max_attention': float(attention_weights.max())
                }
            },
            'data_points': len(df),
            'date_range': {
                'start': str(df['date'].iloc[0])[:10],
                'end': str(df['date'].iloc[-1])[:10]
            }
        }
        
        # 保存结果
        output_file = self.data_dir / 'data' / f'{symbol}_transformer.json'
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        return result
    
    def visualize_attention(self, symbol: str, save_path: str = None) -> str:
        """
        生成注意力可视化（文本版）
        
        Returns:
            可视化文本
        """
        result_file = self.data_dir / 'data' / f'{symbol}_transformer.json'
        if not result_file.exists():
            self.analyze(symbol)
        
        with open(result_file, 'r', encoding='utf-8') as f:
            result = json.load(f)
        
        patterns = result.get('analysis', {}).get('key_patterns', [])
        
        lines = [
            f"📊 {symbol} Transformer 注意力分析",
            "=" * 50,
            f"趋势强度：{result['analysis']['trend_strength']:+.2f}%",
            f"信号：{result['analysis']['signal']} (置信度：{result['analysis']['confidence']:.1%})",
            "",
            "🔑 关键时间点:",
        ]
        
        for i, pattern in enumerate(patterns[:5], 1):
            bar = '█' * int(pattern['attention_score'] * 10)
            lines.append(f"  {i}. {pattern['date']} {pattern['pattern_type']:12s} {bar} {pattern['attention_score']:.3f}")
        
        if result.get('analysis', {}).get('trend_changes'):
            lines.append("")
            lines.append("📈 趋势变化:")
            for change in result['analysis']['trend_changes'][-3:]:
                icon = '🟢' if change['signal'] == 'bullish' else '🔴'
                lines.append(f"  {icon} {change['date']} {change['type']}")
        
        return '\n'.join(lines)


if __name__ == '__main__':
    import sys
    
    tower = TransformerTowerEnhanced()
    
    if len(sys.argv) > 1:
        symbol = sys.argv[1]
        result = tower.analyze(symbol)
        print(tower.visualize_attention(symbol))
    else:
        print("用法：python transformer_tower_enhanced.py <股票代码>")
