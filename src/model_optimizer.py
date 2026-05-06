"""
模型优化器 V5.4
1. 训练轮数优化 (80→120)
2. 历史预测校准
3. 四塔权重自动优化
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import sqlite3


class ModelOptimizer:
    """模型优化器"""
    
    def __init__(self):
        self.db_path = Path(__file__).parent.parent / 'data' / 'quant.db'
        self.performance_cache = {}
        
        # V5.4: 训练配置优化
        self.train_config = {
            'epochs': 120,          # 80 → 120 (+50%)
            'early_stop_patience': 20,  # 15 → 20
            'lr': 0.001,
            'batch_size': 32,
            'dropout': 0.3,
        }
        
        # 四塔基础权重
        self.base_weights = {
            'sequence': 0.30,
            'factor': 0.30,
            'sentiment': 0.20,
            'transformer': 0.20,
        }
    
    def get_optimized_weights(self, symbol: str, market_regime: str = 'normal') -> Dict[str, float]:
        """
        获取优化后的四塔权重
        
        策略:
        1. 基于历史预测准确率
        2. 基于市场状态
        3. 基于各塔置信度
        
        Args:
            symbol: 股票代码
            market_regime: 市场状态 (bull/bear/sideways/volatile)
            
        Returns:
            优化后的权重字典
        """
        # 1. 获取历史表现
        history = self._get_prediction_history(symbol, limit=50)
        
        if not history:
            # 无历史数据，用基础权重 + 市场状态调整
            return self._adjust_by_market_regime(market_regime)
        
        # 2. 计算各塔准确率
        tower_accuracy = self._calc_tower_accuracy(history)
        
        # 3. 基于准确率调整权重
        optimized = self._adjust_by_accuracy(tower_accuracy)
        
        # 4. 基于市场状态微调
        optimized = self._merge_weights(optimized, self._adjust_by_market_regime(market_regime), alpha=0.7)
        
        # 5. 归一化
        total = sum(optimized.values())
        optimized = {k: v/total for k, v in optimized.items()}
        
        return optimized
    
    def _get_prediction_history(self, symbol: str, limit: int = 50) -> List[Dict]:
        """获取历史预测记录"""
        if not self.db_path.exists():
            return []
        
        try:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            
            # 从 prediction_calibration 表获取
            rows = conn.execute('''
                SELECT symbol, predict_date, signal, confidence, correct
                FROM prediction_calibration
                WHERE symbol = ?
                ORDER BY predict_date DESC
                LIMIT ?
            ''', (symbol, limit)).fetchall()
            
            conn.close()
            
            return [dict(row) for row in rows]
        except Exception as e:
            print(f"[ModelOptimizer] 获取历史失败：{e}")
            return []
    
    def _calc_tower_accuracy(self, history: List[Dict]) -> Dict[str, float]:
        """
        计算各塔的历史准确率
        
        简化版：用整体准确率代理各塔表现
        """
        if not history:
            return {k: 0.5 for k in self.base_weights.keys()}
        
        correct = sum(1 for h in history if h.get('correct', 0) == 1)
        total = len(history)
        
        overall_accuracy = correct / total if total > 0 else 0.5
        
        # 简化：假设各塔准确率接近整体
        # TODO: 实际应该分别记录各塔的预测
        return {
            'sequence': overall_accuracy,
            'factor': overall_accuracy,
            'sentiment': overall_accuracy,
            'transformer': overall_accuracy,
        }
    
    def _adjust_by_accuracy(self, tower_accuracy: Dict[str, float]) -> Dict[str, float]:
        """基于准确率调整权重"""
        weights = {}
        
        # 准确率越高，权重越大
        for tower, acc in tower_accuracy.items():
            # 基础权重 * (1 + 准确率偏差)
            base = self.base_weights.get(tower, 0.25)
            adjustment = 1 + (acc - 0.5) * 0.5  # 准确率 0.6 → +5%
            weights[tower] = base * adjustment
        
        return weights
    
    def _adjust_by_market_regime(self, market_regime: str) -> Dict[str, float]:
        """基于市场状态调整权重"""
        adjustments = {
            'bull': {
                'sequence': 0.28,  # 牛市趋势有效
                'factor': 0.32,    # 因子驱动
                'sentiment': 0.18,
                'transformer': 0.22,
            },
            'bear': {
                'sequence': 0.35,  # 熊市时序更重要
                'factor': 0.28,
                'sentiment': 0.15,
                'transformer': 0.22,
            },
            'sideways': {
                'sequence': 0.28,
                'factor': 0.32,    # 震荡市因子有效
                'sentiment': 0.20,
                'transformer': 0.20,
            },
            'volatile': {
                'sequence': 0.25,
                'factor': 0.25,
                'sentiment': 0.25,  # 高波动情绪重要
                'transformer': 0.25,
            },
        }
        
        return adjustments.get(market_regime, self.base_weights.copy())
    
    def _merge_weights(self, w1: Dict[str, float], w2: Dict[str, float], 
                      alpha: float = 0.5) -> Dict[str, float]:
        """合并两组权重"""
        merged = {}
        for key in self.base_weights.keys():
            merged[key] = w1.get(key, 0.25) * alpha + w2.get(key, 0.25) * (1 - alpha)
        return merged
    
    def record_prediction(self, symbol: str, signal: str, confidence: float,
                         predicted_price: float, actual_price: Optional[float] = None):
        """记录预测结果"""
        try:
            conn = sqlite3.connect(str(self.db_path))
            
            if actual_price is not None and predicted_price > 0:
                # 计算是否正确
                direction = 'UP' if predicted_price < actual_price else 'DOWN'
                correct = 1 if (signal == 'BUY' and direction == 'UP') or \
                              (signal == 'SELL' and direction == 'DOWN') else 0
                
                conn.execute('''
                    INSERT OR REPLACE INTO prediction_calibration
                    (symbol, predict_date, signal, confidence, direction, actual_return, correct)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    symbol,
                    datetime.now().strftime('%Y-%m-%d'),
                    signal,
                    confidence,
                    direction,
                    (actual_price - predicted_price) / predicted_price,
                    correct
                ))
                
                conn.commit()
                print(f"[ModelOptimizer] 记录预测：{symbol} {signal} (正确={correct})")
            
            conn.close()
        except Exception as e:
            print(f"[ModelOptimizer] 记录失败：{e}")
    
    def get_training_config(self) -> Dict:
        """获取优化后的训练配置"""
        return self.train_config
    
    def analyze_performance(self, symbol: str = None) -> Dict:
        """
        分析预测性能
        
        Returns:
            性能报告字典
        """
        if symbol:
            history = self._get_prediction_history(symbol, limit=100)
        else:
            # 全部股票
            if not self.db_path.exists():
                return {}
            
            try:
                conn = sqlite3.connect(str(self.db_path))
                rows = conn.execute('''
                    SELECT symbol, signal, confidence, correct
                    FROM prediction_calibration
                    ORDER BY predict_date DESC
                    LIMIT 500
                ''').fetchall()
                conn.close()
                history = [dict(row) for row in rows]
            except:
                return {}
        
        if not history:
            return {'message': '无历史数据'}
        
        # 计算指标
        total = len(history)
        correct = sum(1 for h in history if h.get('correct', 0) == 1)
        accuracy = correct / total if total > 0 else 0
        
        avg_confidence = np.mean([h.get('confidence', 0) for h in history])
        
        # 按信号分组
        by_signal = {}
        for signal in ['BUY', 'SELL', 'HOLD']:
            signal_history = [h for h in history if h.get('signal') == signal]
            if signal_history:
                signal_correct = sum(1 for h in signal_history if h.get('correct', 0) == 1)
                by_signal[signal] = {
                    'count': len(signal_history),
                    'accuracy': signal_correct / len(signal_history),
                }
        
        return {
            'total_predictions': total,
            'correct_predictions': correct,
            'overall_accuracy': accuracy,
            'average_confidence': avg_confidence,
            'by_signal': by_signal,
        }


# 全局优化器实例
OPTIMIZER = ModelOptimizer()


def get_optimized_weights(symbol: str, market_regime: str = 'normal') -> Dict[str, float]:
    """获取优化后的四塔权重"""
    return OPTIMIZER.get_optimized_weights(symbol, market_regime)


def record_prediction(symbol: str, signal: str, confidence: float,
                     predicted_price: float, actual_price: float = None):
    """记录预测结果"""
    OPTIMIZER.record_prediction(symbol, signal, confidence, predicted_price, actual_price)


def get_training_config() -> Dict:
    """获取训练配置"""
    return OPTIMIZER.get_training_config()
