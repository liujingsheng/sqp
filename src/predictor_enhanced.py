#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版股票预测器
整合多周期数据、增强特征、情绪分析
"""

import torch
import numpy as np
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# 导入增强模块
from .data_fetcher_enhanced import EnhancedDataFetcher
from .feature_engineer_enhanced import EnhancedFeatureEngineer
from .sentiment_tower_enhanced import EnhancedSentimentTower
from .fusion_model_enhanced import EnhancedFusionModel, SimpleFusionModel


class EnhancedStockPredictor:
    """增强版股票预测器"""
    
    def __init__(self, base_dir: str = None):
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).parent.parent
        self.data_dir = self.base_dir / 'data'
        self.model_dir = self.base_dir / 'models'
        self.chart_dir = self.base_dir / 'charts'
        self.log_dir = self.base_dir / 'logs'
        
        # 创建目录
        for d in [self.data_dir, self.model_dir, self.chart_dir, self.log_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # 初始化组件
        self.data_fetcher = EnhancedDataFetcher()
        self.feature_engineer = EnhancedFeatureEngineer()
        self.sentiment_tower = EnhancedSentimentTower(str(self.base_dir))
        
        # 模型配置
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None
        self.feature_dim = 150  # 特征维度
        self.sentiment_dim = 10  # 情绪维度
        
        # 配置
        self.config = {
            'seq_1m_len': 60,
            'seq_5m_len': 48,
            'seq_d_len': 60,
            'factor_dim': self.feature_dim,
            'sentiment_dim': self.sentiment_dim,
        }
    
    def prepare_data(self, symbol: str) -> Dict:
        """准备预测数据
        
        Returns:
            {
                'seq_1m': np.array,
                'seq_5m': np.array,
                'seq_d': np.array,
                'factors': np.array,
                'sentiment': np.array,
                'quote': dict,
                'index_data': dict
            }
        """
        print(f"📊 准备数据：{symbol}")
        
        # 1. 获取多周期 K 线
        klines = self.data_fetcher.fetch_multi_period_kline(symbol)
        
        if not klines:
            print(f"⚠️ 无法获取 K 线数据")
            return None
        
        # 2. 获取实时行情
        quote = self.data_fetcher.fetch_realtime_quote(symbol)
        
        # 3. 获取大盘数据
        index_data = self.data_fetcher.fetch_index_data('sh000001')
        
        # 4. 提取特征
        factors = self.feature_engineer.extract_all_features(
            klines, quote, index_data
        )
        
        # 5. 分析情绪
        sentiment_result = self.sentiment_tower.analyze(
            symbol, quote, index_data=index_data
        )
        
        # 6. 准备序列数据
        seq_1m = self._prepare_kline_sequence(klines.get('1m', []), self.config['seq_1m_len'])
        seq_5m = self._prepare_kline_sequence(klines.get('5m', []), self.config['seq_5m_len'])
        seq_d = self._prepare_kline_sequence(klines.get('d', []), self.config['seq_d_len'])
        
        # 7. 准备情绪向量
        sentiment_vec = self._prepare_sentiment_vector(sentiment_result)
        
        return {
            'seq_1m': seq_1m,
            'seq_5m': seq_5m,
            'seq_d': seq_d,
            'factors': factors,
            'sentiment': sentiment_vec,
            'quote': quote,
            'index_data': index_data,
            'sentiment_result': sentiment_result,
        }
    
    def _prepare_kline_sequence(self, klines: List[Dict], target_len: int) -> np.ndarray:
        """准备 K 线序列 [seq_len, 6]"""
        if not klines:
            return np.zeros((target_len, 6))
        
        # 提取 OHLCV + turnover
        data = []
        for k in klines[-target_len:]:
            data.append([
                k.get('open', 0),
                k.get('high', 0),
                k.get('low', 0),
                k.get('close', 0),
                k.get('volume', 0),
                k.get('turnover', 0),
            ])
        
        # 填充到目标长度
        while len(data) < target_len:
            data.insert(0, data[0] if data else [0]*6)
        
        # 归一化（相对于最新收盘价）
        data = np.array(data, dtype=np.float32)
        if data[-1, 3] > 0:  # 使用最新收盘价归一化
            data[:, :4] /= data[-1, 3]
            data[:, 4] /= (data[:, 4].max() + 1e-6)
            data[:, 5] /= (data[:, 5].max() + 1e-6)
        
        return data
    
    def _prepare_sentiment_vector(self, sentiment_result: Dict) -> np.ndarray:
        """准备情绪向量"""
        vec = np.zeros(self.sentiment_dim, dtype=np.float32)
        
        vec[0] = sentiment_result.get('sentiment_score', 0)
        vec[1] = sentiment_result.get('confidence', 0.5)
        
        components = sentiment_result.get('components', {})
        vec[2] = components.get('news', 0)
        vec[3] = components.get('capital_flow', 0)
        vec[4] = components.get('market_sentiment', 0)
        
        # 信号编码
        signal = sentiment_result.get('signal', 'neutral')
        vec[5] = 1 if signal == 'bullish' else (-1 if signal == 'bearish''neutral')
        
        return vec
    
    def load_model(self, symbol: str = None) -> bool:
        """加载模型"""
        if symbol:
            model_path = self.model_dir / f'{symbol.replace(".", "_")}_model_enhanced.pt'
        else:
            model_path = self.model_dir / 'generic_model_enhanced.pt'
        
        if not model_path.exists():
            print(f"⚠️ 模型文件不存在：{model_path}")
            return False
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 根据配置创建模型
            if 'enhanced' in str(model_path):
                self.model = EnhancedFusionModel(
                    factor_input_dim=self.feature_dim,
                    sentiment_dim=self.sentiment_dim,
                ).to(self.device)
            else:
                self.model = SimpleFusionModel(
                    input_dim=self.feature_dim + self.sentiment_dim,
                ).to(self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            print(f"✅ 模型加载成功：{model_path}")
            print(f"   设备：{self.device}")
            print(f"   训练轮数：{checkpoint.get('epoch', 'N/A')}")
            print(f"   最佳损失：{checkpoint.get('best_loss', 'N/A'):.6f}")
            
            return True
            
        except Exception as e:
            print(f"❌ 模型加载失败：{e}")
            return False
    
    def predict(self, symbol: str, use_model: bool = True) -> Dict:
        """执行预测
        
        Args:
            symbol: 股票代码
            use_model: 是否使用模型（否则使用规则预测）
        
        Returns:
            预测结果字典
        """
        print(f"🔮 预测：{symbol}")
        
        # 准备数据
        data = self.prepare_data(symbol)
        if not data:
            return {'error': '数据准备失败'}
        
        quote = data['quote']
        current_price = quote.get('current_price', 0)
        
        # 模型预测
        if use_model and self.model:
            try:
                pred = self.model.predict_single(
                    data['seq_1m'],
                    data['seq_5m'],
                    data['seq_d'],
                    data['factors'],
                    data['sentiment'],
                    device=self.device
                )
                
                # 转换为价格
                pred_1d_price = current_price * (1 + pred['pred_1d'])
                pred_5d_price = current_price * (1 + pred['pred_5d'])
                pred_10d_price = current_price * (1 + pred['pred_10d'])
                
                result = {
                    'symbol': symbol,
                    'current_price': current_price,
                    'timestamp': datetime.now().isoformat(),
                    'predictions': {
                        '1d': {
                            'price': pred_1d_price,
                            'change_pct': pred['pred_1d'] * 100,
                        },
                        '5d': {
                            'price': pred_5d_price,
                            'change_pct': pred['pred_5d'] * 100,
                        },
                        '10d': {
                            'price': pred_10d_price,
                            'change_pct': pred['pred_10d'] * 100,
                        },
                    },
                    'direction': pred['direction'],
                    'direction_probs': pred['direction_probs'].tolist(),
                    'sentiment': data['sentiment_result'],
                    'features_used': len(data['factors']),
                    'model_type': 'enhanced',
                }
                
            except Exception as e:
                print(f"⚠️ 模型预测失败：{e}，使用规则预测")
                result = self._rule_based_predict(symbol, data)
        else:
            result = self._rule_based_predict(symbol, data)
        
        # 保存预测历史
        self._save_prediction_history(symbol, result)
        
        return result
    
    def _rule_based_predict(self, symbol: str, data: Dict) -> Dict:
        """规则预测（备用）"""
        quote = data['quote']
        sentiment = data['sentiment_result']
        current_price = quote.get('current_price', 0)
        
        # 基于情绪和技术分析的简单规则
        sentiment_score = sentiment.get('sentiment_score', 0)
        
        # 简单规则：情绪 + 动量
        base_change = sentiment_score * 0.02  # 情绪影响 ±2%
        
        result = {
            'symbol': symbol,
            'current_price': current_price,
            'timestamp': datetime.now().isoformat(),
            'predictions': {
                '1d': {
                    'price': current_price * (1 + base_change),
                    'change_pct': base_change * 100,
                },
                '5d': {
                    'price': current_price * (1 + base_change * 2),
                    'change_pct': base_change * 2 * 100,
                },
                '10d': {
                    'price': current_price * (1 + base_change * 3),
                    'change_pct': base_change * 3 * 100,
                },
            },
            'direction': 'bullish' if sentiment_score > 0 else 'bearish' if sentiment_score < 0 else 'neutral',
            'sentiment': sentiment,
            'model_type': 'rule_based',
        }
        
        return result
    
    def _save_prediction_history(self, symbol: str, result: Dict):
        """保存预测历史"""
        history_file = self.data_dir / 'prediction_history.json'
        
        try:
            if history_file.exists():
                with open(history_file, 'r', encoding='utf-8') as f:
                    history = json.load(f)
            else:
                history = {}
            
            if symbol not in history:
                history[symbol] = []
            
            history[symbol].append(result)
            history[symbol] = history[symbol][-100:]  # 保留最近 100 条
            
            with open(history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存预测历史失败：{e}")
    
    def train(self, symbol: str, epochs: int = 50, days: int = 5):
        """训练模型（简化版）"""
        print(f"🚀 开始训练：{symbol}")
        print(f"   轮数：{epochs}, 预测天数：{days}")
        
        # TODO: 实现完整训练流程
        # 1. 获取历史数据
        # 2. 构建训练样本
        # 3. 训练模型
        # 4. 保存模型
        
        print("⚠️ 训练功能开发中...")
    
    def generate_report(self, symbol: str, output_path: str = None):
        """生成预测报告"""
        result = self.predict(symbol)
        
        if 'error' in result:
            return f"预测失败：{result['error']}"
        
        report = f"""# 🦐 股票预测报告

## 基本信息
- **股票代码**: {symbol}
- **当前价格**: ¥{result['current_price']:.2f}
- **预测时间**: {result['timestamp']}
- **模型类型**: {result['model_type']}

## 价格预测

| 周期 | 预测价格 | 预期涨跌幅 |
|------|----------|------------|
| 1 天  | ¥{result['predictions']['1d']['price']:.2f} | {result['predictions']['1d']['change_pct']:+.2f}% |
| 5 天  | ¥{result['predictions']['5d']['price']:.2f} | {result['predictions']['5d']['change_pct']:+.2f}% |
| 10 天 | ¥{result['predictions']['10d']['price']:.2f} | {result['predictions']['10d']['change_pct']:+.2f}% |

## 方向预测
- **预测方向**: {result['direction']}
- **置信度**: {max(result['direction_probs']):.1%}

## 情绪分析
- **综合情绪**: {result['sentiment']['sentiment_score']:.2f}
- **情绪信号**: {result['sentiment']['signal']}
- **置信度**: {result['sentiment']['confidence']:.1%}

## 风险提示
⚠️ 预测仅供参考，不构成投资建议。股市有风险，投资需谨慎。
"""
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"✅ 报告已保存：{output_path}")
        
        return report


if __name__ == '__main__':
    predictor = EnhancedStockPredictor()
    
    # 测试预测
    result = predictor.predict('sh600519', use_model=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
