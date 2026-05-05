def _get_backend_log():
    try:
        import builtins as _b
        if hasattr(_b, '_web_log'):
            return _b._web_log
    except: pass
    return lambda msg, level='INFO': None

"""
主预测器 - 统一接口
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict
import yaml
import sys
import os

# 支持直接运行和模块导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader
from sequence_tower import SequenceTower
from factor_tower import FactorTower
from sentiment_tower import SentimentTower
from transformer_pytorch import TransformerTowerPyTorch as TransformerTowerEnhanced
from fusion_model import FusionModel, PredictionResult


class StockPredictor:
    """股票量化预测主类"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化预测器
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = self._default_config()
        
        # 初始化各模块
        self.data_loader = DataLoader(
            source=self.config.get('data', {}).get('source', 'akshare'),
            cache_dir=self.config.get('data', {}).get('cache_dir')
        )
        
        seq_config = self.config.get('model', {})
        self.sequence_tower = SequenceTower(
            sequence_length=seq_config.get('sequence_length', 60),
            forecast_horizon=seq_config.get('forecast_horizon', 5)
        )
        
        self.factor_tower = FactorTower()
        self.sentiment_tower = SentimentTower()
        # PyTorch Transformer 塔 (可训练)
        self.transformer_tower = TransformerTowerEnhanced(
            d_model=128,
            nhead=8,
            num_layers=4,
            seq_len=self.config.get('model', {}).get('sequence_length', 60)
        )
        # 尝试加载已训练的 Transformer 模型
        self.transformer_tower.load()
        
        fusion_weights = self.config.get('fusion', {}).get('weights')
        self.fusion_model = FusionModel(weights=fusion_weights)
        
        self.trading_config = self.config.get('trading', {})
    
    def _default_config(self) -> Dict:
        """默认配置"""
        return {
            'data': {
                'source': 'akshare',
                'cache_days': 30
            },
            'model': {
                'sequence_length': 60,
                'forecast_horizon': 5
            },
            'fusion': {
                'weights': {
                    'sequence': 0.35,
                    'factor': 0.30,
                    'sentiment': 0.20,
                    'transformer': 0.15
                }
            },
            'trading': {
                'threshold': 0.02,
                'stop_loss': 0.05
            }
        }
    
    def predict(self, symbol: str, days: int = 120, df=None) -> PredictionResult:
        """
        预测单只股票
        
        Args:
            symbol: 股票代码
            days: 历史数据天数（当 df=None 时使用）
            df: 可选的价格数据 DataFrame（用于回测）
            
        Returns:
            PredictionResult
        """
        # 1. 加载已训练的模型
        # 标准化股票代码格式：支持多种输入 → 标准文件命名 {code}_{exchange}
        normalized_symbol = symbol.upper().strip()
        code = normalized_symbol
        exchange = ''
        
        # 移除已有前缀，提取纯代码
        for prefix in ['SH', 'SZ', 'HK', 'GB_']:
            if code.startswith(prefix):
                code = code[len(prefix):]
                exchange = 'SH' if prefix == 'SH' else 'SZ' if prefix == 'SZ' else prefix
                break
        
        # 移除 .SH/.SZ/.HK 后缀
        for suffix in ['.SH', '.SZ', '.HK', '.US']:
            if code.endswith(suffix):
                code = code[:-len(suffix)]
                exchange = suffix[1:]
                break
        
        # 自动推断交易所
        if not exchange:
            if code.startswith('6'):
                exchange = 'SH'
            elif code.startswith(('0', '3', '2')):
                exchange = 'SZ'
        
        # 构建模型文件名 (格式: {code}_{exchange}_sequence.pth)
        model_filename = f'{code}_{exchange}_sequence.pth'
        model_path = Path('models') / model_filename
        
        # 尝试多种命名格式
        found = False
        for candidate in [
            model_path,
            Path('models') / f'{exchange}{code}_sequence.pth',
            Path('models') / f'{code}.{exchange}_sequence.pth'.upper(),
        ]:
            if candidate.exists():
                self.sequence_tower.load(candidate)
                found = True
                break
        
        if not found and False:
            # debug: list available models
            import os
            print(f'[ModelLoader] 未找到 {symbol} 的模型文件，可用模型: {os.listdir("models")[:5]}...')
        
        # 2. 加载数据
        if df is not None:
            price_df = df.copy()
            price_df['symbol'] = symbol
        else:
            price_df = self.data_loader.load_price_data(symbol, days)
            price_df['symbol'] = symbol
        
        # 3. 加载新闻
        news_data = self.data_loader.load_news(symbol, days=30)
        news_list = news_data.get('news', []) if isinstance(news_data, dict) else news_data
        
        # 4. 检查数据是否足够
        if len(price_df) < 10:
            # 数据不足，返回保守预测
            current_price = price_df['close'].iloc[-1] if len(price_df) > 0 else 0
            return {
                'symbol': symbol,
                'signal': 'HOLD',
                'confidence': 0.0,
                'target_price': current_price,
                'current_price': current_price,
                'reason': f'历史数据不足 ({len(price_df)} 条)，无法进行技术分析'
            }
        
        # 3. 预测 (四塔融合，失败时降级到统计预测)
        try:
            result = self.fusion_model.predict(
                sequence_tower=self.sequence_tower,
                factor_tower=self.factor_tower,
                sentiment_tower=self.sentiment_tower,
                transformer_tower=self.transformer_tower,
                price_df=price_df,
                news_list=news_list
            )
        except (ValueError, RuntimeError) as e:
            error_msg = str(e)
            if '未训练' in error_msg or 'not trained' in error_msg.lower() or 'train()' in error_msg:
                print(f'[降级预测] 模型未训练，使用统计方法: {error_msg}')
                result = self._statistical_predict(price_df, symbol, news_list)
            else:
                raise
        
        return result
    
    def _statistical_predict(self, price_df, symbol, news_list=None):
        """
        统计预测方法 (模型未训练时的降级方案)
        使用移动平均 + MACD + RSI 综合判断
        """
        import numpy as np
        from dataclasses import dataclass
        
        close = price_df['close'].values
        current_price = float(close[-1])
        
        # 1. 均线趋势
        ma5 = np.mean(close[-5:])
        ma10 = np.mean(close[-10:])
        ma20 = np.mean(close[-20:])
        ma60 = np.mean(close[-60:]) if len(close) >= 60 else np.mean(close)
        
        # 2. MACD
        def _ema(data, period):
            k = 2 / (period + 1)
            result = np.zeros_like(data)
            result[0] = data[0]
            for i in range(1, len(data)):
                result[i] = data[i] * k + result[i-1] * (1 - k)
            return result
        
        ema12 = _ema(close, 12)
        ema26 = _ema(close, 26)
        dif = ema12 - ema26
        dea = _ema(dif, 9)
        macd_bar = 2 * (dif - dea)
        
        # 3. RSI
        delta = np.diff(close[-15:])
        gain = np.mean(delta[delta > 0]) if any(delta > 0) else 0
        loss = -np.mean(delta[delta < 0]) if any(delta < 0) else 1e-10
        rs = gain / loss if loss > 0 else 100
        rsi = 100 - 100 / (1 + rs)
        
        # 4. 布林带
        bb_std = np.std(close[-20:])
        bb_mid = ma20
        bb_upper = bb_mid + 2 * bb_std
        bb_lower = bb_mid - 2 * bb_std
        
        # 5. 线性趋势预测 (5天)
        x = np.arange(20).reshape(-1, 1)
        y = close[-20:]
        try:
            from sklearn.linear_model import LinearRegression
            lr = LinearRegression().fit(x, y)
            future_x = np.arange(20, 30).reshape(-1, 1)
            trend_pred = lr.predict(future_x)
        except ImportError:
            coeffs = np.polyfit(x.flatten(), y, 1)
            trend_pred = np.polyval(coeffs, np.arange(20, 30))
        
        # 6. 综合评分
        score = 0
        signals = []
        
        # 均线 (权重 30%)
        if current_price > ma5 > ma10 > ma20:
            score += 30
            signals.append('多头排列')
        elif current_price < ma5 < ma10:
            score -= 20
            signals.append('短期空头')
        
        # MACD (权重 25%)
        if dif[-1] > dea[-1]:
            score += 25
            if dif[-1] > dif[-2]:
                signals.append('MACD金叉加强')
            else:
                signals.append('MACD多头')
        else:
            score -= 15
            signals.append('MACD空头')
        
        # RSI (权重 15%)
        if rsi < 30:
            score += 15
            signals.append(f'RSI超卖({rsi:.0f})')
        elif rsi > 70:
            score -= 10
            signals.append(f'RSI超买({rsi:.0f})')
        
        # 布林带 (权重 10%)
        if current_price < bb_lower:
            score += 10
            signals.append('跌破下轨')
        elif current_price > bb_upper:
            score -= 5
            signals.append('突破上轨')
        
        # 趋势预测 (权重 20%)
        trend_chg = (trend_pred[-1] - current_price) / current_price
        score += trend_chg * 200
        
        # 置信度
        confidence = min(abs(score) / 80, 0.9)
        signal = 'BUY' if score > 15 else 'SELL' if score < -15 else 'HOLD'
        target_price = float(trend_pred[4])
        
        return {
            'symbol': symbol,
            'current_price': current_price,
            'target_price': target_price,
            'predicted_prices': trend_pred[:5].tolist(),
            'signal': signal,
            'confidence': round(confidence, 3),
            'score': round(score, 1),
            'signals': signals,
            'rsi': round(rsi, 1),
            'ma5': round(ma5, 2),
            'ma20': round(ma20, 2),
            'bb_upper': round(bb_upper, 2),
            'bb_lower': round(bb_lower, 2),
            'method': 'statistical_fallback',
            'reason': f'统计预测 ({'; '.join(signals)})'
        }
    
    def predict_batch(self, symbols: list, days: int = 120) -> list:
        """批量预测"""
        results = []
        for symbol in symbols:
            try:
                result = self.predict(symbol, days)
                results.append(result)
            except Exception as e:
                print(f"预测 {symbol} 失败：{e}")
                results.append(None)
        return results
    
    def backtest(self, symbol: str, start_date: str, end_date: str,
                 initial_capital: float = 100000) -> Dict:
        """
        简单回测
        
        Args:
            symbol: 股票代码
            start_date: 开始日期 YYYY-MM-DD
            end_date: 结束日期 YYYY-MM-DD
            initial_capital: 初始资金
            
        Returns:
            回测结果
        """
        # 加载数据
        price_df = self.data_loader.load_price_data(symbol, days=365)
        
        # 过滤日期范围
        price_df['date'] = pd.to_datetime(price_df['date'])
        mask = (price_df['date'] >= start_date) & (price_df['date'] <= end_date)
        price_df = price_df[mask].reset_index(drop=True)
        
        if len(price_df) < 65:  # 至少需要 60 天历史 +5 天预测
            return {'error': '数据不足'}
        
        # 简单回测逻辑
        capital = initial_capital
        position = 0
        trades = []
        
        for i in range(60, len(price_df) - 5):
            # 使用过去 60 天数据预测
            hist_df = price_df.iloc[i-60:i].copy()
            hist_df['symbol'] = symbol
            
            # 预测
            try:
                seq_pred, seq_conf = self.sequence_tower.predict(hist_df)
                factor_sig, _, factor_conf = self.factor_tower.predict(hist_df)
                sent_sig, _, sent_conf = self.sentiment_tower.predict([])
                
                fused_prices, fused_conf, fused_score = self.fusion_model.fuse(
                    seq_pred, seq_conf, factor_sig, factor_conf,
                    sent_sig, sent_conf, hist_df['close'].iloc[-1]
                )
                
                signal = self.fusion_model.generate_signal(fused_score, fused_conf)
                
                # 执行交易
                current_price = price_df['close'].iloc[i]
                
                if signal == 'BUY' and position == 0:
                    position = capital / current_price
                    capital = 0
                    trades.append({'date': i, 'action': 'BUY', 'price': current_price})
                elif signal == 'SELL' and position > 0:
                    capital = position * current_price
                    position = 0
                    trades.append({'date': i, 'action': 'SELL', 'price': current_price})
            except Exception as e:
                continue
        
        # 最终价值
        final_price = price_df['close'].iloc[-1]
        final_value = capital + position * final_price
        
        return {
            'symbol': symbol,
            'initial_capital': initial_capital,
            'final_value': final_value,
            'return': (final_value - initial_capital) / initial_capital,
            'return_pct': f"{(final_value - initial_capital) / initial_capital * 100:.2f}%",
            'num_trades': len(trades),
            'trades': trades
        }
    
    def format_result(self, result) -> str:
        """格式化输出结果（兼容 PredictionResult 和 dict）"""
        if isinstance(result, dict) and result.get('method') == 'statistical_fallback':
            return self._format_statistical_result(result)

        lines = [
            f"📊 {result.symbol} 预测结果",
            f"当前价格：¥{result.current_price:.2f}",
            f"交易信号：{result.signal}",
            f"置信度：{result.confidence:.2%}",
            "",
            "📈 未来价格预测:",
        ]
        
        for i, (price, ret) in enumerate(zip(result.predicted_prices, result.predicted_returns)):
            lines.append(f"  第{i+1}天：¥{price:.2f} ({ret:+.2%})")
        
        lines.extend([
            "",
            "🔍 因子分析:",
            f"  估值因子：{result.factor_contributions.get('value', {}).get('score', 0):.2f} (权重：{result.factor_contributions.get('value', {}).get('weight', 0):.0%})",
            f"  动量因子：{result.factor_contributions.get('momentum', {}).get('score', 0):.2f} (权重：{result.factor_contributions.get('momentum', {}).get('weight', 0):.0%})",
            f"  质量因子：{result.factor_contributions.get('quality', {}).get('score', 0):.2f} (权重：{result.factor_contributions.get('quality', {}).get('weight', 0):.0%})",
            f"  情绪因子：{result.factor_contributions.get('sentiment', {}).get('score', 0):.2f} (权重：{result.factor_contributions.get('sentiment', {}).get('weight', 0):.0%})",
            "",
            f"📰 舆情分析：{result.sentiment_analysis.get('sentiment_trend', 'neutral')}",
        ])
        
        return "\n".join(lines)
    
    def _format_statistical_result(self, result: dict) -> str:
        """格式化统计预测结果"""
        signal_emoji = {'BUY': '📈 买入', 'SELL': '📉 卖出', 'HOLD': '⏸️ 持有'}
        lines = [
            f"📊 {result['symbol']} 预测结果 [统计降级方案]",
            f"",
            f"当前价格：¥{result['current_price']:.2f}",
            f"交易信号：{signal_emoji.get(result['signal'], result['signal'])}",
            f"综合评分：{result['score']:.1f} / 100",
            f"置信度：{result['confidence']:.1%}",
            f"",
            f"📈 趋势预测 (5天)：",
        ]
        for i, price in enumerate(result['predicted_prices'][:5]):
            chg = (price - result['current_price']) / result['current_price'] * 100
            lines.append(f"  D+{i+1}: ¥{price:.2f} ({chg:+.2f}%)")
        
        lines.extend([
            f"",
            f"🔧 技术信号：{' | '.join(result['signals'])}",
            f"RSI(14)：{result['rsi']:.1f}",
            f"MA5 / MA20：{result['ma5']} / {result['ma20']}",
            f"布林带：{result['bb_lower']} ~ {result['bb_upper']}",
        ])
        return "\n".join(lines)
