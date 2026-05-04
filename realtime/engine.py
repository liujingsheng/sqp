"""
实时行情引擎 - WebSocket推送 + 自动信号生成
"""
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd

try:
    import websockets
    HAS_WEBSOCKETS = True
except ImportError:
    HAS_WEBSOCKETS = False


class RealtimeEngine:
    """实时行情引擎"""

    def __init__(self):
        self.price_cache = {}
        self.signal_history = []
        self.subscribers = set()
        self.running = False

    async def start(self, symbols: list = None):
        """启动实时监控"""
        if symbols is None:
            import json as j
            with open(Path(__file__).parent.parent / 'stock_pool.json') as f:
                pool = j.load(f).get('watchlist', [])
            symbols = [s['symbol'] for s in pool[:10]]

        self.running = True
        print(f"📡 实时行情启动: {len(symbols)}只股票")

        while self.running:
            for symbol in symbols:
                try:
                    price = self._fetch_price(symbol)
                    if price:
                        self.price_cache[symbol] = price
                        await self._broadcast(symbol, price)
                except:
                    pass
            await asyncio.sleep(5)  # 5秒轮询

    def _fetch_price(self, symbol: str) -> Optional[float]:
        """获取实时价格"""
        import requests

        code = symbol.replace('.SH', '').replace('.SZ', '')
        prefix = 'sh' if symbol.endswith('.SH') else 'sz'

        try:
            url = f'https://hq.sinajs.cn/list={prefix}{code}'
            resp = requests.get(url, timeout=3, headers={
                'Referer': 'https://finance.sina.com.cn',
                'User-Agent': 'Mozilla/5.0'
            })
            data = resp.text
            if data and '=' in data:
                parts = data.split('"')[1].split(',')
                return float(parts[3]) if len(parts) > 3 else None
        except:
            return None

    async def _broadcast(self, symbol: str, price: float):
        """推送价格到订阅者"""
        msg = json.dumps({
            'type': 'price',
            'symbol': symbol,
            'price': price,
            'timestamp': datetime.now().isoformat(),
        })
        # 后续对接 WebSocket 连接
        for ws in self.subscribers.copy():
            try:
                await ws.send(msg)
            except:
                self.subscribers.discard(ws)

    def stop(self):
        self.running = False


class AutoSignalEngine:
    """自动信号引擎 - 根据预测+策略自动生成交易信号"""

    def __init__(self):
        from src.predictor import StockPredictor
        from core.strategy_engine import StrategyEngine
        from core.risk_manager import RiskManager

        self.predictor = StockPredictor()
        self.strategy = StrategyEngine()
        self.risk = RiskManager()

        # 信号配置
        self.config = {
            'min_confidence': 0.55,
            'check_interval': 3600,  # 1小时检查一次
            'max_signals_per_day': 3,
        }

        self.signals_today = []

    def scan_all(self) -> list:
        """扫描股票池生成信号"""
        import json as j
        with open(Path(__file__).parent.parent / 'stock_pool.json') as f:
            pool = j.load(f).get('watchlist', [])

        signals = []
        for stock in pool:
            try:
                signal = self.check_stock(stock['symbol'])
                if signal['action'] != 'HOLD':
                    signals.append(signal)
            except Exception as e:
                continue

        # 按置信度排序
        signals.sort(key=lambda x: x['confidence'], reverse=True)
        self.signals_today.extend(signals)
        return signals[:5]  # 返回TOP5

    def check_stock(self, symbol: str) -> Dict:
        """检查单只股票"""
        try:
            # 预测
            result = self.predictor.predict(symbol, days=120)
            pred_confidence = float(result.confidence) if hasattr(result, 'confidence') else 0
            pred_signal = result.signal if hasattr(result, 'signal') else 'HOLD'

            # 策略投票
            df = self.predictor.data_loader.load_price_data(symbol, days=200)
            if df is not None and len(df) > 50:
                strategy_result = self.strategy.ensemble(df)
            else:
                strategy_result = {'final_signal': 'HOLD', 'confidence': 0}

            # 综合信号
            if pred_signal == 'BUY' and strategy_result['final_signal'] == 'BUY':
                final = 'BUY'
                confidence = pred_confidence * 0.6 + strategy_result['confidence'] * 0.4
            elif pred_signal == 'SELL' and strategy_result['final_signal'] == 'SELL':
                final = 'SELL'
                confidence = pred_confidence * 0.6 + strategy_result['confidence'] * 0.4
            elif pred_signal == strategy_result['final_signal']:
                final = pred_signal
                confidence = pred_confidence * 0.5 + strategy_result['confidence'] * 0.3
            else:
                final = 'HOLD'
                confidence = 0.3

            # 置信度过滤
            if confidence < self.config['min_confidence']:
                final = 'HOLD'

            return {
                'symbol': symbol,
                'name': self._get_name(symbol),
                'action': final,
                'confidence': round(confidence, 3),
                'pred_signal': pred_signal,
                'strategy_signal': strategy_result['final_signal'],
                'strategy_votes': strategy_result.get('vote_counts', {}),
                'timestamp': datetime.now().isoformat(),
            }

        except Exception as e:
            return {'symbol': symbol, 'action': 'HOLD', 'error': str(e)[:50], 'confidence': 0}

    def _get_name(self, symbol: str) -> str:
        import json as j
        with open(Path(__file__).parent.parent / 'stock_pool.json') as f:
            pool = j.load(f).get('watchlist', [])
        for s in pool:
            if s['symbol'] == symbol:
                return s['name']
        return symbol


if __name__ == '__main__':
    print("📡 自动信号引擎测试")
    engine = AutoSignalEngine()
    signals = engine.scan_all()
    print(f"  扫描完成，发现 {len(signals)} 个信号")
    for s in signals[:5]:
        emoji = '🟢' if s['action'] == 'BUY' else '🔴' if s['action'] == 'SELL' else '⚪'
        print(f"  {emoji} {s['name']:>8s}: {s['action']:4s} ({s['confidence']:.0%}) | 预测:{s['pred_signal']} 策略:{s['strategy_signal']}")
