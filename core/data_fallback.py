"""
多数据源灾备 - 自动切换备用数据源
"""
import json
import time
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime
import numpy as np
import pandas as pd


class DataFallback:
    """多数据源灾备"""

    SOURCES = [
        {'name': '新浪', 'priority': 1, 'func': 'sina'},
        {'name': '东方财富', 'priority': 2, 'func': 'eastmoney'},
        {'name': '腾讯', 'priority': 3, 'func': 'tencent'},
        {'name': 'akshare', 'priority': 4, 'func': 'akshare'},
        {'name': 'yfinance', 'priority': 5, 'func': 'yfinance'},
    ]

    def __init__(self):
        self.failures = {}
        self.stats_path = Path(__file__).parent.parent / 'data' / 'data_source_stats.json'
        self.stats = self._load_stats()

    def _load_stats(self) -> Dict:
        if self.stats_path.exists():
            try:
                return json.loads(self.stats_path.read_text())
            except:
                pass
        return {'failures': {}, 'switches': 0}

    def _save_stats(self):
        self.stats_path.write_text(json.dumps(self.stats, ensure_ascii=False, indent=2))

    def get_priority_source(self) -> str:
        """获取当前最优数据源"""
        for src in self.SOURCES:
            if self.failures.get(src['func'], 0) < 3:
                return src['func']
        return self.SOURCES[-1]['func']

    def get_price_data(self, symbol: str, days: int = 365) -> Optional[pd.DataFrame]:
        """带自动切换的数据获取"""
        last_error = None
        for src in self.SOURCES:
            func_name = src['func']
            fail_count = self.failures.get(func_name, 0)
            if fail_count >= 5:  # 连续失败5次跳过
                continue

            try:
                df = self._fetch(func_name, symbol, days)
                if df is not None and len(df) > 10:
                    # 成功，重置失败计数
                    self.failures[func_name] = 0
                    return df
            except Exception as e:
                self.failures[func_name] = self.failures.get(func_name, 0) + 1
                self.stats['failures'][func_name] = self.stats['failures'].get(func_name, 0) + 1
                self.stats['switches'] += 1
                last_error = e

        self._save_stats()
        return None

    def _fetch(self, source: str, symbol: str, days: int) -> Optional[pd.DataFrame]:
        """从指定源获取数据"""
        import requests

        code = symbol.replace('.SH', '').replace('.SZ', '')
        prefix = 'sh' if symbol.endswith('.SH') else 'sz'

        if source == 'sina':
            url = f'https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData?symbol={prefix}{code}&scale=240&datalen={days}'
            resp = requests.get(url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
            data = json.loads(resp.text)
            df = pd.DataFrame(data)
            df['close'] = df['close'].astype(float)
            df['date'] = pd.to_datetime(df['day'])
            return df.sort_values('date').reset_index(drop=True)

        elif source == 'akshare':
            import akshare as ak
            df = ak.stock_zh_a_hist(symbol=code, period='daily', start_date='20200101', adjust='qfq')
            if df is not None:
                df = df.rename(columns={'收盘': 'close', '开盘': 'open', '最高': 'high', '最低': 'low', '成交量': 'volume'})
                df['date'] = pd.to_datetime(df['日期'])
                return df.tail(days).reset_index(drop=True)

        elif source == 'yfinance':
            import yfinance as yf
            ticker = symbol.replace('.SH', '.SS').replace('.SZ', '.SZ') if symbol.endswith('.SH') else symbol.replace('.SZ', '.SZ')
            df = yf.download(f'{code}.{ticker.split(".")[-1]}', period=f'{days}d', progress=False)
            if df is not None and len(df) > 5:
                df.columns = [c.lower() for c in df.columns]
                df['date'] = df.index
                return df.reset_index(drop=True)

        return None

    def get_status(self) -> Dict:
        """数据源状态"""
        return {
            'primary': self.get_priority_source(),
            'failures': self.failures,
            'total_switches': self.stats.get('switches', 0),
            'sources': [{'name': s['name'], 'func': s['func'], 'status': 'ok' if self.failures.get(s['func'], 0) < 3 else 'degraded'}
                       for s in self.SOURCES],
            'timestamp': datetime.now().isoformat(),
        }


class PerformanceAnalytics:
    """绩效分析"""

    def analyze_portfolio(self, positions: List[Dict], trades: List[Dict]) -> Dict:
        """持仓绩效分析"""
        if not positions:
            return {'status': 'empty'}

        total_value = sum(p.get('current_value', 0) for p in positions)
        total_cost = sum(p.get('avg_cost', 0) * p.get('quantity', 0) for p in positions)
        total_pnl = total_value - total_cost

        # 各股票盈亏
        stock_pnl = []
        for p in positions:
            cost = p.get('avg_cost', 0) * p.get('quantity', 0)
            value = p.get('current_value', 0)
            pnl = value - cost
            pnl_pct = ((value / cost) - 1) * 100 if cost > 0 else 0
            stock_pnl.append({
                'stock_code': p.get('stock_code'),
                'pnl': round(pnl, 2),
                'pnl_pct': round(pnl_pct, 2),
                'weight': round(value / total_value * 100, 1) if total_value > 0 else 0,
            })

        # 胜率
        wins = sum(1 for s in stock_pnl if s['pnl'] > 0)
        win_rate = wins / len(stock_pnl) if stock_pnl else 0

        return {
            'total_value': round(total_value, 2),
            'total_cost': round(total_cost, 2),
            'total_pnl': round(total_pnl, 2),
            'total_pnl_pct': round((total_value / total_cost - 1) * 100, 2) if total_cost > 0 else 0,
            'win_rate': round(win_rate * 100, 1),
            'position_count': len(positions),
            'stock_detail': stock_pnl,
        }

    def analyze_trades(self, trades: List[Dict]) -> Dict:
        """交易记录分析"""
        if not trades:
            return {'status': 'empty'}

        buy_trades = [t for t in trades if t.get('side') == 'buy']
        sell_trades = [t for t in trades if t.get('side') == 'sell']

        total_fee = sum(t.get('fee', 0) for t in trades)

        return {
            'total_trades': len(trades),
            'buys': len(buy_trades),
            'sells': len(sell_trades),
            'total_fee': round(total_fee, 2),
            'avg_trade_size': round(sum(t.get('total', 0) for t in trades) / len(trades), 2) if trades else 0,
        }


if __name__ == '__main__':
    print("🔄 数据源灾备测试")
    df = DataFallback()
    result = df.get_price_data('000001.SH', days=60)
    print(f"  数据源: {df.get_priority_source()}")
    print(f"  数据条数: {len(result) if result is not None else 0}")
    print(f"  状态: {df.get_status()}")

    print("\n📊 绩效分析测试")
    pa = PerformanceAnalytics()
    pos = [
        {'stock_code': '301308.SZ', 'avg_cost': 350, 'quantity': 100, 'current_value': 35819},
        {'stock_code': '688449.SH', 'avg_cost': 45, 'quantity': 200, 'current_value': 9282},
    ]
    result = pa.analyze_portfolio(pos, [])
    print(f"  总盈亏: {result['total_pnl']:.2f} ({result['total_pnl_pct']:+.1f}%)")
    print(f"  胜率: {result['win_rate']}%")
