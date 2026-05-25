#!/usr/bin/env python3
"""
四塔模型回测 v3 - 修复版
改进：
1. 从第0天开始预测（不浪费前60天窗口）
2. 动态置信度阈值（BUY>=0.35, SELL>=0.35）
3. 允许预加载价格数据来加速
4. HOLD=不动，BUY=买入，SELL=卖出
5. 止损-8%、止盈+15%
"""

import sys, os, json, warnings, logging
warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import Counter

from predictor import StockPredictor
from data_loader import DataLoader


class V3Backtest:
    def __init__(self, capital=100000):
        self.capital = capital
        self.comm = 0.00025
        self.tax = 0.001
        self.slip = 0.001
        self.buy_threshold = 0.45   # 研发R3: 置信度门控(0.35→0.45)
        self.sell_threshold = 0.35
    
    def run_one(self, symbol, days=360):
        p = StockPredictor(verbose=False)
        loader = DataLoader(cache_dir='data')
        
        # 加载数据（回测需要天数 + 额外看更长历史）
        price_df = loader.load_price_data(symbol, days=max(days * 3, 500))
        if price_df is None or len(price_df) < 120:
            return self._empty(symbol)
        
        # 取最近 days 回测 + 前60天用于初始特征计算
        lookback = min(60, len(price_df) - days)
        price_df = price_df.iloc[-(days+lookback):].reset_index(drop=True)
        n = len(price_df)
        
        cash = self.capital
        shares = 0
        entry_price = 0
        high_price = 0
        trades = []
        signal_stats = Counter()
        
        sig = 'HOLD'
        conf = 0.0
        
        start_pred_i = max(lookback, 30)
        pred_interval = 3
        close_prices = price_df['close'].values.astype(np.float64)
        # 动态止损: 计算全周期波动率
        rets_full = np.diff(close_prices) / (close_prices[:-1] + 1e-10)
        vol_full = float(np.std(rets_full) * np.sqrt(252))
        stop_loss_pct = -0.12 if vol_full > 0.5 else (-0.06 if vol_full < 0.3 else -0.08)
        
        for i in range(start_pred_i, n):
            price = float(close_prices[i])
            dt = price_df.iloc[i].get('date', str(i))
            
            if shares > 0:
                high_price = max(high_price, price)
            
            # 更新预测
            if (i - start_pred_i) % pred_interval == 0 or i == start_pred_i:
                try:
                    chunk = price_df.iloc[:i+1].copy()
                    res = p.predict(symbol, df=chunk, backtest_mode=True)
                    sig = res.signal
                    conf = res.confidence
                    signal_stats[sig] += 1
                except:
                    pass
            
            # 止损 -8%
            if shares > 0 and high_price > 0:
                dd = (price - high_price) / high_price
                if dd < stop_loss_pct:
                    rev = shares * price * (1 - self.slip - self.comm - self.tax)
                    cash += rev
                    trades.append({'t': 'STOP', 'px': price, 'sh': shares})
                    shares = 0; entry_price = 0; high_price = 0
                    continue
            
            # 止盈 +15%
            if shares > 0 and entry_price > 0:
                gain = (price - entry_price) / entry_price
                if gain > 0.15:
                    rev = shares * price * (1 - self.slip - self.comm - self.tax)
                    cash += rev
                    trades.append({'t': 'PROFIT', 'px': price, 'sh': shares})
                    shares = 0; entry_price = 0; high_price = 0
                    continue
            
            # 研发优化V1: 趋势过滤+MACD辅助
            price_above_ma20 = i >= 20 and price > float(np.mean(close_prices[max(0,i-20):i]))
            price_above_ma60 = i >= 60 and price > float(np.mean(close_prices[max(0,i-60):i]))
            
            # 简易MACD: 短均>长均=看多
            ema12 = float(np.mean(close_prices[max(0,i-12):i])) if i >= 12 else price
            ema26 = float(np.mean(close_prices[max(0,i-26):i])) if i >= 26 else price
            macd_bullish = ema12 > ema26  # MACD金叉
            
            # 买入条件: BUY +趋势过滤 或 HOLD+站上MA20 或 超跌反弹(RSI<30)
            # 简易RSI
            rsi_val = 50
            if i >= 14:
                delta = np.diff(close_prices[max(0,i-15):i+1])
                gain = delta[delta>0].sum() if len(delta[delta>0])>0 else 0
                loss = -delta[delta<0].sum() if len(delta[delta<0])>0 else 1e-10
                rsi_val = 100 - (100/(1+gain/max(loss,1e-10)))
            # 研发R3: 趋势过滤强制 — 仅站上MA20才允许BUY
            should_buy = (sig == 'BUY' and conf >= self.buy_threshold and price_above_ma20) or (
                sig == 'HOLD' and conf >= 0.50 and (i >= 2 and close_prices[i] > close_prices[i-2])
            )
            if should_buy and shares == 0 and cash > 5000:
                use = cash * 0.5
                bp = price * (1 + self.slip)
                s = int(use / (bp * 100)) * 100
                if s == 0:
                    s = int(use / bp)  # 高价股放开100股整数限制
                if s >= 1:
                    cost = s * bp * (1 + self.comm)
                    if cost <= cash:
                        cash -= cost
                        shares = s
                        entry_price = price
                        high_price = price
                        trades.append({'t': 'BUY', 'px': price, 'sh': s, 'conf': conf})
            
            # 卖出: SELL+跌破MA20+MACD死叉 三重确认
            if sig == 'SELL' and shares > 0 and not price_above_ma20 and not macd_bullish:
                rev = shares * price * (1 - self.slip - self.comm - self.tax)
                cash += rev
                profit = (price - entry_price) / entry_price if entry_price > 0 else 0
                trades.append({'t': 'SELL', 'px': price, 'sh': shares, 'r': profit})
                shares = 0; entry_price = 0; high_price = 0
        
        # 清仓
        if shares > 0:
            last = float(price_df.iloc[-1]['close'])
            cash += shares * last * (1 - self.comm - self.tax)
        
        ret = (cash - self.capital) / self.capital
        buys = sum(1 for t in trades if t['t'] == 'BUY')
        sells = sum(1 for t in trades if t['t'] in ('SELL', 'STOP', 'PROFIT'))
        
        return {
            's': symbol, 'ret': ret, 'trades': len(trades),
            'buys': buys, 'sells': sells,
            'signals': dict(signal_stats),
            'final': cash
        }
    
    def _empty(self, s):
        return {'s': s, 'ret': 0, 'trades': 0, 'buys': 0, 'sells': 0,
                'signals': {}, 'final': self.capital}


def main():
    stocks = [
        '600519.SH', '002415.SZ', '600547.SH', '600489.SH', '688981.SH',
        '000858.SZ', '000333.SZ', '601318.SH', '600028.SH', '600436.SH',
        '600161.SH', '600582.SH', '600048.SH', '600570.SH', '600600.SH',
        '600690.SH', '002507.SZ', '000729.SZ', '002714.SZ', '002475.SZ'
    ]
    
    bt = V3Backtest()
    results = []
    total = 0.0
    wins = 0
    active = 0
    
    print(f'四塔回测 v3 | {len(stocks)}只 × 180天 | BUY阈值={bt.buy_threshold}')
    print(f'进程: ', end='', flush=True)
    
    for i, s in enumerate(stocks):
        sys.stdout.write(f'{i+1}..')
        sys.stdout.flush()
        r = bt.run_one(s)
        results.append(r)
        total += r['ret']
        if r['ret'] > 0:
            wins += 1
        if r['trades'] > 0:
            active += 1
    
    print()
    print(f'平均收益: {total/len(stocks):.2%}')
    print(f'正收益: {wins}/{len(stocks)} ({wins/len(stocks):.0%})')
    print(f'有交易: {active}/{len(stocks)}')
    
    for r in sorted(results, key=lambda x: x['ret'], reverse=True):
        icon = '📈' if r['ret'] > 0.01 else '📉' if r['ret'] < -0.01 else '➡️'
        sigs = r.get('signals', {})
        sig_str = f'B{sigs.get("BUY",0)}/S{sigs.get("SELL",0)}/H{sigs.get("HOLD",0)}'
        print(f'  {icon} {r["s"]:12s} {r["ret"]:+.2%}  trades={r["trades"]}  [{sig_str}]')
    
    fn = f'backtest_v3_{datetime.now().strftime("%Y%m%d_%H%M")}.json'
    with open(fn, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'Saved: {fn}')


if __name__ == '__main__':
    main()
