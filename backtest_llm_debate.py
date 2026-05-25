#!/usr/bin/env python3
"""
单股LLM辩论回测 - 联芸科技 688981.SH
每个预测日调用LLM辩论，得到信号后执行交易
"""
import sys, os, json, warnings, logging, time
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

from data_loader import DataLoader
from sequence_tower import SequenceTower
from factor_tower import FactorTower
from llm_sentiment_tower import LLMSentimentTower
from transformer_tower_pytorch import TransformerTowerPyTorch

from debate_predictor import DebateChair, DebateRecorder, extract_agent_data

MODEL_DIR = Path(__file__).parent / 'models'
SYMBOL = '688981.SH'
CODE = '688981'
DAYS = 180
PRED_INTERVAL = 6
CAPITAL = 100000


def load_towers():
    seq = SequenceTower(sequence_length=60, forecast_horizon=1, feature_size=48)
    seq_path = MODEL_DIR / f'{CODE}_sequence.pth'
    if seq_path.exists():
        seq.load(str(seq_path))
    factor = FactorTower()
    sentiment = LLMSentimentTower()
    trans = None
    trans_path = MODEL_DIR / f'transformer_pytorch_{CODE}.pth'
    if trans_path.exists():
        trans = TransformerTowerPyTorch(
            d_model=64, num_heads=4, num_layers=3,
            d_ff=256, dropout=0.1,
            sequence_length=60, forecast_horizon=5, feature_size=48
        )
        trans.load_model(str(trans_path))
    return seq, factor, sentiment, trans


def main():
    print(f"LLM辩论回测 {SYMBOL} {DAYS}天 每{PRED_INTERVAL}天一次辩论")
    print("=" * 60)
    
    loader = DataLoader(cache_dir='data')
    price_df = loader.load_price_data(SYMBOL, days=max(DAYS * 3, 500))
    if price_df is None or len(price_df) < 120:
        print('数据不足')
        return
    
    lookback = min(60, len(price_df) - DAYS)
    price_df = price_df.iloc[-(DAYS+lookback):].reset_index(drop=True)
    n = len(price_df)
    close_arr = price_df['close'].values
    
    seq, factor, sentiment, trans = load_towers()
    chair = DebateChair(max_rounds=2)
    recorder = DebateRecorder()
    
    cash = CAPITAL
    shares = 0
    entry_price = 0
    high_price = 0
    trades = []
    signal_stats = Counter()
    debate_count = 0
    total_llm_time = 0
    
    sig = 'HOLD'
    conf = 0.0
    start_pred_i = max(lookback, 30)
    total_debates = (n - start_pred_i) // PRED_INTERVAL + 1
    
    current_price = float(close_arr[-1])
    print(f"\n回测区间: day{start_pred_i}~{n-1}  当前价: {current_price:.2f}")
    print(f"预计辩论: ~{total_debates}次")
    print("=" * 60)
    print()
    
    for i in range(start_pred_i, n):
        price = float(close_arr[i])
        
        if shares > 0:
            high_price = max(high_price, price)
        
        # LLM辩论
        if (i - start_pred_i) % PRED_INTERVAL == 0 or i == start_pred_i:
            try:
                chunk = price_df.iloc[:i+1].copy()
                agent_data = extract_agent_data(SYMBOL, chunk)
                
                debate_count += 1
                t0 = time.time()
                result = chair.debate(SYMBOL, agent_data, verbose=False)
                llm_time = time.time() - t0
                total_llm_time += llm_time
                
                sig = result.get('signal', 'HOLD')
                conf = result.get('confidence', 0.5)
                target = result.get('target_price', price)
                signal_stats[sig] += 1
                
                progress = (i - start_pred_i) / (n - start_pred_i) * 100
                votes = result.get('agent_final_votes', {})
                buy_n = sum(1 for v in votes.values() if v == 'BUY')
                sell_n = sum(1 for v in votes.values() if v == 'SELL')
                hold_n = sum(1 for v in votes.values() if v == 'HOLD')
                
                print(f"[{debate_count:2d}/{total_debates}] day{i:3d} {price:.2f} | "
                      f"{sig}({conf:.2f}) -> {target:.2f} | "
                      f"B{buy_n}/H{hold_n}/S{sell_n} | {llm_time:.0f}s | {progress:.0f}%")
                
                recorder.record_debate(SYMBOL, agent_data,
                    result.get('round1', {}), result.get('round2', {}),
                    result, llm_time)
            except Exception as e:
                print(f"[{debate_count:2d}] day{i:3d} FAIL: {e}")
                continue
        
        # 止损
        if shares > 0 and high_price > 0:
            dd = (price - high_price) / high_price
            if dd < -0.08:
                rev = shares * price * (1 - 0.00025 - 0.001 - 0.001)
                cash += rev
                trades.append({'type': 'STOP', 'px': price, 'sh': shares, 'day': i})
                print(f"  STOP day{i} {price:.2f} dd={dd:+.1%}")
                shares = 0; entry_price = 0; high_price = 0
                continue
        
        # 止盈
        if shares > 0 and entry_price > 0:
            gain = (price - entry_price) / entry_price
            if gain > 0.15:
                rev = shares * price * (1 - 0.00025 - 0.001 - 0.001)
                cash += rev
                trades.append({'type': 'PROFIT', 'px': price, 'sh': shares, 'day': i})
                print(f"  PROFIT day{i} {price:.2f} gain={gain:+.1%}")
                shares = 0; entry_price = 0; high_price = 0
                continue
        
        # 买入
        if sig == 'BUY' and shares == 0 and cash > 5000 and conf >= 0.45:
            use = cash * 0.5
            bp = price * 1.001
            s = int(use / (bp * 100)) * 100
            if s >= 100:
                cost = s * bp * (1 + 0.00025)
                if cost <= cash:
                    cash -= cost
                    shares = s
                    entry_price = price
                    high_price = price
                    trades.append({'type': 'BUY', 'px': price, 'sh': s, 'conf': conf, 'day': i})
                    print(f"  BUY day{i} {price:.2f} x{s} conf={conf:.2f}")
        
        # 卖出
        if sig == 'SELL' and shares > 0 and conf >= 0.50:
            rev = shares * price * (1 - 0.00025 - 0.001 - 0.001)
            cash += rev
            profit = (price - entry_price) / entry_price if entry_price > 0 else 0
            trades.append({'type': 'SELL', 'px': price, 'sh': shares, 'r': profit, 'day': i})
            print(f"  SELL day{i} {price:.2f} r={profit:+.1%}")
            shares = 0; entry_price = 0; high_price = 0
    
    # 清仓
    if shares > 0:
        last = float(close_arr[-1])
        cash += shares * last * (1 - 0.00025 - 0.001)
    
    ret = (cash - CAPITAL) / CAPITAL
    first_close = float(close_arr[start_pred_i])
    last_close = float(close_arr[-1])
    buy_hold_ret = (last_close - first_close) / first_close
    
    print(f"\n{'='*60}")
    print(f"回测结果: {SYMBOL}")
    print(f"{'='*60}")
    print(f"  策略收益: {ret:+.2%}")
    print(f"  持股不动: {buy_hold_ret:+.2%}")
    print(f"  超额收益: {ret - buy_hold_ret:+.2%}")
    print(f"  最终资金: {cash:,.0f}")
    print(f"  交易次数: {len(trades)}")
    print(f"  辩论次数: {debate_count}")
    print(f"  辩论耗时: {total_llm_time:.0f}s ({total_llm_time/60:.1f}min)")
    print(f"  信号分布: {dict(signal_stats)}")
    
    print(f"\n交易明细:")
    for t in trades:
        icons = {'BUY': 'BUY', 'SELL': 'SELL', 'STOP': 'STOP', 'PROFIT': 'PROFIT'}
        extra = ''
        if t['type'] == 'BUY':
            extra = f" conf={t.get('conf',0):.2f}"
        elif t['type'] == 'SELL':
            extra = f" r={t.get('r',0):+.1%}"
        print(f"  {icons.get(t['type'],'?')} day{t['day']:3d} {t['px']:.2f} x{t['sh']}{extra}")
    
    recorder.save_log(f'debate_688981_{datetime.now().strftime("%Y%m%d_%H%M")}.json')
    return ret


if __name__ == '__main__':
    main()
