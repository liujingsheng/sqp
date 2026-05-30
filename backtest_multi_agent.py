#!/usr/bin/env python3
"""
多Agent版本回测 v1 - 6+2 Agent架构
每个预测日: 6个分析Agent独立判断 → 主管综合 → 经理最终决策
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

from data_loader import DataLoader
from multi_agent_predictor import QuantManager, StockDirector
from multi_agent_predictor import SequenceLead, FactorAnalyst, SentimentAnalyst, TransformerAnalyst
from sequence_tower import SequenceTower
from factor_tower import FactorTower
from llm_sentiment_tower import LLMSentimentTower
from transformer_tower_pytorch import TransformerTowerPyTorch

MODEL_DIR = Path(__file__).parent / 'models'


class MultiAgentBacktest:
    def __init__(self, capital=100000, require_tower_agreement=False, market_filter=True):
        self.capital = capital
        self.comm = 0.0001   # 降低佣金
        self.tax = 0.0005   # 降低印花税
        self.slip = 0.0005  # 降低滑点
        self.buy_threshold = 0.45   # 降低阈值，让更多预测触发交易
        self.sell_threshold = 0.50
        self.trend_check_window = 20
        self.min_holding_days = 5
        self.pred_interval = 5
        self.require_tower_agreement = require_tower_agreement
        self.market_filter = market_filter
    
    def run_one(self, symbol, days=360):
        loader = DataLoader(cache_dir='data')
        price_df = loader.load_price_data(symbol, days=max(days * 3, 500))
        if price_df is None or len(price_df) < 120:
            return self._empty(symbol)
        
        lookback = min(60, len(price_df) - days)
        price_df = price_df.iloc[-(days+lookback):].reset_index(drop=True)
        n = len(price_df)
        
        # 加载四塔模型
        code = symbol.replace('.SH', '').replace('.SZ', '')
        
        seq = SequenceTower(sequence_length=60, forecast_horizon=1, feature_size=48)
        seq_path = MODEL_DIR / f'{code}_sequence.pth'
        if seq_path.exists():
            seq.load(str(seq_path))
        
        factor = FactorTower(code=code)
        sentiment = LLMSentimentTower()
        
        trans = None
        trans_path = MODEL_DIR / f'transformer_pytorch_{code}.pth'
        if trans_path.exists():
            trans = TransformerTowerPyTorch(
                d_model=64, num_heads=4, num_layers=3,
                d_ff=256, dropout=0.1,
                sequence_length=60, forecast_horizon=5, feature_size=48
            )
            trans.load_model(str(trans_path))
        
        # 初始化多Agent
        manager = QuantManager()
        
        cash = self.capital
        shares = 0
        orig_shares = 0
        entry_price = 0
        high_price = 0
        tp_level = 0
        trades = []
        signal_stats = Counter()
        agent_details = []  # 记录每个预测点的agent判断
        
        sig = 'HOLD'
        conf = 0.0
        last_buy_day = -999  # 记录上次买入日期

        start_pred_i = max(lookback, 30)
        pred_interval = self.pred_interval  # 使用类属性
        
        for i in range(start_pred_i, n):
            price = float(price_df.iloc[i]['close'])
            holding_days = (i - last_buy_day) if shares > 0 else 0

            if shares > 0:
                high_price = max(high_price, price)
            
            # 更新预测 (多Agent决策)
            if (i - start_pred_i) % pred_interval == 0 or i == start_pred_i:
                try:
                    chunk = price_df.iloc[:i+1].copy()

                    # 多Agent决策 - 获取主管报告 (回测用规则模式，实时预测用LLM)
                    report = manager.director.analyze(
                        symbol, seq, factor, sentiment, trans,
                        chunk, None, False, use_llm=False
                    )
                    sig = report.final_signal
                    conf = report.final_confidence

                    # 塔一致性检查: 统计各塔信号
                    if self.require_tower_agreement and hasattr(report, 'opinions'):
                        buy_count = sum(1 for op in report.opinions if op.signal == 'BUY')
                        sell_count = sum(1 for op in report.opinions if op.signal == 'SELL')
                        total_agents = len(report.opinions)

                        # 如果多数agent不认同最终信号，降级为HOLD
                        if sig == 'BUY' and buy_count < total_agents * 0.4:
                            sig = 'HOLD'
                            conf *= 0.5
                        elif sig == 'SELL' and sell_count < total_agents * 0.4:
                            sig = 'HOLD'
                            conf *= 0.5

                    signal_stats[sig] += 1
                    
                    # 记录agent中间结果
                    agent_details.append({
                        'day': int(i),
                        'price': float(price),
                        'signal': sig,
                        'confidence': float(conf),
                        'director_signal': report.final_signal,
                        'director_conf': float(report.final_confidence),
                        'buy_score': float(report.buy_confidence),
                        'sell_score': float(report.sell_confidence),
                        'hold_score': float(report.hold_confidence),
                        'risk': report.risk_level,
                        'agents': [{
                            'name': op.agent_name,
                            'signal': op.signal,
                            'conf': float(op.confidence),
                            'reasoning': op.reasoning
                        } for op in report.opinions]
                    })
                except Exception:
                    pass
            
            # ATR(14)动态止损: 2x ATR 从最高点回撤 (遵守最小持有期)
            if shares > 0 and high_price > 0 and holding_days >= self.min_holding_days:
                atr_val = 0
                if i >= 14:
                    tr_vals = []
                    for j in range(i - 13, i + 1):
                        h = float(price_df.iloc[j]['high'])
                        l = float(price_df.iloc[j]['low'])
                        pc = float(price_df.iloc[j - 1]['close'])
                        tr_vals.append(max(h - l, abs(h - pc), abs(l - pc)))
                    atr_val = sum(tr_vals) / len(tr_vals)
                if atr_val > 0 and price < high_price - 2.0 * atr_val:
                    rev = shares * price * (1 - self.slip - self.comm - self.tax)
                    cash += rev
                    trades.append({'t': 'STOP', 'px': price, 'sh': shares})
                    orig_shares = 0; shares = 0; entry_price = 0; high_price = 0; tp_level = 0
                    continue
            
            # 分级止盈: +10%止盈1/3, +20%止盈1/3, +30%清仓 (遵守最小持有期)
            if shares > 0 and entry_price > 0 and holding_days >= self.min_holding_days:
                gain = (price - entry_price) / entry_price
                take_action = False
                if tp_level == 0 and gain >= 0.10:
                    sell_shares = int(orig_shares / 3 / 100) * 100
                    if sell_shares >= 100:
                        rev = sell_shares * price * (1 - self.slip - self.comm - self.tax)
                        cash += rev
                        shares -= sell_shares
                        trades.append({'t': 'PROFIT1/3', 'px': price, 'sh': sell_shares})
                        tp_level = 1
                    else:
                        tp_level = 3  # 仓位太小跳过梯度
                elif tp_level == 1 and gain >= 0.20:
                    sell_shares = min(int(orig_shares / 3 / 100) * 100, shares)
                    if sell_shares >= 100:
                        rev = sell_shares * price * (1 - self.slip - self.comm - self.tax)
                        cash += rev
                        shares -= sell_shares
                        trades.append({'t': 'PROFIT2/3', 'px': price, 'sh': sell_shares})
                        tp_level = 2
                elif tp_level == 2 and gain >= 0.30:
                    take_action = True
                if take_action:
                    rev = shares * price * (1 - self.slip - self.comm - self.tax)
                    cash += rev
                    trades.append({'t': 'PROFIT3/3', 'px': price, 'sh': shares})
                    orig_shares = 0; shares = 0; entry_price = 0; high_price = 0; tp_level = 0
                    continue
                if tp_level >= 3:
                    rev = shares * price * (1 - self.slip - self.comm - self.tax)
                    cash += rev
                    trades.append({'t': 'PROFIT', 'px': price, 'sh': shares})
                    orig_shares = 0; shares = 0; entry_price = 0; high_price = 0; tp_level = 0
                    continue
            
            # MA20趋势确认: 买入前确认价格>20日均线
            price_above_ma20 = True
            price_in_uptrend = True
            if i >= 20:
                ma20_now = float(pd.Series(price_df.iloc[i-19:i+1]['close'].values).mean())
                price_above_ma20 = price > ma20_now
            if i >= 60:
                ma60_now = float(pd.Series(price_df.iloc[i-59:i+1]['close'].values).mean())
                price_in_uptrend = price > ma60_now  # 价格在60日线上方 = 上升趋势

            # 市场状态过滤器: 只在上升趋势时买入
            if self.market_filter and not price_in_uptrend:
                should_buy = False  # 禁止在下降趋势买入
            else:
                # 买入: BUY信号且置信度够
                should_buy = (sig == 'BUY')
            if should_buy and shares == 0 and cash > 5000 and conf >= self.buy_threshold and price_above_ma20:
                use = cash * 0.5
                bp = price * (1 + self.slip)
                s = int(use / (bp * 100)) * 100
                if s >= 100:
                    cost = s * bp * (1 + self.comm)
                    if cost <= cash:
                        cash -= cost
                        shares = s
                        orig_shares = s
                        entry_price = price
                        high_price = price
                        tp_level = 0
                        last_buy_day = i  # 记录买入日期
                        trades.append({'t': 'BUY', 'px': price, 'sh': s, 'conf': conf})

            # HOLD候补买入: HOLD+高置信度+价格>MA20
            if sig == 'HOLD' and shares == 0 and cash > 5000 and conf >= 0.45 and price_above_ma20:
                use = cash * 0.5
                bp = price * (1 + self.slip)
                s = int(use / (bp * 100)) * 100
                if s >= 100:
                    cost = s * bp * (1 + self.comm)
                    if cost <= cash:
                        cash -= cost
                        shares = s
                        orig_shares = s
                        entry_price = price
                        high_price = price
                        tp_level = 0
                        last_buy_day = i  # 记录买入日期
                        trades.append({'t': 'BUY_HOLD', 'px': price, 'sh': s, 'conf': conf})
            
            # 卖出: SELL信号且置信度够 (直接用主管的sell_score)
            # 检查最小持有期
            holding_days = i - last_buy_day
            can_sell = holding_days >= self.min_holding_days

            if sig == 'SELL' and shares > 0 and report.sell_confidence >= 0.40 and can_sell:
                rev = shares * price * (1 - self.slip - self.comm - self.tax)
                cash += rev
                trades.append({'t': 'SELL', 'px': price, 'sh': shares})
                orig_shares = 0; shares = 0; entry_price = 0; high_price = 0; tp_level = 0
        
        # 清仓
        last_price = float(price_df.iloc[-1]['close'])
        if shares > 0:
            cash += shares * last_price * (1 - self.comm - self.tax)

        ret = (cash - self.capital) / self.capital
        first_price = float(price_df.iloc[start_pred_i]['close'])
        buy_hold = (last_price - first_price) / first_price
        excess = ret - buy_hold
        buys = sum(1 for t in trades if t['t'] in ('BUY', 'BUY_HOLD'))
        sells = sum(1 for t in trades if t['t'] in ('SELL', 'STOP', 'PROFIT', 'PROFIT1/3', 'PROFIT2/3', 'PROFIT3/3'))

        return {
            's': symbol, 'ret': ret, 'buy_hold': buy_hold, 'excess': excess,
            'trades': len(trades),
            'buys': buys, 'sells': sells,
            'signals': dict(signal_stats),
            'final': cash,
            'agent_details': agent_details
        }
    
    def _empty(self, s):
        return {'s': s, 'ret': 0, 'buy_hold': 0, 'excess': 0,
                'trades': 0, 'buys': 0, 'sells': 0,
                'signals': {}, 'final': self.capital, 'agent_details': []}


def main():
    stocks = [
        # Batch 8 (10 stocks)
        '002294.SZ', '000802.SZ', '000426.SZ', '000963.SZ', '002350.SZ',
        '002007.SZ', '000999.SZ', '000895.SZ', '000596.SZ', '002405.SZ',
        # Batch 9 (10 stocks)
        '002487.SZ', '002180.SZ', '002142.SZ', '002097.SZ', '000776.SZ',
        '000425.SZ', '300003.SZ', '300015.SZ', '300033.SZ', '300059.SZ',
        # Batch 10 (10 stocks)
        '300122.SZ', '300129.SZ', '002920.SZ', '001979.SZ', '002459.SZ',
        '000651.SZ', '002241.SZ', '002594.SZ', '000568.SZ', '002304.SZ',
        # Batch 11 (10 stocks)
        '002311.SZ', '600745.SH', '600779.SH', '600900.SH', '600887.SH',
        '600886.SH', '601012.SH', '601006.SH', '600926.SH', '601111.SH',
        # Batch 12 (10 stocks)
        '601138.SH', '601166.SH', '601225.SH', '601288.SH', '601318.SH',
        '601336.SH', '601398.SH', '601601.SH', '601615.SH', '600919.SH',
        # Batch 13 (7 stocks)
        '000528.SZ', '300782.SZ', '600023.SH', '600276.SH', '603501.SH',
        '300236.SZ', '601860.SH',
    ]
    
    bt = MultiAgentBacktest()
    results = []
    
    print(f'🤖 多Agent回测 | {len(stocks)}只 × 180天 | 6+2 Agent架构')
    print(f'进程: ', end='', flush=True)
    
    for i, s in enumerate(stocks):
        sys.stdout.write(f'{i+1}..')
        sys.stdout.flush()
        r = bt.run_one(s)
        results.append(r)
    
    print()
    total = sum(r['ret'] for r in results)
    total_bh = sum(r['buy_hold'] for r in results)
    total_excess = sum(r['excess'] for r in results)
    wins = sum(1 for r in results if r['ret'] > 0)
    active = sum(1 for r in results if r['trades'] > 0)

    print(f'策略平均收益: {total/len(stocks):+.2%}')
    print(f'买入持有平均: {total_bh/len(stocks):+.2%}')
    print(f'超额平均收益: {total_excess/len(stocks):+.2%}')
    print(f'正收益: {wins}/{len(stocks)} ({wins/len(stocks):.0%})')
    print(f'有交易: {active}/{len(stocks)}')

    for r in sorted(results, key=lambda x: x['ret'], reverse=True):
        icon = '📈' if r['ret'] > 0.01 else '📉' if r['ret'] < -0.01 else '➡️'
        sigs = r.get('signals', {})
        sig_str = f'B{sigs.get("BUY",0)}/S{sigs.get("SELL",0)}/H{sigs.get("HOLD",0)}'
        print(f'  {icon} {r["s"]:12s} 策略{r["ret"]:+.2%} | BH{r["buy_hold"]:+.2%} | α{r["excess"]:+.2%}  trades={r["trades"]:2d}  [{sig_str}]')
    
    # === 详细Agent输出(前3只盈利+前3只亏损) ===
    print(f'\n{"="*70}')
    print('🔍 Agent中间判断详情')
    print(f'{"="*70}')
    
    sorted_results = sorted(results, key=lambda x: x['ret'], reverse=True)
    display_stocks = sorted_results[:3] + sorted_results[-3:]
    
    for r in display_stocks:
        details = r.get('agent_details', [])
        if not details:
            continue
        
        icon = '🟢' if r['ret'] > 0 else '🔴'
        print(f'\n{icon} {r["s"]} 收益{r["ret"]:+.2%}  交易{r["trades"]}次')
        print(f'{"─"*60}')
        
        # 统计各agent的投票分布
        from collections import Counter
        agent_votes_summary = {}
        for d in details:
            for a in d['agents']:
                if a['name'] not in agent_votes_summary:
                    agent_votes_summary[a['name']] = Counter()
                agent_votes_summary[a['name']][a['signal']] += 1
        
        print(f'{"Agent":35s} {"BUY":>5} {"HOLD":>5} {"SELL":>5}')
        for name, counts in agent_votes_summary.items():
            total = sum(counts.values())
            b = counts.get('BUY', 0); h = counts.get('HOLD', 0); s = counts.get('SELL', 0)
            print(f'{name:35s} {b:5d} {h:5d} {s:5d}')
        
        # 主管决策分布
        director_signals = Counter(d['director_signal'] for d in details)
        manager_signals = Counter(d['signal'] for d in details)
        print(f'{"主管综合:":35s} {director_signals.get("BUY",0):5d} {director_signals.get("HOLD",0):5d} {director_signals.get("SELL",0):5d}')
        print(f'{"经理最终:":35s} {manager_signals.get("BUY",0):5d} {manager_signals.get("HOLD",0):5d} {manager_signals.get("SELL",0):5d}')
        
        # 平均风险等级
        risk_count = Counter(d['risk'] for d in details)
        print(f'风险分布: low={risk_count.get("low",0)} medium={risk_count.get("medium",0)} high={risk_count.get("high",0)}')
    
    fn = f'backtest_multi_agent_{datetime.now().strftime("%Y%m%d_%H%M")}.json'
    with open(fn, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'Saved: {fn}')
    
    # ===== 研发团队LLM分析 =====
    print(f'\n{"="*70}')
    print('🔬 研发团队LLM分析 (Hy3 / Tencent TokenHub)')
    print(f'{"="*70}')
    
    from multi_agent_predictor import BacktestAnalyst, ModelImprover, PredictionImprover, QuantRDDirector
    from data_loader import DataLoader
    from sequence_tower import SequenceTower
    from transformer_tower_pytorch import TransformerTowerPyTorch
    
    loader = DataLoader(cache_dir='data')
    
    # 选前3盈利+后3亏损做分析
    analyze_stocks = sorted_results[:2] + sorted_results[-2:]
    
    rd_report = []
    for r in analyze_stocks:
        symbol = r['s']
        ret = r['ret']
        print(f'\n📋 研发团队分析: {symbol} (收益{ret*100:+.1f}%)')
        print(f'{"─"*50}')
        
        # 加载该股数据
        df = loader.load_price_data(symbol, days=360)
        if df is None: continue
        
        code = symbol.replace('.SH','').replace('.SZ','')
        seq = SequenceTower(sequence_length=60, forecast_horizon=1, feature_size=48)
        if (Path(__file__).parent / 'models' / f'{code}_sequence.pth').exists():
            seq.load(str(Path(__file__).parent / 'models' / f'{code}_sequence.pth'))
        
        trans = None
        tp = Path(__file__).parent / 'models' / f'transformer_pytorch_{code}.pth'
        if tp.exists():
            trans = TransformerTowerPyTorch(d_model=64, num_heads=4, num_layers=3, d_ff=256, dropout=0.1, sequence_length=60, forecast_horizon=5, feature_size=48)
            trans.load_model(str(tp))
        
        # 研发三Agent分析
        bt_analyst = BacktestAnalyst()
        model_impr = ModelImprover()
        pred_impr = PredictionImprover()
        rd_mgr = QuantRDDirector()
        
        bt_op = bt_analyst.analyze(symbol, results, False)
        print(f'  回测分析员: {bt_op.signal}({bt_op.confidence:.2f}) - {bt_op.reasoning[:80]}')
        
        model_op = model_impr.analyze(symbol, seq, trans, df, False)
        print(f'  模型改进员: {model_op.signal}({model_op.confidence:.2f}) - {model_op.reasoning[:80]}')
        
        pred_op = pred_impr.analyze(symbol, df, False)
        print(f'  预测改进员: {pred_op.signal}({pred_op.confidence:.2f}) - {pred_op.reasoning[:80]}')
        
        rd_op = rd_mgr.analyze(symbol, bt_op, model_op, pred_op, False)
        print(f'  🔬研发经理: {rd_op.signal}({rd_op.confidence:.2f}) - {rd_op.reasoning[:80]}')
        
        if rd_op.key_factors:
            print(f'  优化建议: {" | ".join(rd_op.key_factors[:3])}')
        
        rd_report.append({'symbol': symbol, 'ret': ret, 'rd_signal': rd_op.signal, 'suggestions': rd_op.key_factors})
    
    # 保存研发报告
    rd_fn = f'rd_report_{datetime.now().strftime("%Y%m%d_%H%M")}.json'
    with open(rd_fn, 'w') as f:
        json.dump(rd_report, f, indent=2, ensure_ascii=False, default=str)
    print(f'\n📁 研发报告: {rd_fn}')


if __name__ == '__main__':
    main()
