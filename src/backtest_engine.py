#!/usr/bin/env python3
"""
Phase 5 - 回测系统引擎

实现基于集成模型的历史回测、交易成本模拟、风险评估
目标：验证策略有效性，计算夏普比率、最大回撤等指标
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

from src.entry_optimizer import EntryOptimizer


class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, data_dir: str = None, initial_capital: float = 1000000,
                 entry_optimizer: Optional[EntryOptimizer] = None):
        """
        初始化回测引擎
        
        Args:
            data_dir: 数据目录
            initial_capital: 初始资金（默认 100 万）
            entry_optimizer: 进场优化器（可选，None 则使用默认 hybrid 策略）
        """
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent
        self.initial_capital = initial_capital
        self.results = {}
        self.entry_optimizer = entry_optimizer or EntryOptimizer()
        
        # 交易成本参数
        self.commission_rate = 0.00025  # 佣金：万分之 2.5
        self.slippage_rate = 0.001      # 滑点：0.1%
        self.stamp_tax = 0.001          # 印花税：0.1%（仅卖出）
        
        # 最小交易单位
        self.min_shares = 100  # A 股最小 100 股
        
    def load_price_data(self, symbol: str, days: int = 500) -> pd.DataFrame:
        """加载历史价格数据"""
        import glob
        data_dir = self.data_dir / 'data'
        
        # 优先匹配 {symbol}_{exchange}_price_{days}d.parquet 模式
        patterns = [
            str(data_dir / f'{symbol}_*_price_{days}d.parquet'),
            str(data_dir / f'{symbol}_*_price_560d.parquet'),
            str(data_dir / f'{symbol}_*_price_500d.parquet'),
            str(data_dir / f'{symbol}_*_price_420d.parquet'),
            str(data_dir / f'{symbol}_*_price_360d.parquet'),
            str(data_dir / f'{symbol}_*_price_300d.parquet'),
            str(data_dir / f'{symbol}_price_120d.parquet'),
            str(data_dir / f'{symbol}_price_60d.parquet'),
            str(data_dir / f'{symbol}_daily.csv'),
        ]
        
        for pattern in patterns:
            matches = sorted(glob.glob(pattern), reverse=True)
            for data_file_str in matches:
                data_file = Path(data_file_str)
                if data_file.exists():
                    if data_file.suffix == '.parquet':
                        df = pd.read_parquet(data_file)
                        if 'date' not in df.columns and 'trade_date' in df.columns:
                            df['date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
                    else:
                        df = pd.read_csv(data_file, parse_dates=['date'])
                    
                    df = df.sort_values('date').tail(days)
                    return df
        
        return None
    
    def load_predictions(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        加载模型预测结果
        
        Returns:
            包含预测结果的 DataFrame
        """
        pred_file = self.data_dir / 'data' / f'{symbol}_predictions.jsonl'
        
        if pred_file.exists():
            predictions = []
            with open(pred_file, 'r', encoding='utf-8') as f:
                for line in f:
                    predictions.append(json.loads(line))
            
            df = pd.DataFrame(predictions)
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            return df
        
        return None
    
    def generate_signals(self, pred_df: pd.DataFrame, threshold: float = 0.55) -> pd.Series:
        """
        根据预测概率生成交易信号
        
        Args:
            pred_df: 预测结果 DataFrame
            threshold: 开仓阈值（默认 0.55，即概率>55% 才开仓）
            
        Returns:
            信号序列：1=买入，-1=卖出，0=持仓观望
        """
        signals = []
        position = 0  # 当前持仓：0=空仓，1=持仓
        
        for idx, row in pred_df.iterrows():
            prob_up = row.get('prob_up', 0.5)
            
            if position == 0:
                # 空仓状态
                if prob_up >= threshold:
                    signals.append(1)  # 买入信号
                    position = 1
                else:
                    signals.append(0)  # 观望
            else:
                # 持仓状态
                if prob_up < (1 - threshold):
                    signals.append(-1)  # 卖出信号
                    position = 0
                else:
                    signals.append(0)  # 继续持仓
        
        return pd.Series(signals, index=pred_df.index)
    
    def execute_backtest(self, price_df: pd.DataFrame, signals: pd.Series,
                        symbol: str) -> Dict:
        """
        执行回测
        
        Args:
            price_df: 价格数据
            signals: 交易信号
            symbol: 股票代码
            
        Returns:
            回测结果字典
        """
        # 对齐数据
        common_idx = price_df.index.intersection(signals.index)
        price_df = price_df.loc[common_idx].copy()
        signals = signals.loc[common_idx].copy()
        
        # 初始化账户
        cash = self.initial_capital
        shares = 0
        positions = []
        trades = []
        portfolio_values = []
        
        # 交易记录
        trade_log = []
        
        # 回撤控制增强: 跟踪每笔持仓的入场价和峰值
        position_entry_price = 0.0
        position_peak_price = 0.0
        position_drawdown = 0.0
        portfolio_peak_value = self.initial_capital
        portfolio_drawdown = 0.0
        position_cooling_days = 0  # 冷却期计数器

        # 进场优化器: 重置状态
        self.entry_optimizer.reset()
        entry_opt_log = []  # 记录进场优化事件
        # 构建完整的原始 df（含 high/low）供优化器使用
        price_full = price_df.reset_index(drop=True)
        
        for i, (idx, signal) in enumerate(signals.items()):
            current_price = price_df.loc[idx, 'close']
            date = price_df.loc[idx, 'date']
            data_i = price_df.index.get_loc(idx)  # 在完整 df 中的位置
            
            # 回撤控制增强: 更新持仓峰值和回撤
            if shares > 0:
                position_peak_price = max(position_peak_price, current_price)
                position_drawdown = (current_price - position_peak_price) / position_peak_price if position_peak_price > 0 else 0
            
            # 计算当前组合价值
            portfolio_value = cash + shares * current_price
            portfolio_peak_value = max(portfolio_peak_value, portfolio_value)
            portfolio_drawdown = (portfolio_value - portfolio_peak_value) / portfolio_peak_value if portfolio_peak_value > 0 else 0
            portfolio_values.append({
                'date': date,
                'cash': cash,
                'shares': shares,
                'price': current_price,
                'value': portfolio_value
            })
            
            # 回撤控制增强: 冷却期处理
            if position_cooling_days > 0:
                position_cooling_days -= 1

            # === 进场优化: 检查待执行的限价单 ===
            if shares == 0 and self.entry_optimizer.has_pending_for(symbol):
                filled, fill_price, desc = self.entry_optimizer.check_pending_orders(
                    symbol, price_full, data_i)
                if filled:
                    # 限价单成交，执行买入
                    position_multiplier = 1.0
                    if portfolio_drawdown < -0.10:
                        position_multiplier = 0.5
                    available_cash = cash * position_multiplier
                    max_shares = int(available_cash / (fill_price * 1.01))
                    buy_shares = max(max_shares // self.min_shares * self.min_shares, 0)
                    if buy_shares > 0:
                        cost = buy_shares * fill_price
                        commission = cost * self.commission_rate
                        total_cost = cost + commission
                        if total_cost <= cash:
                            cash -= total_cost
                            shares += buy_shares
                            position_entry_price = fill_price
                            position_peak_price = fill_price
                            position_drawdown = 0.0
                            trade_log.append({
                                'date': date,
                                'type': 'BUY_ENTRY_OPT',
                                'price': current_price,
                                'exec_price': float(fill_price),
                                'shares': buy_shares,
                                'cost': float(total_cost),
                                'cash_after': float(cash),
                                'shares_after': int(shares),
                                'entry_note': desc,
                                'position_multiplier': position_multiplier
                            })
                            entry_opt_log.append({
                                'date': str(date),
                                'type': 'filled',
                                'desc': desc,
                                'fill_price': float(fill_price),
                                'signal_price': float(current_price)
                            })
                            continue  # 已买入，跳过后续信号
            
            # 回撤控制增强: 单股东最大回撤 > 15% → 强制平仓不再买入
            if shares > 0 and position_drawdown < -0.15:
                effective_price = current_price * (1 - self.slippage_rate)
                revenue = shares * effective_price
                commission = revenue * self.commission_rate
                stamp_tax = revenue * self.stamp_tax
                total_revenue = revenue - commission - stamp_tax
                
                trade_log.append({
                    'date': date,
                    'type': 'SELL',
                    'price': current_price,
                    'shares': shares,
                    'revenue': total_revenue,
                    'cash_after': cash + total_revenue,
                    'shares_after': 0,
                    'reason': f'drawdown_protect:{position_drawdown:.1%}'
                })
                
                cash += total_revenue
                shares = 0
                position_entry_price = 0.0
                position_peak_price = 0.0
                position_drawdown = 0.0
                position_cooling_days = 20  # 回撤保护后冷却20天
                print(f'[回撤保护] ⛔ {symbol} 持仓回撤{position_drawdown:.1%} > 15%, 强制平仓+' +
                      (f'冷却{position_cooling_days}天' if position_cooling_days > 0 else ''))
                continue
            
            if signal == 1 and cash > 0 and position_cooling_days == 0:
                # 买入信号 → 使用进场优化器
                opt_price, opt_desc = self.entry_optimizer.get_entry_price(
                    symbol, 'BUY', current_price, price_full, data_i)

                if opt_price is not None:
                    # 优化器允许立即进场（突破确认/均线回踩等）
                    effective_price = opt_price
                    position_multiplier = 1.0
                    if portfolio_drawdown < -0.10:
                        position_multiplier = 0.5
                        if not hasattr(self, '_risk_log_count'):
                            self._risk_log_count = 0
                        self._risk_log_count += 1
                        if self._risk_log_count % 20 == 1 or self._risk_log_count <= 3:
                            print(f'[组合风控] ⚠️ 组合回撤{portfolio_drawdown:.1%} > 10%, 仓位降至50% (第{self._risk_log_count}次)')

                    available_cash = cash * position_multiplier
                    max_shares = int(available_cash / (effective_price * 1.01))
                    buy_shares = max(max_shares // self.min_shares * self.min_shares, 0)

                    if buy_shares > 0:
                        cost = buy_shares * effective_price
                        commission = cost * self.commission_rate
                        total_cost = cost + commission

                        if total_cost <= cash:
                            cash -= total_cost
                            shares += buy_shares
                            position_entry_price = effective_price
                            position_peak_price = effective_price
                            position_drawdown = 0.0

                            trade_log.append({
                                'date': date,
                                'type': 'BUY_ENTRY_OPT',
                                'price': current_price,
                                'exec_price': float(effective_price),
                                'shares': buy_shares,
                                'cost': float(total_cost),
                                'cash_after': float(cash),
                                'shares_after': int(shares),
                                'entry_note': opt_desc,
                                'position_multiplier': position_multiplier
                            })
                            entry_opt_log.append({
                                'date': str(date),
                                'type': 'direct',
                                'desc': opt_desc,
                                'fill_price': float(effective_price),
                                'signal_price': float(current_price)
                            })
                else:
                    # 优化器延迟进场（设限价单等待），记录日志
                    entry_opt_log.append({
                        'date': str(date),
                        'type': 'pending',
                        'desc': opt_desc,
                        'signal_price': float(current_price)
                    })
            
            elif signal == -1 and shares > 0:
                # 卖出信号
                # 计算卖出收入（考虑滑点、佣金和印花税）
                effective_price = current_price * (1 - self.slippage_rate)
                revenue = shares * effective_price
                commission = revenue * self.commission_rate
                stamp_tax = revenue * self.stamp_tax
                total_revenue = revenue - commission - stamp_tax
                
                trade_log.append({
                    'date': date,
                    'type': 'SELL',
                    'price': current_price,
                    'shares': shares,
                    'revenue': total_revenue,
                    'cash_after': cash + total_revenue,
                    'shares_after': 0
                })
                
                cash += total_revenue
                shares = 0
                position_entry_price = 0.0
                position_peak_price = 0.0
                position_drawdown = 0.0
        
        # 最终组合价值
        final_price = price_df.iloc[-1]['close']
        final_value = cash + shares * final_price
        
        # 计算收益指标
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        # 计算每日收益率
        values_df = pd.DataFrame(portfolio_values)
        values_df['daily_return'] = values_df['value'].pct_change()
        
        # 年化收益率（假设 252 个交易日）
        trading_days = len(values_df)
        annual_return = (1 + total_return) ** (252 / trading_days) - 1
        
        # 计算波动率
        daily_vol = values_df['daily_return'].std()
        annual_vol = daily_vol * np.sqrt(252)
        
        # 夏普比率（假设无风险利率 3%）
        risk_free_rate = 0.03
        sharpe_ratio = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0
        
        # 最大回撤
        values_df['cummax'] = values_df['value'].cummax()
        values_df['drawdown'] = (values_df['value'] - values_df['cummax']) / values_df['cummax']
        max_drawdown = values_df['drawdown'].min()
        
        # 胜率
        winning_trades = [t for t in trade_log if t['type'] == 'SELL']
        buy_types = ('BUY', 'BUY_ENTRY_OPT')
        if len(winning_trades) >= 2:
            trade_returns = []
            for i in range(1, len(winning_trades)):
                buy_trade = trade_log[trade_log.index(winning_trades[i]) - 1]
                if buy_trade['type'] in buy_types:
                    ret = (winning_trades[i]['revenue'] - buy_trade['cost']) / buy_trade['cost']
                    trade_returns.append(ret)
            win_rate = sum(1 for r in trade_returns if r > 0) / len(trade_returns) if trade_returns else 0
        else:
            win_rate = 0
        
        # 盈亏比
        if len(winning_trades) >= 2:
            profits = [r for r in trade_returns if r > 0]
            losses = [abs(r) for r in trade_returns if r < 0]
            profit_factor = (sum(profits) / len(profits)) / (sum(losses) / len(losses)) if profits and losses else 0
        else:
            profit_factor = 0
        
        # 收集进场优化统计
        entry_stats = self.entry_optimizer.stats.copy()
        entry_stats['entry_opt_log'] = entry_opt_log[-20:]  # 最近 20 条

        result = {
            'symbol': symbol,
            'period': {
                'start': str(values_df.iloc[0]['date'].date()),
                'end': str(values_df.iloc[-1]['date'].date()),
                'trading_days': trading_days
            },
            'capital': {
                'initial': self.initial_capital,
                'final': final_value,
                'cash': cash,
                'stock_value': shares * final_price
            },
            'returns': {
                'total_return': total_return,
                'annual_return': annual_return,
                'total_return_pct': f'{total_return:.2%}',
                'annual_return_pct': f'{annual_return:.2%}'
            },
            'risk': {
                'annual_volatility': annual_vol,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'max_drawdown_pct': f'{max_drawdown:.2%}'
            },
            'trades': {
                'total_trades': len(trade_log),
                'buy_trades': sum(1 for t in trade_log if t['type'] in ('BUY', 'BUY_ENTRY_OPT')),
                'sell_trades': len(winning_trades),
                'win_rate': win_rate,
                'profit_factor': profit_factor
            },
            'costs': {
                'commission_rate': self.commission_rate,
                'slippage_rate': self.slippage_rate,
                'stamp_tax': self.stamp_tax
            },
            'entry_optimization': entry_stats,
            'trade_log': trade_log[-10:],  # 最近 10 笔交易
            'timestamp': datetime.now().isoformat()
        }
        
        return result
    
    def benchmark_compare(self, price_df: pd.DataFrame) -> Dict:
        """
        计算基准收益（买入持有策略）
        
        Returns:
            基准收益指标
        """
        start_price = price_df.iloc[0]['close']
        end_price = price_df.iloc[-1]['close']
        
        benchmark_return = (end_price - start_price) / start_price
        
        # 计算基准波动率
        price_df = price_df.copy()
        price_df['daily_return'] = price_df['close'].pct_change()
        daily_vol = price_df['daily_return'].std()
        annual_vol = daily_vol * np.sqrt(252)
        
        # 最大回撤
        price_df['cummax'] = price_df['close'].cummax()
        price_df['drawdown'] = (price_df['close'] - price_df['cummax']) / price_df['cummax']
        max_dd = price_df['drawdown'].min()
        
        return {
            'total_return': benchmark_return,
            'annual_volatility': annual_vol,
            'max_drawdown': max_dd,
            'sharpe_ratio': (benchmark_return * 252 / len(price_df) - 0.03) / annual_vol if annual_vol > 0 else 0
        }
    
    def run_full_backtest(self, symbol: str, threshold: float = 0.55) -> Dict:
        """
        运行完整回测流程
        
        Args:
            symbol: 股票代码
            threshold: 开仓阈值
            
        Returns:
            完整回测结果
        """
        print(f"\n{'='*60}")
        print(f"🔙 Phase 5 回测系统 - {symbol}")
        print(f"{'='*60}")
        
        # 加载数据
        print("\n📥 加载价格数据...")
        price_df = self.load_price_data(symbol, days=500)
        if price_df is None or len(price_df) < 200:
            return {'error': '数据不足'}
        
        # 加载预测
        print("📥 加载预测结果...")
        pred_df = self.load_predictions(symbol)
        
        if pred_df is None or len(pred_df) < 50:
            print("⚠️  未找到预测数据，使用模拟信号...")
            # 生成模拟预测（基于价格动量）
            price_df['returns'] = price_df['close'].pct_change()
            price_df['prob_up'] = (price_df['returns'].rolling(5).mean() > 0).astype(float) * 0.6 + 0.2
            price_df['prob_up'] = price_df['prob_up'].clip(0.3, 0.8)
            pred_df = price_df[['date', 'prob_up']].copy()
            pred_df = pred_df.dropna()
        
        print(f"   价格数据：{len(price_df)} 条")
        print(f"   预测数据：{len(pred_df)} 条")
        
        # 生成信号
        print("\n📡 生成交易信号...")
        signals = self.generate_signals(pred_df, threshold=threshold)
        buy_signals = (signals == 1).sum()
        sell_signals = (signals == -1).sum()
        print(f"   买入信号：{buy_signals} 次")
        print(f"   卖出信号：{sell_signals} 次")
        
        # 执行回测
        print("\n🚀 执行回测...")
        backtest_result = self.execute_backtest(price_df, signals, symbol)
        
        # 基准对比
        print("📊 计算基准收益...")
        benchmark_result = self.benchmark_compare(price_df)
        
        # 合并结果
        result = {
            **backtest_result,
            'benchmark': benchmark_result,
            'alpha': backtest_result['returns']['total_return'] - benchmark_result['total_return'],
            'threshold': threshold
        }
        
        # 保存结果
        self._save_results(result, symbol)
        
        # 打印报告
        self._print_report(result)
        
        return result
    
    def _save_results(self, result: Dict, symbol: str):
        """保存回测结果"""
        output_dir = self.data_dir / 'data'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存详细结果（处理 Timestamp 序列化）
        def _json_serializer(obj):
            if isinstance(obj, (pd.Timestamp, datetime)):
                return obj.isoformat()
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return str(obj)
        
        output_file = output_dir / f'{symbol}_backtest_results.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=_json_serializer)
        
        # 追加历史
        history_file = output_dir / 'backtest_history.jsonl'
        with open(history_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result, ensure_ascii=False, default=_json_serializer) + '\n')
    
    def _print_report(self, result: Dict):
        """打印回测报告"""
        print(f"\n{'='*60}")
        print(f"📊 {result['symbol']} 回测报告")
        print(f"{'='*60}")
        
        print(f"\n📅 回测周期：{result['period']['start']} 至 {result['period']['end']}")
        print(f"   交易日数：{result['period']['trading_days']} 天")
        
        print(f"\n💰 收益情况:")
        print(f"   初始资金：¥{result['capital']['initial']:,.0f}")
        print(f"   最终价值：¥{result['capital']['final']:,.0f}")
        print(f"   总收益率：{result['returns']['total_return_pct']}")
        print(f"   年化收益：{result['returns']['annual_return_pct']}")
        
        print(f"\n📈 基准对比（买入持有）:")
        print(f"   基准收益：{result['benchmark']['total_return']:.2%}")
        print(f"   超额收益：{result['alpha']:.2%}")
        
        print(f"\n⚠️  风险指标:")
        print(f"   年化波动：{result['risk']['annual_volatility']:.2%}")
        print(f"   夏普比率：{result['risk']['sharpe_ratio']:.3f}")
        print(f"   最大回撤：{result['risk']['max_drawdown_pct']}")
        
        print(f"\n📊 交易统计:")
        print(f"   总交易次数：{result['trades']['total_trades']}")
        print(f"   买入次数：{result['trades']['buy_trades']}")
        print(f"   卖出次数：{result['trades']['sell_trades']}")
        print(f"   胜率：{result['trades']['win_rate']:.2%}")
        print(f"   盈亏比：{result['trades']['profit_factor']:.2f}")
        
        print(f"\n💸 交易成本:")
        print(f"   佣金：{result['costs']['commission_rate']:.2%}")
        print(f"   滑点：{result['costs']['slippage_rate']:.2%}")
        print(f"   印花税：{result['costs']['stamp_tax']:.2%}")
        
        # 最近交易
        if result['trade_log']:
            print(f"\n📝 最近交易:")
            for trade in result['trade_log'][-5:]:
                date = trade['date'].strftime('%Y-%m-%d') if hasattr(trade['date'], 'strftime') else str(trade['date'])
                if trade['type'] == 'BUY':
                    print(f"   {date} 买入 {trade['shares']} 股 @ ¥{trade['price']:.2f}")
                else:
                    print(f"   {date} 卖出 {trade['shares']} 股 @ ¥{trade['price']:.2f}")
        
        # 评级
        print(f"\n🏆 策略评级:")
        sharpe = result['risk']['sharpe_ratio']
        if sharpe > 2.0:
            rating = "⭐⭐⭐⭐⭐ 优秀"
        elif sharpe > 1.5:
            rating = "⭐⭐⭐⭐ 良好"
        elif sharpe > 1.0:
            rating = "⭐⭐⭐ 中等"
        elif sharpe > 0.5:
            rating = "⭐⭐ 一般"
        else:
            rating = "⭐ 需改进"
        print(f"   {rating}")
        
        print(f"\n💾 结果已保存至：data/{result['symbol']}_backtest_results.json")
        print(f"{'='*60}\n")


def main():
    """CLI 入口"""
    import sys
    
    if len(sys.argv) < 2:
        print("用法：python backtest_engine.py <股票代码> [阈值]")
        print("示例：python backtest_engine.py sh600519")
        print("      python backtest_engine.py sh600519 0.6")
        sys.exit(1)
    
    symbol = sys.argv[1]
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.55
    
    engine = BacktestEngine()
    engine.run_full_backtest(symbol, threshold=threshold)


if __name__ == '__main__':
    main()