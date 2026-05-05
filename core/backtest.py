"""
回测引擎 v2 — 时间驱动，严格 T→T+1，含滑点/手续费/风控/完整指标矩阵
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, List, Callable, Tuple
from datetime import datetime
import json
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import warnings
warnings.filterwarnings('ignore')

from core.data_pipeline import DataPipeline
from core.risk_manager import RiskManager


def _get_backend_log():
    try:
        import builtins as _b
        if hasattr(_b, '_web_log'):
            return _b._web_log
    except:
        pass
    return lambda msg, level='INFO': None


class BacktestEngineV2:
    """
    回测引擎 v2

    核心原则：
    - 时间严格推进 T → T+1，不跳点
    - 信号基于 T 日收盘后数据，T+1 日开盘执行
    - 滑点 ≥0.1%，佣金万2.5，印花税（卖）千1
    - 支持多种策略模式
    """

    def __init__(self, initial_capital: float = 1000000.0,
                 commission_rate: float = 0.00025,
                 stamp_tax_rate: float = 0.001,
                 slippage_rate: float = 0.001):
        self.initial_capital = initial_capital
        self.commission = commission_rate
        self.stamp_tax = stamp_tax_rate
        self.slippage = slippage_rate
        self.min_shares = 100  # A 股：100 股起
        self.data_dir = Path(__file__).parent.parent / 'data'
        self.pipeline = DataPipeline()
        self.risk = RiskManager()

    # ============================================================
    # 策略注册表
    # ============================================================
    STRATEGIES = {}

    @classmethod
    def register_strategy(cls, name: str):
        """装饰器：注册策略"""
        def wrapper(func):
            cls.STRATEGIES[name] = func
            return func
        return wrapper

    # ============================================================
    # 核心回测循环
    # ============================================================
    def run(self, symbol: str, strategy: str = 'trend',
            days: int = 180, params: Optional[Dict] = None) -> Dict:
        """
        运行完整回测

        Args:
            symbol: 股票代码（如 301308.SZ）
            strategy: 策略名
            days: 历史天数
            params: 策略参数

        Returns:
            回测结果字典
        """
        params = params or {}

        # 1. 加载并处理数据（多取 warmup：最长指标周期60 + 标签前瞻5 + 策略warmup20）
        raw_days = days + 100
        df = self.pipeline.full_pipeline(symbol, max(raw_days, 150))
        if df is None or len(df) < 30:
            return {
                'success': False, 'symbol': symbol,
                'message': f'数据不足 ({(len(df) if df is not None else 0)})'
            }

        # 只保留回测区间
        df = df.tail(days + 30).reset_index(drop=True)

        # 2. 获取策略函数
        if strategy not in self.STRATEGIES:
            return {'success': False, 'symbol': symbol,
                    'message': f'未知策略: {strategy}'}
        strategy_fn = self.STRATEGIES[strategy]

        # 3. 运行回测循环
        result = self._execute(df, strategy_fn, params)

        # 4. 计算完整指标
        result['metrics'] = self._calc_metrics(result)
        result['success'] = True
        result['symbol'] = symbol
        result['strategy'] = strategy
        result['params'] = params
        result['timestamp'] = datetime.now().isoformat()

        # 日志
        m = result.get('metrics', {})
        _log = _get_backend_log()
        _log(f"回测 {symbol} {strategy} {days}d → 收益{m.get('total_return_pct','?')} 夏普{m.get('sharpe_ratio',0):.3f} 回撤{m.get('max_drawdown_pct','?')} 交易{m.get('total_trades',0)}笔", "INFO")

        return result

    def _execute(self, df: pd.DataFrame, strategy_fn: Callable,
                  params: Dict) -> Dict:
        """时间驱动回测循环"""
        # 初始化
        cash = self.initial_capital
        shares = 0
        entry_price = 0.0  # 持仓均价
        trades = []
        daily_values = []

        n = len(df)
        # warmup：取策略参数里最长的窗口 + 保险
        strategy_warmup = params.get('long_ma', params.get('period', 20))
        warmup = max(params.get('warmup', strategy_warmup), strategy_warmup)

        for i in range(warmup, n):
            row = df.iloc[i]
            date = row['date']
            close = row['close']

            # === 生成信号（用 T 日收盘后的信息，T+1 日执行）===
            signal = strategy_fn(df, i, params)

            # === 计算当前市值 ===
            portfolio_value = cash + shares * close
            daily_values.append({
                'date': str(date) if hasattr(date, 'strftime') else str(date),
                'cash': float(cash),
                'shares': int(shares),
                'price': float(close),
                'value': float(portfolio_value)
            })

            # === 买入执行（T+1 开盘价近似 = T 收盘 * (1 + 滑点)）===
            if signal == 'BUY' and cash > 0:
                buy_price = close * (1 + self.slippage)  # 滑点
                max_budget = cash * 0.95  # 留 5% 现金
                shares_to_buy = int(max_budget / (buy_price * 1.01))
                shares_to_buy = max(shares_to_buy // self.min_shares * self.min_shares, 0)

                if shares_to_buy > 0:
                    cost = shares_to_buy * buy_price
                    fee = cost * self.commission
                    total_cost = cost + fee

                    if total_cost <= cash:
                        # 买入前检查风控（仓位上限）
                        position_pct = total_cost / portfolio_value
                        if position_pct > self.risk.max_single_position:
                            shares_to_buy = int(
                                portfolio_value * self.risk.max_single_position * 0.95
                                / buy_price / self.min_shares
                            ) * self.min_shares
                            cost = shares_to_buy * buy_price
                            fee = cost * self.commission
                            total_cost = cost + fee

                        if shares_to_buy > 0 and total_cost <= cash:
                            cash -= total_cost
                            # 更新均价
                            if shares > 0:
                                entry_price = (entry_price * shares + cost) / (shares + shares_to_buy)
                            else:
                                entry_price = buy_price
                            shares += shares_to_buy

                            trades.append({
                                'date': str(date),
                                'type': 'BUY',
                                'price': float(close),
                                'exec_price': float(buy_price),
                                'shares': shares_to_buy,
                                'cost': float(total_cost),
                                'fee': float(fee),
                                'cash_after': float(cash),
                                'shares_after': int(shares)
                            })

            # === 卖出执行 ===
            if signal == 'SELL' and shares > 0:
                # 先卖出，后买入（避免同时持有多只）
                sell_price = close * (1 - self.slippage)
                revenue = shares * sell_price
                fee = revenue * self.commission
                tax = revenue * self.stamp_tax
                net_revenue = revenue - fee - tax

                trades.append({
                    'date': str(date),
                    'type': 'SELL',
                    'price': float(close),
                    'exec_price': float(sell_price),
                    'shares': int(shares),
                    'revenue': float(net_revenue),
                    'fee': float(fee),
                    'tax': float(tax),
                    'cash_after': float(cash + net_revenue),
                    'shares_after': 0
                })

                cash += net_revenue
                entry_price = 0.0
                shares = 0

        # 最终持仓估值
        final_price = df.iloc[-1]['close']
        final_value = cash + shares * final_price

        return {
            'period': {
                'start': str(df.iloc[warmup]['date']),
                'end': str(df.iloc[-1]['date']),
                'trading_days': n - warmup
            },
            'capital': {
                'initial': self.initial_capital,
                'final': float(final_value),
                'cash': float(cash),
                'stock_value': float(shares * final_price)
            },
            'daily_values': daily_values,
            'trades': trades
        }

    # ============================================================
    # 指标计算
    # ============================================================
    def _calc_metrics(self, result: Dict) -> Dict:
        """计算完整回测指标矩阵"""
        dv = result.get('daily_values', [])
        trades = result.get('trades', [])
        capital = result.get('capital', {})
        initial = capital.get('initial', self.initial_capital)
        final = capital.get('final', initial)

        if len(dv) < 2:
            return {}

        values = np.array([d['value'] for d in dv])
        total_return = (final - initial) / initial
        trading_days = len(dv)

        # 年化
        annual_return = (1 + total_return) ** (252 / max(trading_days, 1)) - 1

        # 日收益率
        daily_returns = np.diff(values) / values[:-1]

        # 波动率
        daily_vol = daily_returns.std() if len(daily_returns) > 1 else 0
        annual_vol = daily_vol * np.sqrt(252)

        # 夏普
        sharpe = self.risk.calc_sharpe(daily_returns)

        # 索提诺
        sortino = self.risk.calc_sortino(daily_returns)

        # 最大回撤
        mdd_info = self.risk.calc_max_drawdown(values)

        # Calmar
        calmar = self.risk.calc_calmar(annual_return, mdd_info['mdd'])

        # VaR (95% / 99%)
        var_95 = self.risk.calc_var(daily_returns, 0.05)
        var_99 = self.risk.calc_var(daily_returns, 0.01)

        # 偏度/峰度
        bias = self.risk.calc_bias(daily_returns)

        # 胜率/盈亏比
        trade_returns = []
        buy_trades = [t for t in trades if t['type'] == 'BUY']
        sell_trades = [t for t in trades if t['type'] == 'SELL']
        for sell in sell_trades:
            # 找到这笔卖出对应的买入
            for buy in reversed(buy_trades):
                if buy['date'] <= sell['date'] and buy['shares'] >= sell['shares']:
                    ret = (sell['revenue'] - buy['cost']) / buy['cost']
                    trade_returns.append(ret)
                    # 把买入的股数扣掉（支持多笔分批）
                    buy['shares'] -= sell['shares']
                    if buy['shares'] <= 0:
                        buy_trades.remove(buy)
                    break
        win_stats = self.risk.calc_win_rate(trade_returns)

        # 信息系数（feature_predict vs actual return）
        ic = None

        return {
            'total_return': float(total_return),
            'total_return_pct': f'{total_return*100:.2f}%',
            'annual_return': float(annual_return),
            'annual_return_pct': f'{annual_return*100:.2f}%',
            'annual_volatility': float(annual_vol),
            'sharpe_ratio': float(sharpe),
            'sortino_ratio': float(sortino),
            'calmar_ratio': float(calmar),
            'max_drawdown': float(mdd_info['mdd']),
            'max_drawdown_pct': f"{mdd_info['mdd']*100:.2f}%",
            'max_drawdown_period': {
                'start': int(mdd_info['mdd_start']),
                'end': int(mdd_info['mdd_end'])
            },
            'var_95': float(var_95),
            'var_95_pct': f'{var_95*100:.2f}%',
            'var_99': float(var_99),
            'var_99_pct': f'{var_99*100:.2f}%',
            'skewness': 0.0 if bias.get('skewness') is None or (isinstance(bias.get('skewness'), float) and (bias['skewness'] != bias['skewness'])) else float(bias['skewness']),
            'kurtosis': 0.0 if bias.get('kurtosis') is None or (isinstance(bias.get('kurtosis'), float) and (bias['kurtosis'] != bias['kurtosis'])) else float(bias['kurtosis']),
            'total_trades': len(trades),
            'buy_count': sum(1 for t in trades if t['type'] == 'BUY'),
            'sell_count': sum(1 for t in trades if t['type'] == 'SELL'),
            **win_stats,
            'costs': {
                'commission_rate': self.commission,
                'stamp_tax_rate': self.stamp_tax,
                'slippage_rate': self.slippage
            }
        }

    def run_batch(self, backtests: List[Dict]) -> List[Dict]:
        """批量回测（网格搜索用）"""
        results = []
        for bt in backtests:
            try:
                result = self.run(**bt)
                results.append(result)
            except Exception as e:
                results.append({'success': False, 'error': str(e), **bt})
        return results


# ============================================================
# 内置策略
# ============================================================

@BacktestEngineV2.register_strategy('trend')
def strategy_trend(df: pd.DataFrame, i: int, params: Dict) -> str:
    """均线趋势跟踪 — 金叉/死叉"""
    short_ma = params.get('short_ma', 5)
    long_ma = params.get('long_ma', 20)
    threshold = params.get('threshold', 0.005)  # 0.5% 缓冲区防频繁交易

    if i < long_ma:
        return 'HOLD'

    sma = df['close'].iloc[i-short_ma:i].mean()
    lma = df['close'].iloc[i-long_ma:i].mean()

    if sma > lma * (1 + threshold):
        return 'BUY'
    elif sma < lma * (1 - threshold):
        return 'SELL'
    return 'HOLD'


@BacktestEngineV2.register_strategy('mean_reversion')
def strategy_mean_reversion(df: pd.DataFrame, i: int, params: Dict) -> str:
    """均值回归 — 偏离短期均线过大时回归"""
    period = params.get('period', 20)
    threshold = params.get('threshold', 0.03)  # 偏离 3%

    if i < period:
        return 'HOLD'

    avg = df['close'].iloc[i-period:i].mean()
    current = df['close'].iloc[i]
    deviation = (current - avg) / avg

    if deviation < -threshold:
        return 'BUY'
    elif deviation > threshold:
        return 'SELL'
    return 'HOLD'


@BacktestEngineV2.register_strategy('rsi')
def strategy_rsi(df: pd.DataFrame, i: int, params: Dict) -> str:
    """RSI 超买超卖"""
    period = params.get('period', 14)
    overbought = params.get('overbought', 70)
    oversold = params.get('oversold', 30)
    rsi_col = f'rsi_{period}'

    if rsi_col not in df.columns or i < period:
        return 'HOLD'

    rsi = df[rsi_col].iloc[i]
    if rsi < oversold:
        return 'BUY'
    elif rsi > overbought:
        return 'SELL'
    return 'HOLD'


# ============================================================
# 便捷函数
# ============================================================

def run_backtest(symbol: str, strategy: str = 'trend',
                 days: int = 180, initial_capital: float = 1000000,
                 **kwargs) -> Dict:
    """便捷入口：用于 API 调用"""
    engine = BacktestEngineV2(initial_capital=initial_capital)
    return engine.run(symbol, strategy, days, params=kwargs)


def run_grid_search(symbol: str, strategy: str = 'trend',
                    days: int = 180, param_grid: Optional[Dict] = None) -> List[Dict]:
    """网格搜索参数"""
    if param_grid is None:
        if strategy == 'trend':
            param_grid = {
                'short_ma': [3, 5, 10],
                'long_ma': [10, 20, 30],
                'threshold': [0.003, 0.005, 0.01]
            }
        elif strategy == 'mean_reversion':
            param_grid = {
                'period': [10, 20, 30],
                'threshold': [0.02, 0.03, 0.05]
            }
        else:
            param_grid = {}

    # 生成所有组合
    from itertools import product
    keys = list(param_grid.keys())
    combos = list(product(*param_grid.values()))

    results = []
    engine = BacktestEngineV2()
    for combo in combos:
        params = dict(zip(keys, combo))
        result = engine.run(symbol, strategy, days, params=params)
        m = result.get('metrics', {})
        results.append({
            'params': params,
            'sharpe': m.get('sharpe_ratio', 0),
            'total_return': m.get('total_return', 0),
            'max_drawdown': m.get('max_drawdown', 0),
            'win_rate': m.get('win_rate', 0),
        })
        print(f"  {params} → SHARPE={m.get('sharpe_ratio',0):.3f}  RETURN={m.get('total_return',0)*100:.1f}%")

    # 按夏普排序
    results.sort(key=lambda r: r['sharpe'], reverse=True)
    return results


if __name__ == '__main__':
    # 测试
    engine = BacktestEngineV2()
    r = engine.run('301308.SZ', 'trend', days=180,
                   params={'short_ma': 5, 'long_ma': 20, 'threshold': 0.005})
    m = r.get('metrics', {})
    print(f"\n=== 回测结果: {r['symbol']} ===")
    print(f"策略: {r['strategy']}")
    print(f"收益: {m.get('total_return_pct', 'N/A')}")
    print(f"夏普: {m.get('sharpe_ratio', 0):.3f}")
    print(f"最大回撤: {m.get('max_drawdown_pct', 'N/A')}")
    print(f"胜率: {m.get('win_rate', 0)*100:.1f}%")
    print(f"交易次数: {m.get('total_trades', 0)}")
    print(f"VaR(95%): {m.get('var_95_pct', 'N/A')}")
