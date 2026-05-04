"""
智能风控引擎 - 仓位管理 + 止损止盈 + 风险监控
"""
import json
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime, timedelta
import numpy as np


class RiskManager:
    """风控引擎"""

    def __init__(self, config_path: str = None):
        self.config = self._default_config()
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                self.config.update(json.load(f))

    def _default_config(self) -> Dict:
        return {
            'max_position_pct': 0.20,        # 单票最大仓位20%
            'max_sector_pct': 0.30,           # 单行业最大30%
            'max_total_position_pct': 0.80,   # 总仓位上限80%
            'stop_loss_pct': 0.08,            # 止损-8%
            'take_profit_pct': 0.15,          # 止盈+15%
            'max_daily_loss_pct': 0.03,       # 日最大亏损-3%
            'min_cash_reserve': 10000,        # 最低现金保留
            'max_leverage': 1.0,              # 不杠杆
            'max_trades_per_day': 10,         # 每日最多交易
            'min_confidence': 0.50,           # 最低置信度
            'blacklist': [],                  # 黑名单
            'trailing_stop_pct': 0.05,        # 移动止损5%
        }

    def check_trade(self, stock_code: str, price: float, quantity: int,
                    positions: List[Dict], account_balance: float,
                    prediction: Dict = None) -> Dict:
        """
        检查交易是否合规
        Returns: {'allowed': bool, 'reason': str, 'adjustments': dict}
        """
        result = {'allowed': True, 'reason': 'ok', 'adjustments': {}}

        # 1. 黑名单检查
        if stock_code in self.config['blacklist']:
            return {'allowed': False, 'reason': f'{stock_code} 在黑名单中', 'adjustments': {}}

        # 2. 置信度检查
        if prediction and prediction.get('confidence', 0) < self.config['min_confidence']:
            return {'allowed': False, 'reason': f"置信度 {prediction.get('confidence',0):.0%} 低于阈值 {self.config['min_confidence']:.0%}", 'adjustments': {}}

        total_cost = price * quantity
        portfolio_value = account_balance + sum(p.get('current_value', 0) for p in positions)

        # 3. 现金检查
        if total_cost > account_balance - self.config['min_cash_reserve']:
            max_qty = int((account_balance - self.config['min_cash_reserve']) / price)
            if max_qty <= 0:
                return {'allowed': False, 'reason': '现金不足', 'adjustments': {}}
            result['adjustments']['quantity'] = max_qty
            result['reason'] = f'现金不足，建议调整为{max_qty}股'

        # 4. 单票仓位检查
        new_position_value = total_cost + sum(
            p['current_value'] for p in positions if p['stock_code'] == stock_code
        )
        if new_position_value / portfolio_value > self.config['max_position_pct']:
            max_value = portfolio_value * self.config['max_position_pct']
            existing = sum(p['current_value'] for p in positions if p['stock_code'] == stock_code)
            max_new = max(0, max_value - existing)
            max_qty = int(max_new / price)
            if max_qty <= 0:
                return {'allowed': False, 'reason': f'单票仓位已达上限{self.config["max_position_pct"]:.0%}', 'adjustments': {}}
            if 'quantity' not in result['adjustments'] or max_qty < result['adjustments'].get('quantity', 999999):
                result['adjustments']['quantity'] = max_qty
                result['reason'] = f'单票仓位限制，建议调整为{max_qty}股'

        # 5. 总仓位检查
        current_position_pct = sum(p.get('current_value', 0) for p in positions) / portfolio_value
        new_position_pct = (total_cost + sum(p.get('current_value', 0) for p in positions)) / portfolio_value
        if new_position_pct > self.config['max_total_position_pct']:
            return {'allowed': False, 'reason': f'总仓位已达上限{self.config["max_total_position_pct"]:.0%}', 'adjustments': {}}

        return result

    def check_stop_loss(self, position: Dict, current_price: float) -> Dict:
        """检查止损止盈"""
        result = {'action': 'hold', 'reason': ''}
        if position.get('avg_cost', 0) <= 0:
            return result

        pnl_pct = (current_price - position['avg_cost']) / position['avg_cost']

        # 止损
        if pnl_pct <= -self.config['stop_loss_pct']:
            result['action'] = 'sell'
            result['reason'] = f'止损触发: {pnl_pct:.1%} ≤ {self.config["stop_loss_pct"]:.0%}'
            result['pnl_pct'] = pnl_pct

        # 止盈
        elif pnl_pct >= self.config['take_profit_pct']:
            result['action'] = 'sell'
            result['reason'] = f'止盈触发: {pnl_pct:.1%} ≥ {self.config["take_profit_pct"]:.0%}'
            result['pnl_pct'] = pnl_pct

        return result

    def get_position_sizing(self, confidence: float, market_regime: str = 'sideways') -> float:
        """凯利公式简化 - 计算仓位比例"""
        # 基础仓位比例
        base_pct = 0.5

        # 置信度调整
        confidence_factor = min(max(confidence, 0.3), 0.9)
        base_pct *= confidence_factor / 0.5  # 0.3~0.9 → 0.3~0.9

        # 市场状态调整
        regime_factors = {
            'bull': 1.2, 'sideways': 1.0,
            'bear': 0.6, 'volatile': 0.7
        }
        base_pct *= regime_factors.get(market_regime, 0.8)

        return min(max(base_pct, 0.1), 1.0)

    def daily_risk_check(self, positions: List[Dict], daily_pnl_pct: float) -> Dict:
        """每日风险检查"""
        result = {'status': 'normal', 'alerts': []}

        # 日亏损检查
        if daily_pnl_pct < -self.config['max_daily_loss_pct']:
            result['status'] = 'stop_trading'
            result['alerts'].append(f'日亏损{daily_pnl_pct:.1%}，触发日亏损上限')

        # 仓位集中度检查
        if positions:
            total_value = sum(p.get('current_value', 0) for p in positions)
            max_single = max(p.get('current_value', 0) / total_value for p in positions) if total_value > 0 else 0
            if max_single > self.config['max_position_pct']:
                result['alerts'].append(f'单票仓位{max_single:.1%}，建议减仓')

        return result


class AutoRetrain:
    """自动增量训练 - 收盘后更新模型"""

    def __init__(self):
        from src.predictor import StockPredictor
        self.predictor = StockPredictor()
        self.model_dir = Path(__file__).parent.parent / 'models'

    def incremental_train(self, symbol: str) -> Dict:
        """增量训练单个模型"""
        from pathlib import Path
        import time

        start = time.time()
        try:
            price_df = self.predictor.data_loader.load_price_data(symbol, days=365)
            price_df['symbol'] = symbol

            # Sequence Tower 增量训练
            self.predictor.sequence_tower.train(price_df, epochs=30)
            model_path = self.model_dir / f'{symbol.replace(".", "_")}_sequence.pth'
            self.predictor.sequence_tower.save(str(model_path))

            elapsed = time.time() - start
            return {'status': 'success', 'symbol': symbol, 'elapsed': f'{elapsed:.0f}s', 'model': str(model_path)}
        except Exception as e:
            return {'status': 'failed', 'symbol': symbol, 'error': str(e)[:80]}

    def batch_retrain(self, symbols: List[str] = None, max_stocks: int = 20) -> List[Dict]:
        """批量增量训练（收盘后执行）"""
        if symbols is None:
            import json
            with open(Path(__file__).parent.parent / 'stock_pool.json') as f:
                pool = json.load(f).get('watchlist', [])
            symbols = [s['symbol'] for s in pool[:max_stocks]]

        results = []
        for s in symbols:
            r = self.incremental_train(s)
            results.append(r)
            print(f"  {'✅' if r['status']=='success' else '❌'} {s}: {r.get('elapsed', r.get('error','unknown'))}")

        return results


if __name__ == '__main__':
    print("🛡️ 风控引擎测试")
    rm = RiskManager()
    result = rm.check_trade('301308.SZ', 358.19, 200, [], 100000, {'confidence': 0.58})
    print(f"  交易检查: {'✅ 允许' if result['allowed'] else '❌ 拒绝'}")
    print(f"  原因: {result['reason']}")

    print("\n🔄 增量训练测试")
    ar = AutoRetrain()
    r = ar.incremental_train('688449.SH')
    print(f"  {'✅' if r['status']=='success' else '❌'} {r['symbol']}: {r.get('elapsed','')}")
