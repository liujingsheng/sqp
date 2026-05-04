"""
历史回测 - 验证预测准确率
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader
from predictor import StockPredictor


class Backtester:
    """历史回测器"""
    
    def __init__(self, symbol: str, lookback_days: int = 30):
        self.symbol = symbol
        self.lookback_days = lookback_days
        self.predictor = StockPredictor()
        self.loader = DataLoader(source='akshare')
        
    def get_historical_data(self, end_date: datetime, days: int) -> pd.DataFrame:
        """获取截止到某日的历史数据"""
        # 获取更长的数据然后切片
        df = self.loader.load_price_data(self.symbol, days=days + self.lookback_days + 10)
        
        if end_date:
            df = df[df['date'] <= end_date]
        
        return df.tail(days).reset_index(drop=True)
    
    def run_backtest(self, forecast_horizon: int = 5) -> Dict:
        """
        运行历史回测 - 使用真实预测模型
        
        Args:
            forecast_horizon: 预测天数（默认 5 天）
            
        Returns:
            回测结果字典
        """
        print(f"开始回测 {self.symbol}...")
        print(f"回测周期：过去 {self.lookback_days} 个交易日")
        print(f"预测 horizon: {forecast_horizon} 天\n")
        
        # 获取历史数据
        full_df = self.loader.load_price_data(self.symbol, days=self.lookback_days + forecast_horizon + 60)
        
        if len(full_df) < self.lookback_days:
            print(f"数据不足：只有 {len(full_df)} 条")
            return None
        
        results = []
        correct_direction = 0
        total_predictions = 0
        
        # 对每个历史日期进行"当时"的预测
        for i in range(0, len(full_df) - forecast_horizon - self.lookback_days, 3):  # 每 3 天预测一次，减少计算
            # 历史数据（模拟"当时"能看到的）
            historical_df = full_df.iloc[:i + self.lookback_days].copy()
            
            if len(historical_df) < 60:  # 需要足够数据
                continue
            
            # 实际后续走势
            actual_future = full_df.iloc[i + self.lookback_days:i + self.lookback_days + forecast_horizon]
            
            # 获取"当时"的当前价
            current_price = historical_df['close'].iloc[-1]
            current_date = historical_df['date'].iloc[-1]
            
            if len(actual_future) < forecast_horizon - 1:
                continue
            
            try:
                # 使用真实预测模型
                # 使用截至当前的历史数据进行预测
                prediction = self.predictor.predict(self.symbol, days=forecast_horizon, df=historical_df)
                
                predicted_prices = prediction.predicted_prices
                predicted_direction = 1 if predicted_prices[-1] > current_price else -1
                predicted_return = (predicted_prices[-1] - current_price) / current_price
                
                # 计算实际收益
                actual_return_total = (actual_future['close'].iloc[-1] / actual_future['close'].iloc[0]) - 1
                actual_up = actual_return_total > 0
                actual_direction = 1 if actual_up else -1
                
                # 记录结果
                results.append({
                    'date': current_date,
                    'current_price': current_price,
                    'predicted_prices': predicted_prices,
                    'actual_prices': actual_future['close'].values,
                    'predicted_return': predicted_return,
                    'actual_return': actual_return_total,
                    'predicted_direction': predicted_direction,
                    'actual_direction': actual_direction,
                    'confidence': prediction.confidence
                })
                
                total_predictions += 1
                if predicted_direction == actual_direction:
                    correct_direction += 1
                
                if total_predictions % 5 == 0:
                    print(f"  已回测 {total_predictions} 个交易日 (准确率：{correct_direction/total_predictions:.1%})...")
                    
            except Exception as e:
                print(f"  跳过 {current_date}: {e}")
                continue
        
        # 计算统计指标
        if total_predictions == 0:
            print("回测失败：无有效预测")
            return None
        
        accuracy = correct_direction / total_predictions
        
        # 平均收益
        avg_predicted_return = np.mean([r['predicted_return'] for r in results])
        avg_actual_return = np.mean([r['actual_return'] for r in results])
        
        # 收益相关性
        if len(results) > 2:
            corr = np.corrcoef([r['predicted_return'] for r in results], 
                              [r['actual_return'] for r in results])[0, 1]
        else:
            corr = 0
        
        # 按置信度分组统计
        high_conf = [r for r in results if r['confidence'] > 0.7]
        low_conf = [r for r in results if r['confidence'] <= 0.7]
        
        high_conf_acc = sum(1 for r in high_conf if r['predicted_direction'] == r['actual_direction']) / len(high_conf) if high_conf else 0
        low_conf_acc = sum(1 for r in low_conf if r['predicted_direction'] == r['actual_direction']) / len(low_conf) if low_conf else 0
        
        # 计算模拟累计收益 (假设每次投入相同金额)
        cumulative_return = 1.0
        for r in results:
            cumulative_return *= (1 + r['actual_return'])
        cumulative_return -= 1
        
        # 计算 Sharpe 比率
        actual_returns = [r['actual_return'] for r in results]
        if len(actual_returns) > 2:
            avg_return = np.mean(actual_returns)
            std_return = np.std(actual_returns)
            risk_free_rate = 0.02 / 252  # 年化 2% 无风险利率，转换为日利率
            if std_return > 0:
                sharpe_ratio = (avg_return - risk_free_rate) / std_return * np.sqrt(252)  # 年化 Sharpe
            else:
                sharpe_ratio = 0
        else:
            sharpe_ratio = 0
        
        # 最大回撤计算
        cumulative_returns = []
        cum = 1.0
        for r in results:
            cum *= (1 + r['actual_return'])
            cumulative_returns.append(cum)
        
        peak = cumulative_returns[0]
        max_drawdown = 0
        for cum_ret in cumulative_returns:
            if cum_ret > peak:
                peak = cum_ret
            drawdown = (peak - cum_ret) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        report = {
            'symbol': self.symbol,
            'total_predictions': total_predictions,
            'direction_accuracy': accuracy,
            'avg_predicted_return': avg_predicted_return,
            'avg_actual_return': avg_actual_return,
            'correlation': corr,
            'cumulative_return': cumulative_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'high_confidence_accuracy': high_conf_acc,
            'low_confidence_accuracy': low_conf_acc,
            'high_conf_count': len(high_conf),
            'low_conf_count': len(low_conf),
            'results': results
        }
        
        return report
    
    def print_report(self, report: Dict):
        """打印详细回测报告（增强版）"""
        if not report:
            print("回测失败")
            return
        
        print("\n" + "=" * 70)
        print(f"📊 回测报告 - {report['symbol']}")
        print("=" * 70)
        print(f"回测交易日数：    {report['total_predictions']}")
        print(f"方向预测准确率：  {report['direction_accuracy']:.1%} {'✅' if report['direction_accuracy'] > 0.5 else '⚠️'}")
        print(f"收益相关性：      {report['correlation']:.3f}")
        print()
        print(f"平均预测收益：    {report['avg_predicted_return']:.2%}")
        print(f"平均实际收益：    {report['avg_actual_return']:.2%}")
        print(f"累计模拟收益：    {report['cumulative_return']:.2%}")
        print()
        print("📊 风险指标:")
        sharpe = report.get('sharpe_ratio', 0)
        sharpe_emoji = '🔥' if sharpe > 1.5 else '✅' if sharpe > 1.0 else '⚠️' if sharpe > 0 else '❌'
        print(f"  Sharpe 比率：     {sharpe:.2f} {sharpe_emoji} (>1.5 优秀，>1.0 良好)")
        print(f"  最大回撤：      {report.get('max_drawdown', 0):.1%} {'✅' if report.get('max_drawdown', 1) < 0.15 else '⚠️'}")
        print()
        print("📈 置信度分析:")
        print(f"  高置信度 (>70%) 准确率：{report['high_confidence_accuracy']:.1%} ({report['high_conf_count']}次)")
        print(f"  低置信度 (≤70%) 准确率：{report['low_confidence_accuracy']:.1%} ({report['low_conf_count']}次)")
        
        # 置信度价值分析
        if report['high_conf_count'] > 0 and report['low_conf_count'] > 0:
            conf_improvement = report['high_confidence_accuracy'] - report['low_confidence_accuracy']
            if conf_improvement > 0.05:
                print(f"  置信度提升：    +{conf_improvement:.1%} ✅ (高置信度更有价值)")
            elif conf_improvement > 0:
                print(f"  置信度提升：    +{conf_improvement:.1%} ⚠️ (提升有限)")
            else:
                print(f"  置信度提升：    {conf_improvement:.1%} ❌ (需优化置信度计算)")
        
        print("=" * 70)
        
        # 最佳/最差预测
        if report['results']:
            best = max(report['results'], key=lambda x: x['actual_return'])
            worst = min(report['results'], key=lambda x: x['actual_return'])
            print(f"\n🏆 最佳预测：{best['date']} 实际收益 {best['actual_return']:.2%}")
            print(f"📉 最差预测：{worst['date']} 实际收益 {worst['actual_return']:.2%}")
        print("=" * 70)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='股票预测历史回测')
    parser.add_argument('--symbol', type=str, default='600519.SH', help='股票代码')
    parser.add_argument('--days', type=int, default=30, help='回测天数')
    parser.add_argument('--horizon', type=int, default=5, help='预测天数')
    
    args = parser.parse_args()
    
    backtester = Backtester(args.symbol, args.days)
    report = backtester.run_backtest(args.horizon)
    backtester.print_report(report)


if __name__ == '__main__':
    main()
