"""
通知系统 - 微信推送、告警通知
"""

from datetime import datetime
import json

class Notifier:
    """通知管理器"""
    
    def __init__(self):
        self.notifications = []
        self.max_notifications = 100
    
    def send(self, title, message, level='INFO'):
        """发送通知"""
        notification = {
            'id': len(self.notifications) + 1,
            'title': title,
            'message': message,
            'level': level,
            'timestamp': datetime.now().isoformat()
        }
        
        self.notifications.append(notification)
        if len(self.notifications) > self.max_notifications:
            self.notifications.pop(0)
        
        print(f"[通知] [{level}] {title}: {message}")
        return notification
    
    def send_trade_signal(self, symbol, signal, confidence, price):
        """发送交易信号通知"""
        signal_text = {'BUY': '🟢 买入', 'SELL': '🔴 卖出', 'HOLD': '⚪ 持有'}
        return self.send(
            title=f"📊 交易信号 - {symbol}",
            message=f"信号: {signal_text.get(signal, signal)}\n"
                   f"置信度: {confidence:.1f}%\n"
                   f"当前价: ¥{price:.2f}",
            level='HIGH' if signal != 'HOLD' else 'INFO'
        )
    
    def send_daily_report(self, predictions_summary, portfolio_summary):
        """发送每日报告"""
        return self.send(
            title="📈 每日交易报告",
            message=f"今日预测: {predictions_summary.get('count', 0)} 只\n"
                   f"持仓数: {portfolio_summary.get('positions', 0)}\n"
                   f"总收益: {portfolio_summary.get('total_pnl', 0):+.2f}",
            level='INFO'
        )
    
    def send_alert(self, message, level='WARNING'):
        """发送告警"""
        return self.send(
            title="⚠️ 系统告警",
            message=message,
            level=level
        )
    
    def get_history(self, limit=50):
        """获取通知历史"""
        return list(reversed(self.notifications[-limit:]))

# 全局通知器实例
notifier = Notifier()
