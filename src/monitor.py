#!/usr/bin/env python3
"""
生产环境监控脚本
功能：系统健康检查、告警推送、日志监控
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class ProductionMonitor:
    """生产环境监控器"""
    
    def __init__(self, base_dir=None):
        self.base_dir = base_dir or Path(__file__).parent.parent
        self.config_file = self.base_dir / 'production_config.json'
        self.health_file = self.base_dir / 'system_health.json'
        self.alert_log = self.base_dir / 'logs' / 'alerts.log'
        
    def check_system_health(self):
        """系统健康检查"""
        health = {
            'timestamp': datetime.now().isoformat(),
            'status': 'healthy',
            'checks': {}
        }
        
        # 检查 1: 数据目录
        data_dir = self.base_dir / 'data'
        health['checks']['data_dir'] = {
            'exists': data_dir.exists(),
            'status': 'ok' if data_dir.exists() else 'error'
        }
        
        # 检查 2: 模型文件
        models_dir = self.base_dir / 'models'
        model_count = len(list(models_dir.glob('*.pth'))) if models_dir.exists() else 0
        health['checks']['models'] = {
            'count': model_count,
            'status': 'ok' if model_count > 5 else 'warning'
        }
        
        # 检查 3: 日志目录
        logs_dir = self.base_dir / 'logs'
        health['checks']['logs'] = {
            'exists': logs_dir.exists(),
            'status': 'ok' if logs_dir.exists() else 'error'
        }
        
        # 检查 4: 配置文件
        health['checks']['config'] = {
            'exists': self.config_file.exists(),
            'status': 'ok' if self.config_file.exists() else 'error'
        }
        
        # 检查 5: 股票池
        stock_pool = self.base_dir / 'stock_pool.json'
        if stock_pool.exists():
            with open(stock_pool, 'r') as f:
                pool = json.load(f)
            stock_count = len(pool.get('watchlist', []))
            health['checks']['stock_pool'] = {
                'count': stock_count,
                'status': 'ok' if stock_count > 50 else 'warning'
            }
        
        # 总体状态
        errors = sum(1 for c in health['checks'].values() if c['status'] == 'error')
        warnings_count = sum(1 for c in health['checks'].values() if c['status'] == 'warning')
        
        if errors > 0:
            health['status'] = 'critical'
        elif warnings_count > 0:
            health['status'] = 'warning'
        
        # 保存健康状态
        with open(self.health_file, 'w', encoding='utf-8') as f:
            json.dump(health, f, ensure_ascii=False, indent=2)
        
        return health
    
    def check_prediction_accuracy(self):
        """检查预测准确率"""
        tracking_file = self.base_dir / 'accuracy_tracking.json'
        
        if not tracking_file.exists():
            return {'status': 'no_data', 'accuracy': None}
        
        with open(tracking_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        predictions = data.get('predictions', [])
        if not predictions:
            return {'status': 'no_data', 'accuracy': None}
        
        correct = sum(1 for p in predictions if p.get('correct', False))
        accuracy = correct / len(predictions) if predictions else 0
        
        return {
            'status': 'ok',
            'total_predictions': len(predictions),
            'correct_predictions': correct,
            'accuracy': accuracy
        }
    
    def send_alert(self, level, message):
        """发送告警"""
        alert = {
            'timestamp': datetime.now().isoformat(),
            'level': level,
            'message': message
        }
        
        # 记录告警日志
        self.alert_log.parent.mkdir(exist_ok=True)
        with open(self.alert_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(alert, ensure_ascii=False) + '\n')
        
        # TODO: 集成微信推送
        print(f"🚨 [{level.upper()}] {message}")
        
        return alert
    
    def run_health_check(self):
        """运行完整健康检查"""
        print("="*60)
        print("🏥 系统健康检查")
        print("="*60)
        
        # 系统健康
        health = self.check_system_health()
        print(f"系统状态：{health['status'].upper()}")
        for check_name, check_data in health['checks'].items():
            status_icon = '✅' if check_data['status'] == 'ok' else '⚠️' if check_data['status'] == 'warning' else '❌'
            print(f"  {status_icon} {check_name}: {check_data['status']}")
        
        # 准确率检查
        accuracy = self.check_prediction_accuracy()
        if accuracy['status'] == 'ok':
            print(f"预测准确率：{accuracy['accuracy']:.1%} ({accuracy['correct_predictions']}/{accuracy['total_predictions']})")
            
            # 准确率低告警
            if accuracy['accuracy'] < 0.55:
                self.send_alert('warning', f'预测准确率低于阈值：{accuracy["accuracy"]:.1%}')
        else:
            print(f"预测准确率：无数据")
        
        print(f"\n健康报告已保存：{self.health_file}")
        
        return health


if __name__ == '__main__':
    monitor = ProductionMonitor()
    monitor.run_health_check()
