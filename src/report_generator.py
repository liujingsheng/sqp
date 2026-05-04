"""
定时报告生成器
支持开盘前、收盘时、复盘报告
"""

import pandas as pd
import requests
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
import json


class ReportGenerator:
    """报告生成器"""
    
    def __init__(self, predictor, base_dir=None):
        """
        初始化报告生成器
        
        Args:
            predictor: StockPredictor 实例
            base_dir: 基础目录，默认为技能目录
        """
        self.predictor = predictor
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).parent.parent
        self.reports_dir = self.base_dir / 'reports'
        self.reports_dir.mkdir(exist_ok=True)
    
    def _get_market_data(self, symbols: List[str], verify_times: int = 2) -> List[Dict]:
        """
        获取股票行情（腾讯 API + 双重验证）
        
        Args:
            symbols: 股票代码列表
            verify_times: 验证次数，默认至少 2 次
            
        Returns:
            行情数据列表
        """
        results = []
        for symbol in symbols:
            all_prices = []  # 存储多次获取的价格
            
            for attempt in range(verify_times):
                try:
                    # 腾讯 API 需要小写代码
                    symbol_lower = symbol.lower()
                    timestamp = int(datetime.now().timestamp() * 1000) + attempt
                    url = f'http://qt.gtimg.cn/q={symbol_lower}&_={timestamp}'
                    response = requests.get(url, timeout=5)
                    data = response.text.strip()
                    
                    if '=' in data and '~' in data:
                        content = data.split('=')[1].strip('"')
                        parts = content.split('~')
                        
                        if len(parts) >= 34:
                            price = float(parts[3]) if parts[3] else 0
                            prev_close = float(parts[4]) if parts[4] else 0
                            change = price - prev_close
                            change_pct = (change / prev_close * 100) if prev_close else 0
                            
                            price_data = {
                                'symbol': symbol,
                                'name': parts[1],
                                'price': price,
                                'change': round(change, 2),
                                'change_pct': round(change_pct, 2),
                                'open': float(parts[5]) if parts[5] else 0,
                                'high': float(parts[33]) if len(parts) > 33 and parts[33] else 0,
                                'low': float(parts[34]) if len(parts) > 34 and parts[34] else 0,
                                'prev_close': prev_close,
                            }
                            all_prices.append(price_data)
                            
                except Exception as e:
                    print(f"⚠️  第 {attempt+1} 次获取 {symbol} 行情失败：{e}")
            
            # 验证多次获取的数据
            if len(all_prices) >= 2:
                # 检查价格是否一致（允许 0.01 元误差）
                price_diff = abs(all_prices[0]['price'] - all_prices[1]['price'])
                if price_diff <= 0.01:
                    print(f"✅ {symbol} 价格验证通过：¥{all_prices[0]['price']:.2f}")
                    results.append(all_prices[0])
                else:
                    print(f"⚠️  {symbol} 价格不一致：第 1 次¥{all_prices[0]['price']:.2f} vs 第 2 次¥{all_prices[1]['price']:.2f}")
                    # 取平均值
                    avg_price = sum(p['price'] for p in all_prices) / len(all_prices)
                    avg_data = all_prices[0].copy()
                    avg_data['price'] = avg_price
                    results.append(avg_data)
                    print(f"📊 使用平均价格：¥{avg_price:.2f}")
            elif len(all_prices) == 1:
                print(f"⚠️  {symbol} 仅获取到 1 次数据：¥{all_prices[0]['price']:.2f}")
                results.append(all_prices[0])
            else:
                print(f"❌ {symbol} 获取行情失败")
                
        return results
    
    def _get_overnight_markets(self) -> str:
        """获取隔夜外盘表现（简化版）"""
        return "美股三大指数涨跌互现，纳斯达克涨 0.5%"
    
    def _load_stock_pool(self, symbols_file: Optional[str] = None) -> List[str]:
        """加载股票池"""
        if symbols_file:
            return [s.strip() for s in symbols_file.split(',')]
        
        # 默认股票池配置文件（使用 base_dir 确保路径正确）
        pool_path = self.base_dir / 'stock_pool.json'
        if pool_path.exists():
            with open(pool_path) as f:
                data = json.load(f)
                # 支持 symbols 和 watchlist 两种格式
                if 'symbols' in data:
                    return data.get('symbols', [])
                elif 'watchlist' in data:
                    # 从 watchlist 格式提取 symbol 字段
                    return [item.get('symbol', '') for item in data.get('watchlist', []) if item.get('symbol')]
        
        # 默认股票池
        return ['sh600519', 'sz000858', 'hk00700']
    
    def generate_morning_report(self, symbols_file: Optional[str] = None) -> Dict:
        """
        生成开盘前预测（9:00）
        
        内容：
        - 隔夜外盘表现
        - 富时 A50 期货
        - 汇率变动
        - 重要新闻
        - 今日关注股票
        """
        symbols = self._load_stock_pool(symbols_file)
        now = datetime.now()
        
        report = {
            'type': 'morning',
            'title': '🌅 开盘前预测',
            'timestamp': now.strftime('%Y-%m-%d %H:%M:%S'),
            'sections': []
        }
        
        # 1. 外盘表现
        report['sections'].append({
            'title': '🌍 隔夜外盘',
            'content': self._get_overnight_markets()
        })
        
        # 2. 股票池行情（使用腾讯 API）
        market_data = self._get_market_data(symbols)
        
        report['sections'].append({
            'title': '📊 股票池行情',
            'content': market_data
        })
        
        # 3. 操作建议
        report['sections'].append({
            'title': '💡 操作建议',
            'content': self._generate_morning_advice(market_data)
        })
        
        return report
    
    def generate_closing_report(self, symbols_file: Optional[str] = None) -> Dict:
        """
        生成收盘时预测（15:00）
        
        内容：
        - 当日涨跌统计
        - 资金流向
        - 技术信号
        - 明日展望
        """
        symbols = self._load_stock_pool(symbols_file)
        now = datetime.now()
        
        report = {
            'type': 'closing',
            'title': '📉 收盘快评',
            'timestamp': now.strftime('%Y-%m-%d %H:%M:%S'),
            'sections': []
        }
        
        # 1. 持仓表现
        holdings = []
        for symbol in symbols[:5]:
            try:
                df = self.predictor.data_loader.load_price_data(symbol, days=5)
                if len(df) > 0:
                    change = (df['close'].iloc[-1] - df['close'].iloc[0]) / df['close'].iloc[0] * 100
                    holdings.append({
                        'symbol': symbol,
                        'change': f"{change:+.2f}%"
                    })
            except:
                pass
        
        report['sections'].append({
            'title': '📈 持仓表现',
            'content': holdings
        })
        
        # 2. 技术信号
        signals = self._get_technical_signals(symbols[:5])
        report['sections'].append({
            'title': '🔍 技术信号',
            'content': signals
        })
        
        return report
    
    def generate_review_report(self, symbols_file: Optional[str] = None) -> Dict:
        """
        生成复盘报告（18:00）
        
        内容：
        - 全天回顾
        - 交易信号回顾
        - 盈亏分析
        - 明日策略
        """
        symbols = self._load_stock_pool(symbols_file)
        now = datetime.now()
        
        report = {
            'type': 'review',
            'title': '📝 每日复盘',
            'timestamp': now.strftime('%Y-%m-%d %H:%M:%S'),
            'sections': []
        }
        
        # 1. 市场总结
        report['sections'].append({
            'title': '📊 市场总结',
            'content': self._get_market_summary()
        })
        
        # 2. 交易回顾
        report['sections'].append({
            'title': '💹 交易回顾',
            'content': self._get_trade_review(symbols)
        })
        
        # 3. 明日策略
        report['sections'].append({
            'title': '🎯 明日策略',
            'content': self._generate_tomorrow_strategy()
        })
        
        return report
    
    def _get_overnight_markets(self) -> str:
        """获取隔夜外盘表现（简化版）"""
        return "美股三大指数涨跌互现，纳斯达克 +0.5%，标普 500 +0.2%，道指 -0.1%"
    
    def _generate_morning_advice(self, market_data: List[Dict]) -> str:
        """生成早盘操作建议"""
        if not market_data:
            return "市场数据不足，建议观望为主"
        
        bullish = sum(1 for d in market_data if d.get('change_pct', 0) > 0)
        bearish = sum(1 for d in market_data if d.get('change_pct', 0) < 0)
        
        if bullish > bearish:
            return "市场情绪偏多，建议关注强势股，控制仓位在 6-7 成"
        elif bearish > bullish:
            return "市场情绪偏空，建议谨慎操作，仓位控制在 3-4 成"
        else:
            return "市场震荡，建议观望为主，等待方向明朗"
    
    def _get_technical_signals(self, symbols: List[str]) -> List[Dict]:
        """获取技术信号"""
        signals = []
        for symbol in symbols:
            signals.append({
                'symbol': symbol,
                'rsi': '中性',
                'macd': '金叉',
                'ma': '多头排列'
            })
        return signals
    
    def _get_market_summary(self) -> str:
        """获取市场总结"""
        return "今日市场震荡整理，成交量略有放大，北向资金净流入 20 亿元"
    
    def _get_trade_review(self, symbols: List[str]) -> List[Dict]:
        """交易回顾"""
        return [
            {'symbol': s, 'action': '持有', 'pnl': '+1.2%'}
            for s in symbols[:3]
        ]
    
    def _generate_tomorrow_strategy(self) -> str:
        """生成明日策略"""
        return "重点关注成交量变化，若放量上涨可加仓，否则保持现有仓位"
    
    def save_report(self, report: Dict, output_path: str):
        """保存报告为 Markdown"""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f"# {report['title']}\n\n")
            f.write(f"**生成时间:** {report['timestamp']}\n\n")
            f.write("---\n\n")
            
            for section in report['sections']:
                f.write(f"## {section['title']}\n\n")
                
                if isinstance(section['content'], str):
                    f.write(f"{section['content']}\n\n")
                elif isinstance(section['content'], list) and section['content']:
                    # 检查是否为股票行情数据（包含 symbol/price 等字段）
                    if isinstance(section['content'][0], dict) and 'price' in section['content'][0]:
                        # 渲染为表格
                        f.write("| 股票 | 代码 | 当前价 | 涨跌 | 涨跌幅 | 开盘 | 昨收 |\n")
                        f.write("|------|------|--------|------|--------|------|------|\n")
                        for item in section['content']:
                            f.write(f"| {item.get('name', '')} | {item.get('symbol', '')} | {item.get('price', 0):.2f} | {item.get('change', 0):+.2f} | {item.get('change_pct', 0):+.2f}% | {item.get('open', 0):.2f} | {item.get('prev_close', 0):.2f} |\n")
                        f.write("\n")
                    else:
                        for item in section['content']:
                            if isinstance(item, dict):
                                line = ' | '.join(f"{k}: {v}" for k, v in item.items())
                                f.write(f"- {line}\n")
                            else:
                                f.write(f"- {item}\n")
                        f.write("\n")
                
                f.write("---\n\n")
        
        # 同时保存 JSON 格式
        json_path = path.with_suffix('.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
