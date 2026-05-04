"""
全球市场数据模块 - 美股、大宗商品、加密货币、汇率、财报解读
"""

import requests
import akshare as ak
import yfinance as yf
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import json
import time


class GlobalMarketData:
    """全球市场数据获取"""
    
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
    
    def get_us_indices(self) -> Dict:
        """
        获取美股三大指数
        
        Returns:
            {
                'dow': {'name': '道琼斯', 'close': xxx, 'change': xxx, 'change_pct': xxx},
                'nasdaq': {'name': '纳斯达克', ...},
                'sp500': {'name': '标普 500', ...}
            }
        """
        indices = {
            'dow': {'symbol': 'DJI', 'name': '道琼斯'},
            'nasdaq': {'symbol': 'IXIC', 'name': '纳斯达克'},
            'sp500': {'symbol': 'SPX', 'name': '标普 500'}
        }
        
        result = {}
        
        for key, info in indices.items():
            try:
                ticker = yf.Ticker(f"^{info['symbol']}")
                hist = ticker.history(period='2d')
                
                if len(hist) >= 2:
                    close = hist['Close'].iloc[-1]
                    prev_close = hist['Close'].iloc[-2]
                    change = close - prev_close
                    change_pct = (change / prev_close) * 100
                    
                    result[key] = {
                        'name': info['name'],
                        'symbol': info['symbol'],
                        'close': float(close),
                        'change': float(change),
                        'change_pct': float(change_pct),
                        'update_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                else:
                    result[key] = {
                        'name': info['name'],
                        'symbol': info['symbol'],
                        'close': 0,
                        'change': 0,
                        'change_pct': 0,
                        'update_time': 'N/A'
                    }
            except Exception as e:
                print(f"获取 {info['name']} 失败：{e}")
                result[key] = {
                    'name': info['name'],
                    'symbol': info['symbol'],
                    'close': 0,
                    'change': 0,
                    'change_pct': 0,
                    'update_time': 'Error'
                }
        
        return result
    
    def get_us_tech_stocks(self) -> List[Dict]:
        """
        获取热门科技股表现
        
        Returns:
            科技股列表：AAPL, MSFT, GOOGL, AMZN, META, NVDA, TSLA 等
        """
        tech_stocks = [
            {'symbol': 'AAPL', 'name': '苹果'},
            {'symbol': 'MSFT', 'name': '微软'},
            {'symbol': 'GOOGL', 'name': '谷歌'},
            {'symbol': 'AMZN', 'name': '亚马逊'},
            {'symbol': 'META', 'name': 'Meta'},
            {'symbol': 'NVDA', 'name': '英伟达'},
            {'symbol': 'TSLA', 'name': '特斯拉'},
            {'symbol': 'AMD', 'name': 'AMD'},
            {'symbol': 'INTC', 'name': '英特尔'},
            {'symbol': 'NFLX', 'name': '奈飞'}
        ]
        
        result = []
        
        for stock in tech_stocks:
            try:
                ticker = yf.Ticker(stock['symbol'])
                hist = ticker.history(period='2d')
                
                if len(hist) >= 2:
                    close = hist['Close'].iloc[-1]
                    prev_close = hist['Close'].iloc[-2]
                    change = close - prev_close
                    change_pct = (change / prev_close) * 100
                    
                    result.append({
                        'symbol': stock['symbol'],
                        'name': stock['name'],
                        'close': float(close),
                        'change': float(change),
                        'change_pct': float(change_pct)
                    })
                time.sleep(0.2)  # 避免请求过快
            except Exception as e:
                print(f"获取 {stock['symbol']} 失败：{e}")
        
        return result
    
    def get_china_concept_stocks(self) -> List[Dict]:
        """
        获取中概股表现
        
        Returns:
            中概股列表：BABA, JD, PDD, NIO, XPEV, LI 等
        """
        concept_stocks = [
            {'symbol': 'BABA', 'name': '阿里巴巴'},
            {'symbol': 'JD', 'name': '京东'},
            {'symbol': 'PDD', 'name': '拼多多'},
            {'symbol': 'NIO', 'name': '蔚来'},
            {'symbol': 'XPEV', 'name': '小鹏汽车'},
            {'symbol': 'LI', 'name': '理想汽车'},
            {'symbol': 'BIDU', 'name': '百度'},
            {'symbol': 'TME', 'name': '腾讯音乐'},
            {'symbol': 'BILI', 'name': '哔哩哔哩'},
            {'symbol': 'KWEB', 'name': '中概互联 ETF'}
        ]
        
        result = []
        
        for stock in concept_stocks:
            try:
                ticker = yf.Ticker(stock['symbol'])
                hist = ticker.history(period='2d')
                
                if len(hist) >= 2:
                    close = hist['Close'].iloc[-1]
                    prev_close = hist['Close'].iloc[-2]
                    change = close - prev_close
                    change_pct = (change / prev_close) * 100
                    
                    result.append({
                        'symbol': stock['symbol'],
                        'name': stock['name'],
                        'close': float(close),
                        'change': float(change),
                        'change_pct': float(change_pct)
                    })
                time.sleep(0.2)
            except Exception as e:
                print(f"获取 {stock['symbol']} 失败：{e}")
        
        return result
    
    def get_commodities(self) -> Dict:
        """
        获取大宗商品价格
        
        Returns:
            {
                'gold': {...},
                'crude': {...},
                'copper': {...},
                ...
            }
        """
        commodities = {
            'gold': {'symbol': 'GC=F', 'name': '黄金'},
            'silver': {'symbol': 'SI=F', 'name': '白银'},
            'crude': {'symbol': 'CL=F', 'name': 'WTI 原油'},
            'brent': {'symbol': 'BZ=F', 'name': '布伦特原油'},
            'copper': {'symbol': 'HG=F', 'name': '铜'},
            'natural_gas': {'symbol': 'NG=F', 'name': '天然气'}
        }
        
        result = {}
        
        for key, info in commodities.items():
            try:
                ticker = yf.Ticker(info['symbol'])
                hist = ticker.history(period='2d')
                
                if len(hist) >= 2:
                    close = hist['Close'].iloc[-1]
                    prev_close = hist['Close'].iloc[-2]
                    change = close - prev_close
                    change_pct = (change / prev_close) * 100
                    
                    result[key] = {
                        'name': info['name'],
                        'symbol': info['symbol'],
                        'close': float(close),
                        'change': float(change),
                        'change_pct': float(change_pct)
                    }
                time.sleep(0.2)
            except Exception as e:
                print(f"获取 {info['name']} 失败：{e}")
                result[key] = {
                    'name': info['name'],
                    'close': 0,
                    'change': 0,
                    'change_pct': 0
                }
        
        return result
    
    def get_crypto(self) -> List[Dict]:
        """
        获取加密货币价格
        
        Returns:
            加密货币列表：BTC, ETH 等
        """
        cryptos = [
            {'symbol': 'BTC-USD', 'name': '比特币'},
            {'symbol': 'ETH-USD', 'name': '以太坊'},
            {'symbol': 'BNB-USD', 'name': '币安币'},
            {'symbol': 'XRP-USD', 'name': '瑞波币'},
            {'symbol': 'SOL-USD', 'name': 'Solana'}
        ]
        
        result = []
        
        for crypto in cryptos:
            try:
                ticker = yf.Ticker(crypto['symbol'])
                hist = ticker.history(period='2d')
                
                if len(hist) >= 2:
                    close = hist['Close'].iloc[-1]
                    prev_close = hist['Close'].iloc[-2]
                    change = close - prev_close
                    change_pct = (change / prev_close) * 100
                    
                    result.append({
                        'symbol': crypto['symbol'].replace('-USD', ''),
                        'name': crypto['name'],
                        'close': float(close),
                        'change': float(change),
                        'change_pct': float(change_pct)
                    })
                time.sleep(0.2)
            except Exception as e:
                print(f"获取 {crypto['name']} 失败：{e}")
        
        return result
    
    def get_exchange_rates(self) -> Dict:
        """
        获取汇率数据
        
        Returns:
            {
                'usd_cny': {...},
                'eur_cny': {...},
                ...
            }
        """
        try:
            # 使用 akshare 获取汇率
            rates = {}
            
            # 美元在岸人民币
            usdcny = ak.currency_boc_sina(symbol="美元", start="20240101", end=datetime.now().strftime("%Y%m%d"))
            if len(usdcny) > 0:
                latest = usdcny.iloc[-1]
                prev = usdcny.iloc[-2] if len(usdcny) >= 2 else latest
                rates['usd_cny'] = {
                    'name': '美元/人民币',
                    'rate': float(latest['中间价']),
                    'change': float(latest['中间价'] - prev['中间价']),
                    'change_pct': float((latest['中间价'] - prev['中间价']) / prev['中间价'] * 100)
                }
            
            # 欧元在岸人民币
            eurcny = ak.currency_boc_sina(symbol="欧元", start="20240101", end=datetime.now().strftime("%Y%m%d"))
            if len(eurcny) > 0:
                latest = eurcny.iloc[-1]
                prev = eurcny.iloc[-2] if len(eurcny) >= 2 else latest
                rates['eur_cny'] = {
                    'name': '欧元/人民币',
                    'rate': float(latest['中间价']),
                    'change': float(latest['中间价'] - prev['中间价']),
                    'change_pct': float((latest['中间价'] - prev['中间价']) / prev['中间价'] * 100)
                }
            
            # 港元在岸人民币
            hkd = ak.currency_boc_sina(symbol="港元", start="20240101", end=datetime.now().strftime("%Y%m%d"))
            if len(hkd) > 0:
                latest = hkd.iloc[-1]
                prev = hkd.iloc[-2] if len(hkd) >= 2 else latest
                rates['hkd_cny'] = {
                    'name': '港元/人民币',
                    'rate': float(latest['中间价']),
                    'change': float(latest['中间价'] - prev['中间价']),
                    'change_pct': float((latest['中间价'] - prev['中间价']) / prev['中间价'] * 100)
                }
            
            return rates
        except Exception as e:
            print(f"获取汇率失败：{e}")
            return {}
    
    def get_all_market_data(self) -> Dict:
        """
        获取所有全球市场数据
        
        Returns:
            包含美股、中概股、大宗商品、加密货币、汇率的完整数据
        """
        print("🌍 获取全球市场数据...")
        
        result = {
            'update_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'us_indices': self.get_us_indices(),
            'us_tech_stocks': self.get_us_tech_stocks(),
            'china_concept_stocks': self.get_china_concept_stocks(),
            'commodities': self.get_commodities(),
            'crypto': self.get_crypto(),
            'exchange_rates': self.get_exchange_rates()
        }
        
        return result


class EarningsAnalyzer:
    """财报解读模块"""
    
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
    
    def get_earnings_calendar(self, symbol: str = "", days: int = 7) -> List[Dict]:
        """
        获取财报日历
        
        Args:
            symbol: 股票代码（可选，为空则获取所有）
            days: 未来多少天
            
        Returns:
            财报发布日历
        """
        try:
            # 使用 akshare 获取财报日历
            current_date = datetime.now()
            end_date = current_date + timedelta(days=days)
            
            # 获取 A 股财报
            earnings = ak.report_disclosure_em(symbol=symbol if symbol else "全部")
            
            result = []
            for _, row in earnings.iterrows():
                pub_date = row.get('披露日期', '')
                if pub_date:
                    result.append({
                        'symbol': row.get('股票代码', ''),
                        'name': row.get('股票简称', ''),
                        'report_type': row.get('报告类型', ''),
                        'disclosure_date': str(pub_date),
                        'market': 'A 股'
                    })
            
            return result[:20]  # 限制返回数量
        except Exception as e:
            print(f"获取财报日历失败：{e}")
            return []
    
    def analyze_earnings(self, symbol: str) -> Dict:
        """
        分析个股财报
        
        Args:
            symbol: 股票代码
            
        Returns:
            财报分析结果
        """
        try:
            # 获取财务指标
            financial_data = ak.financial_analysis_abstract(symbol=symbol)
            
            if len(financial_data) == 0:
                return {'error': '未找到财报数据'}
            
            latest = financial_data.iloc[0]
            
            # 计算关键指标
            result = {
                'symbol': symbol,
                'report_date': latest.get('报告期', ''),
                'metrics': {
                    'eps': float(latest.get('基本每股收益', 0)),
                    'roe': float(latest.get('净资产收益率', 0)) * 100,
                    'revenue_growth': float(latest.get('营业总收入同比增长', 0)) * 100,
                    'profit_growth': float(latest.get('归属净利润同比增长', 0)) * 100,
                    'gross_margin': float(latest.get('销售毛利率', 0)) * 100,
                    'debt_ratio': float(latest.get('资产负债率', 0)) * 100
                },
                'summary': self._generate_summary(latest)
            }
            
            return result
        except Exception as e:
            print(f"分析财报失败：{e}")
            return {'error': str(e)}
    
    def _generate_summary(self, data) -> str:
        """生成财报摘要"""
        try:
            revenue_growth = float(data.get('营业总收入同比增长', 0)) * 100
            profit_growth = float(data.get('归属净利润同比增长', 0)) * 100
            roe = float(data.get('净资产收益率', 0)) * 100
            
            summary = []
            
            if revenue_growth > 20:
                summary.append("营收高速增长")
            elif revenue_growth > 10:
                summary.append("营收稳健增长")
            elif revenue_growth > 0:
                summary.append("营收小幅增长")
            else:
                summary.append("营收下滑")
            
            if profit_growth > 30:
                summary.append("利润爆发式增长")
            elif profit_growth > 20:
                summary.append("利润快速增长")
            elif profit_growth > 0:
                summary.append("利润增长")
            else:
                summary.append("利润下滑")
            
            if roe > 20:
                summary.append("ROE 优秀")
            elif roe > 10:
                summary.append("ROE 良好")
            else:
                summary.append("ROE 一般")
            
            return " | ".join(summary)
        except:
            return "财报数据异常"


class ChinaFinanceNews:
    """中国财经新闻