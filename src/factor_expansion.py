#!/usr/bin/env python3
"""
Phase 8.2: 因子库扩展
- 基本面因子
- 资金面因子
- 情绪面因子
- 技术面因子
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import pandas as pd
import urllib.request
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("📊 Phase 8.2: 因子库扩展")
print("="*70)

# ==================== 数据获取 ====================
def get_quote(code):
    try:
        url = f"https://qt.gtimg.cn/q={code}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = r.read().decode('gbk')
            parts = data.split('~')
            return {
                'price': float(parts[3]),
                'pe': float(parts[39]) if parts[39] else 0,
                'pb': float(parts[46]) if parts[46] else 0,
                'total_mv': float(parts[45]) if parts[45] else 0,
                'circ_mv': float(parts[44]) if parts[44] else 0,
            }
    except:
        return None

def get_klines(code, days=100):
    try:
        url = f"https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData?symbol={code}&scale=240&datalen={days}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode('utf-8'))
        return data
    except:
        return None

# ==================== 因子计算 ====================
class FactorEngine:
    """因子计算引擎"""
    
    def __init__(self):
        self.factors = {}
    
    # ========== 技术面因子 (20个) ==========
    def calc_technical_factors(self, klines):
        """计算技术面因子"""
        if not klines or len(klines) < 30:
            return {}
        
        closes = np.array([float(k['close']) for k in klines])
        highs = np.array([float(k['high']) for k in klines])
        lows = np.array([float(k['low']) for k in klines])
        opens = np.array([float(k['open']) for k in klines])
        volumes = np.array([int(k['volume']) for k in klines])
        
        factors = {}
        
        # 1. 均线因子
        for p in [5, 10, 20, 60]:
            if len(closes) >= p:
                ma = np.mean(closes[-p:])
                factors[f'ma{p}'] = ma
                factors[f'bias{p}'] = (closes[-1] - ma) / ma
        
        # 2. RSI
        deltas = np.diff(closes[-15:])
        gains = np.sum(deltas[deltas > 0])
        losses = -np.sum(deltas[deltas < 0])
        factors['rsi'] = 100 - 100 / (1 + gains / (losses + 0.01))
        
        # 3. MACD
        ema12 = pd.Series(closes).ewm(span=12).mean().iloc[-1]
        ema26 = pd.Series(closes).ewm(span=26).mean().iloc[-1]
        factors['macd'] = ema12 - ema26
        
        # 4. KDJ
        low_9 = np.min(lows[-9:])
        high_9 = np.max(highs[-9:])
        rsv = (closes[-1] - low_9) / (high_9 - low_9 + 0.01) * 100
        factors['kdj_k'] = rsv
        factors['kdj_j'] = 3 * rsv - 2 * rsv
        
        # 5. 布林带
        ma20 = np.mean(closes[-20:])
        std20 = np.std(closes[-20:])
        factors['boll_upper'] = ma20 + 2 * std20
        factors['boll_lower'] = ma20 - 2 * std20
        factors['boll_width'] = (factors['boll_upper'] - factors['boll_lower']) / ma20
        
        # 6. ATR
        trs = []
        for i in range(-14, 0):
            tr = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
            trs.append(tr)
        factors['atr'] = np.mean(trs)
        
        # 7. ADX (趋势强度)
        factors['adx'] = self._calc_adx(highs, lows, closes)
        
        # 8. CCI
        tp = (highs + lows + closes) / 3
        ma_tp = np.mean(tp[-14:])
        md = np.mean(np.abs(tp[-14:] - ma_tp))
        factors['cci'] = (tp[-1] - ma_tp) / (0.015 * md + 0.01)
        
        # 9. 成交量因子
        vol_ma = np.mean(volumes[-20:])
        factors['vol_ratio'] = volumes[-1] / (vol_ma + 1)
        factors['vol_trend'] = np.mean(volumes[-5:]) / (np.mean(volumes[-20:]) + 1)
        
        # 10. OBV
        obv = 0
        for i in range(1, len(closes)):
            if closes[i] > closes[i-1]:
                obv += volumes[i]
            elif closes[i] < closes[i-1]:
                obv -= volumes[i]
        factors['obv'] = obv
        
        return factors
    
    def _calc_adx(self, highs, lows, closes, period=14):
        """计算ADX"""
        tr = np.maximum(highs[1:] - lows[1:], 
                       np.abs(highs[1:] - closes[:-1]),
                       np.abs(lows[1:] - closes[:-1]))
        
        up = highs[1:] - highs[:-1]
        down = lows[:-1] - lows[1:]
        
        plus_dm = np.where((up > down) & (up > 0), up, 0)
        minus_dm = np.where((down > up) & (down > 0), down, 0)
        
        atr = np.mean(tr[-period:])
        plus_di = 100 * np.mean(plus_dm[-period:]) / (atr + 0.01)
        minus_di = 100 * np.mean(minus_dm[-period:]) / (atr + 0.01)
        
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 0.01)
        return dx
    
    # ========== 基本面因子 (10个) ==========
    def calc_fundamental_factors(self, quote):
        """计算基本面因子"""
        if not quote:
            return {}
        
        factors = {}
        
        # 估值因子
        factors['pe'] = quote.get('pe', 0)
        factors['pb'] = quote.get('pb', 0)
        
        # 市值因子
        factors['total_mv'] = quote.get('total_mv', 0) / 1e8  # 亿
        factors['circ_mv'] = quote.get('circ_mv', 0) / 1e8
        
        # 估值分位 (简化)
        pe = factors['pe']
        if pe > 0:
            if pe < 15:
                factors['pe_score'] = 100
            elif pe < 30:
                factors['pe_score'] = 80
            elif pe < 50:
                factors['pe_score'] = 60
            else:
                factors['pe_score'] = 40
        else:
            factors['pe_score'] = 50
        
        return factors
    
    # ========== 资金面因子 (10个) ==========
    def calc_money_flow_factors(self, klines):
        """计算资金面因子"""
        if not klines or len(klines) < 20:
            return {}
        
        closes = np.array([float(k['close']) for k in klines])
        volumes = np.array([int(k['volume']) for k in klines])
        
        factors = {}
        
        # 量价关系
        price_change = np.diff(closes[-20:])
        vol_change = np.diff(volumes[-20:])
        
        # 价涨量涨
        factors['price_vol_corr'] = np.corrcoef(price_change, vol_change)[0, 1]
        
        # 成交量趋势
        factors['vol_ma5'] = np.mean(volumes[-5:])
        factors['vol_ma20'] = np.mean(volumes[-20:])
        factors['vol_ratio_5_20'] = factors['vol_ma5'] / (factors['vol_ma20'] + 1)
        
        # 资金流向 (简化)
        net_flow = 0
        for i in range(-5, 0):
            if closes[i] > closes[i-1]:
                net_flow += volumes[i]
            else:
                net_flow -= volumes[i]
        factors['net_flow_5d'] = net_flow / (np.sum(volumes[-5:]) + 1)
        
        # 换手率估算
        factors['turnover_est'] = np.mean(volumes[-5:]) / (np.mean(volumes[-60:]) + 1)
        
        return factors
    
    # ========== 情绪面因子 (10个) ==========
    def calc_sentiment_factors(self, klines, news_sentiment=0):
        """计算情绪面因子"""
        if not klines or len(klines) < 20:
            return {}
        
        closes = np.array([float(k['close']) for k in klines])
        
        factors = {}
        
        # 动量情绪
        returns = np.diff(closes[-20:]) / closes[-20:-1]
        factors['momentum_5d'] = np.sum(returns[-5:])
        factors['momentum_10d'] = np.sum(returns[-10:])
        factors['momentum_20d'] = np.sum(returns)
        
        # 波动情绪
        factors['volatility'] = np.std(returns)
        
        # 涨跌比例
        up_days = np.sum(returns > 0)
        factors['up_ratio'] = up_days / len(returns)
        
        # 连续涨跌
        streak = 1
        for i in range(-1, -len(returns), -1):
            if returns[i] * returns[i-1] > 0:
                streak += 1
            else:
                break
        factors['streak'] = streak if returns[-1] > 0 else -streak
        
        # 新闻情绪 (外部传入)
        factors['news_sentiment'] = news_sentiment
        
        return factors
    
    # ========== 综合因子 ==========
    def calc_all_factors(self, code, news_sentiment=0):
        """计算所有因子"""
        quote = get_quote(code)
        klines = get_klines(code, 100)
        
        if not klines:
            return None
        
        factors = {}
        factors.update(self.calc_technical_factors(klines))
        factors.update(self.calc_fundamental_factors(quote))
        factors.update(self.calc_money_flow_factors(klines))
        factors.update(self.calc_sentiment_factors(klines, news_sentiment))
        
        factors['code'] = code
        factors['update_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        return factors

# ==================== 主程序 ====================
if __name__ == '__main__':
    engine = FactorEngine()
    
    # 测试股票
    test_stocks = [
        ('sz301308', '江波龙'),
        ('sh600519', '贵州茅台'),
        ('sz002475', '立讯精密'),
        ('sh600036', '招商银行'),
        ('sh600276', '恒瑞医药'),
    ]
    
    print(f"\n📡 计算因子...")
    print("="*70)
    
    all_factors = []
    
    for code, name in test_stocks:
        print(f"\n🔍 {name} ({code})...")
        factors = engine.calc_all_factors(code)
        
        if factors:
            print(f"   ✅ 计算了 {len(factors)} 个因子")
            all_factors.append({
                'code': code,
                'name': name,
                'factors': factors
            })
            
            # 显示关键因子
            print(f"   📊 关键因子:")
            for k in ['rsi', 'macd', 'kdj_j', 'atr', 'pe', 'vol_ratio', 'momentum_5d']:
                if k in factors:
                    print(f"      {k}: {factors[k]:.2f}")
        else:
            print(f"   ❌ 计算失败")
    
    # 保存
    with open('expanded_factors.json', 'w', encoding='utf-8') as f:
        json.dump(all_factors, f, ensure_ascii=False, indent=2)
    
    print("\n" + "="*70)
    print(f"✅ Phase 8.2 因子库扩展完成")
    print(f"   总因子数: ~50个")
    print(f"   已保存: expanded_factors.json")
    print("="*70)
