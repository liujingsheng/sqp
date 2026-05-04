"""
跨市场联动因子 - 港股/美期/大宗商品对A股影响
"""

import numpy as np
import requests
import json
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime, timedelta


class CrossMarketFactor:
    """跨市场联动分析器"""

    def __init__(self):
        self.cache_dir = Path(__file__).parent.parent / 'data' / 'cross_market'
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 关键指数映射
        self.indices = {
            # 美股
            '^DJI': '道琼斯',
            '^IXIC': '纳斯达克',
            '^GSPC': '标普500',
            # 港股
            '^HSI': '恒生指数',
            '^HSCE': '恒生国企',
            # A股
            '000001.SH': '上证指数',
            '399001.SZ': '深证成指',
            # 大宗商品
            'GC=F': '黄金期货',
            'CL=F': '原油期货',
            'SI=F': '白银期货',
        }

        # 突发市场事件信号
        self.extreme_thresholds = {
            'fear_greed': {'fear': 25, 'greed': 75},
            'vix': 25,  # VIX 恐慌指数阈值
            'daily_change': 3.0,  # 单日涨跌幅异常阈值%
        }

    def get_market_snapshot(self) -> Dict:
        """
        获取全球市场快照
        Returns mult-market sentiment score and fear/greed indicator
        """
        result = {
            'timestamp': datetime.now().isoformat(),
            'overall_sentiment': 'neutral',
            'sentiment_score': 0.5,
            'markets': {},
            'correlation_signals': [],
            'risk_level': 'normal',
        }

        try:
            # 获取各市场数据
            scores = []

            # A股市场
            try:
                import akshare as ak
                sh = ak.stock_zh_index_daily(symbol="sh000001")
                if sh is not None and len(sh) > 0:
                    last_close = sh['close'].iloc[-1]
                    prev_close = sh['close'].iloc[-2] if len(sh) > 1 else last_close
                    sh_change = (last_close - prev_close) / prev_close * 100
                    result['markets']['上证指数'] = {
                        'current': f'{last_close:.2f}',
                        'change_1d': f'{sh_change:+.2f}%',
                    }
                    scores.append(self._calc_market_score(sh_change, 'A股'))

                sz = ak.stock_zh_index_daily(symbol="sz399001")
                if sz is not None and len(sz) > 0:
                    last_close = sz['close'].iloc[-1]
                    prev_close = sz['close'].iloc[-2] if len(sz) > 1 else last_close
                    sz_change = (last_close - prev_close) / prev_close * 100
                    result['markets']['深证成指'] = {
                        'current': f'{last_close:.2f}',
                        'change_1d': f'{sz_change:+.2f}%',
                    }
            except Exception as e:
                result['markets']['A股'] = {'error': str(e)[:50]}

            # 港股市场 (yfinance if available)
            try:
                import yfinance as yf
                for symbol, name in [('^HSI', '恒生指数'), ('^HSCE', '恒生国企')]:
                    try:
                        hk = yf.download(symbol, period='5d', progress=False)
                        if hk is not None and len(hk) > 0:
                            close = hk['Close'].iloc[-1]
                            prev = hk['Close'].iloc[-2] if len(hk) > 1 else close
                            change = float((close - prev) / prev * 100)
                            result['markets'][name] = {
                                'current': f'{float(close):.2f}',
                                'change_1d': f'{change:+.2f}%',
                            }
                            scores.append(self._calc_market_score(change, '港股'))
                    except:
                        pass
            except:
                result['markets']['港股'] = {'error': 'yfinance unavailable'}

            # 美股市场
            try:
                import yfinance as yf
                for symbol, name in [('^GSPC', '标普500'), ('^IXIC', '纳斯达克'), ('^DJI', '道琼斯')]:
                    try:
                        us = yf.download(symbol, period='5d', progress=False)
                        if us is not None and len(us) > 0:
                            close = us['Close'].iloc[-1]
                            prev = us['Close'].iloc[-2] if len(us) > 1 else close
                            change = float((close - prev) / prev * 100)
                            result['markets'][name] = {
                                'current': f'{float(close):.2f}',
                                'change_1d': f'{change:+.2f}%',
                            }
                            scores.append(self._calc_market_score(change, '美股'))
                    except:
                        pass
            except:
                result['markets']['美股'] = {'error': 'yfinance unavailable'}

            # 大宗商品
            try:
                import yfinance as yf
                for symbol, name in [('GC=F', '黄金'), ('CL=F', '原油')]:
                    try:
                        com = yf.download(symbol, period='5d', progress=False)
                        if com is not None and len(com) > 0:
                            close = com['Close'].iloc[-1]
                            prev = com['Close'].iloc[-2] if len(com) > 1 else close
                            change = float((close - prev) / prev * 100)
                            result['markets'][name] = {
                                'current': f'{float(close):.2f}',
                                'change_1d': f'{change:+.2f}%',
                            }
                            # 大宗商品不加入综合情绪
                    except:
                        pass
            except:
                pass

            # 综合情绪
            if scores:
                avg_score = np.mean(scores)
                result['sentiment_score'] = float(np.clip(avg_score, 0, 1))
                if avg_score > 0.6:
                    result['overall_sentiment'] = 'positive'
                elif avg_score < 0.4:
                    result['overall_sentiment'] = 'negative'
                else:
                    result['overall_sentiment'] = 'neutral'

            # 风险等级
            if len(scores) >= 2:
                score_std = np.std(scores)
                if score_std > 0.3:
                    result['risk_level'] = 'divergence_high'  # 市场分歧大
                elif np.mean(scores) < 0.35:
                    result['risk_level'] = 'elevated'

            # 联动信号（A股 vs 港美股对比）
            if '上证指数' in result['markets'] and '恒生指数' in result['markets']:
                sh_chg = float(result['markets']['上证指数']['change_1d'].strip('%'))
                hk_chg = float(result['markets']['恒生指数']['change_1d'].strip('%'))
                if abs(sh_chg - hk_chg) > 2:
                    result['correlation_signals'].append(
                        f"A股/港股背离: A{sh_chg:+.1f}% vs 港股{hk_chg:+.1f}%"
                    )

            if '上证指数' in result['markets'] and '标普500' in result['markets']:
                sh_chg = float(result['markets']['上证指数']['change_1d'].strip('%'))
                sp_chg = float(result['markets']['标普500']['change_1d'].strip('%'))
                if abs(sh_chg - sp_chg) > 2:
                    result['correlation_signals'].append(
                        f"A股/美股背离: A{sh_chg:+.1f}% vs 美股{sp_chg:+.1f}%"
                    )

        except Exception as e:
            result['error'] = str(e)

        return result

    def _calc_market_score(self, change_pct: float, market_name: str = '') -> float:
        """涨跌幅→0~1情绪分"""
        # -3% → 0.0, 0% → 0.5, +3% → 1.0
        score = 0.5 + change_pct / 6.0
        return float(np.clip(score, 0, 1))

    def get_cross_market_factor(self, sector: str = '') -> float:
        """
        获取跨市场因子调整系数 (0.8~1.2)
        用于集成到预测权重调整
        """
        snapshot = self.get_market_snapshot()
        sentiment = snapshot.get('sentiment_score', 0.5)

        # 海外市场对我A股的传导系数
        if '恒生指数' in snapshot.get('markets', {}):
            hk_str = snapshot['markets']['恒生指数']['change_1d'].strip('%')
            try:
                hk_chg = float(hk_str)
                if hk_chg > 2:
                    sentiment += 0.1  # 港股大涨利多A股
                elif hk_chg < -2:
                    sentiment -= 0.1
            except:
                pass

        # 转换为调整系数
        adjustment = 0.8 + sentiment * 0.4  # 0.8~1.2
        return round(adjustment, 2)

    def get_factor_score(self) -> float:
        """
        返回跨市场因子得分 (0~1)
        """
        snapshot = self.get_market_snapshot()
        return snapshot.get('sentiment_score', 0.5)


if __name__ == '__main__':
    cm = CrossMarketFactor()
    snapshot = cm.get_market_snapshot()
    print(f"全球市场情绪: {snapshot['overall_sentiment']} ({snapshot['sentiment_score']:.0%})")
    print(f"风险等级: {snapshot['risk_level']}")
    for name, data in snapshot['markets'].items():
        if 'error' in data:
            print(f"  ❌ {name}: {data['error']}")
        else:
            print(f"  {name}: {data.get('current','?')} ({data.get('change_1d','?')})")
    if snapshot.get('correlation_signals'):
        print(f"\n❗联动信号:")
        for s in snapshot['correlation_signals']:
            print(f"  {s}")
