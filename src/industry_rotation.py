"""
行业轮动检测模块
识别A股行业资金轮动效应，捕捉板块资金流动向
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime, timedelta

# A股行业分类映射
INDUSTRY_MAP = {
    '半导体': ['688981.SH', '688012.SH', '603501.SH', '600703.SH', '002049.SZ',
               '300661.SZ', '688008.SH', '688536.SH', '300782.SZ', '688396.SH'],
    '白酒': ['600519.SH', '000858.SZ', '000568.SZ', '600809.SH', '002304.SZ'],
    '医药': ['600276.SH', '300760.SZ', '000538.SZ', '300015.SZ', '002007.SZ'],
    '新能源': ['300750.SZ', '002594.SZ', '601012.SH', '300274.SZ', '688599.SH'],
    '金融': ['601318.SH', '600036.SH', '601166.SH', '600030.SH', '601398.SH'],
    '消费电子': ['002475.SZ', '002241.SZ', '600745.SH', '601138.SH', '300433.SZ'],
    '家电': ['000333.SZ', '000651.SZ', '002032.SZ', '600690.SH', '000921.SZ'],
    '汽车': ['600104.SH', '000625.SZ', '601238.SH', '600733.SH', '002920.SZ'],
    '通信': ['600941.SH', '300628.SZ', '002916.SZ', '300394.SZ', '600498.SH'],
    '化工': ['600309.SH', '002709.SZ', '601899.SH', '600585.SH', '002601.SZ'],
}

# 行业-板块指数映射（用申万行业指数代码）
INDUSTRY_INDEX_MAP = {
    '半导体': '801081.SI',
    '白酒': '801125.SI',
    '医药': '801150.SI',
    '新能源': '801730.SI',
    '金融': '801790.SI',
    '消费电子': '801083.SI',
    '家电': '801110.SI',
    '汽车': '801072.SI',
    '通信': '801770.SI',
    '化工': '801030.SI',
}


class IndustryRotationDetector:
    """行业轮动检测器"""
    
    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)
        self.cache_dir = Path(__file__).parent.parent / 'data' / 'industry'
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _load_config(self, path):
        default = {
            'lookback_days': 20,
            'momentum_days': [5, 10, 20],
            'rotation_threshold': 0.05,  # 5% 视为轮动信号
            'hot_threshold': 0.08,        # 8% 视为热点板块
        }
        if path:
            try:
                with open(path) as f:
                    return {**default, **json.load(f)}
            except:
                pass
        return default
    
    def detect_rotation(self, stock_data: dict = None) -> dict:
        """
        检测行业轮动状态
        返回: {
            'hot_sectors': [...],        # 热门板块
            'cold_sectors': [...],       # 冷门板块
            'rotation_signal': str,      # 轮动信号
            'sector_rankings': [...],    # 板块排名
            'capital_flow': {...},       # 资金流向
        }
        """
        result = {
            'hot_sectors': [],
            'cold_sectors': [],
            'rotation_signal': 'neutral',
            'sector_rankings': [],
            'capital_flow': {},
            'timestamp': datetime.now().isoformat(),
        }
        
        # 计算各板块动量
        sector_momentum = {}
        for sector, codes in INDUSTRY_MAP.items():
            mom = self._calc_sector_momentum(sector, codes, stock_data)
            if mom is not None:
                sector_momentum[sector] = mom
        
        if not sector_momentum:
            return result
        
        # 板块排名
        sorted_sectors = sorted(sector_momentum.items(), key=lambda x: x[1]['composite'], reverse=True)
        result['sector_rankings'] = [
            {'sector': s, 'score': round(d['composite']*100, 1), 
             '5d_momentum': round(d.get('5d', 0)*100, 1),
             '10d_momentum': round(d.get('10d', 0)*100, 1),
             '20d_momentum': round(d.get('20d', 0)*100, 1)}
            for s, d in sorted_sectors
        ]
        
        # 识别热/冷板块
        threshold = self.config['rotation_threshold']
        hot_threshold = self.config['hot_threshold']
        
        for s, d in sorted_sectors:
            composite = d['composite']
            if composite >= hot_threshold:
                result['hot_sectors'].append(s)
            elif composite <= -hot_threshold:
                result['cold_sectors'].append(s)
        
        # 轮动信号判断
        if len(result['hot_sectors']) >= 3:
            result['rotation_signal'] = 'strong_rotation'
        elif len(result['hot_sectors']) >= 1:
            result['rotation_signal'] = 'mild_rotation'
        elif len(result['cold_sectors']) >= 3:
            result['rotation_signal'] = 'broad_weakness'
        else:
            result['rotation_signal'] = 'neutral'
        
        return result
    
    def _calc_sector_momentum(self, sector: str, codes: list, stock_data: dict) -> dict:
        """计算板块综合动量"""
        momentums = {d: [] for d in self.config['momentum_days']}
        valid_stocks = 0
        
        for code in codes:
            # 从传入数据或缓存获取
            df = None
            if stock_data and code in stock_data:
                df = stock_data[code]
            else:
                df = self._load_cached_data(code)
            
            if df is None or len(df) < 30:
                continue
            
            closes = df['close'].values if 'close' in df.columns else df.get('收盘', df.iloc[:, 1]).values
            if len(closes) < max(self.config['momentum_days']):
                continue
            
            valid_stocks += 1
            for d in self.config['momentum_days']:
                if len(closes) >= d:
                    mom = (closes[-1] / closes[-d-1] - 1) if d < len(closes) else 0
                    momentums[d].append(mom)
        
        if valid_stocks < 2:
            return None
        
        # 综合评分：5日动量权重高
        composite = (
            np.mean(momentums[5]) * 0.5 +
            np.mean(momentums[10]) * 0.3 +
            np.mean(momentums[20]) * 0.2
        ) if momentums[5] else 0
        
        return {
            'composite': composite,
            '5d': np.mean(momentums[5]) if momentums[5] else 0,
            '10d': np.mean(momentums[10]) if momentums[10] else 0,
            '20d': np.mean(momentums[20]) if momentums[20] else 0,
            'valid_stocks': valid_stocks,
        }
    
    def _load_cached_data(self, code: str):
        """从缓存加载股票数据"""
        cache_file = self.cache_dir / f'{code.replace(".", "_")}_cache.parquet'
        if cache_file.exists():
            try:
                return pd.read_parquet(cache_file)
            except:
                pass
        
        # 尝试从主数据缓存加载
        main_cache = Path(__file__).parent.parent / 'data' / f'{code.replace(".", "_")}_price.parquet'
        for f in Path(__file__).parent.parent.glob(f'data/*{code.split(".")[0]}*'):
            try:
                return pd.read_parquet(f)
            except:
                pass
        return None
    
    def get_rotation_adjustment(self, stock_code: str, stock_name: str = '') -> float:
        """
        基于行业轮动计算权重调整系数
        返回: 0.8~1.2 的调整系数
        """
        rotation = self.detect_rotation()
        
        # 识别股票所属行业
        sector = self._identify_sector(stock_code, stock_name)
        if not sector:
            return 1.0
        
        # 查找板块排名
        for rank, item in enumerate(rotation.get('sector_rankings', [])):
            if item['sector'] == sector:
                # 排名靠前 +0%~+20%，靠后 -0%~-20%
                total = len(rotation['sector_rankings'])
                position = rank / max(total - 1, 1)
                adjustment = 1.0 + (1 - position * 2) * 0.15
                return max(0.8, min(1.2, adjustment))
        
        return 1.0
    
    def _identify_sector(self, code: str, name: str = '') -> str:
        """识别股票所属行业"""
        for sector, codes in INDUSTRY_MAP.items():
            if code in codes:
                return sector
        return None


def detect_sector_rotation(stock_data: dict = None) -> dict:
    """快速入口：检测行业轮动"""
    detector = IndustryRotationDetector()
    return detector.detect_rotation(stock_data)


if __name__ == '__main__':
    # 测试
    detector = IndustryRotationDetector()
    result = detector.detect_rotation()
    print(f"轮动信号: {result['rotation_signal']}")
    print(f"热门板块: {result['hot_sectors']}")
    print(f"冷门板块: {result['cold_sectors']}")
    print("\n板块排名:")
    for r in result['sector_rankings'][:8]:
        print(f"  {r['sector']:>8s}: {r['score']:5.1f} (5d:{r['5d_momentum']:+.1f}% 10d:{r['10d_momentum']:+.1f}%)")
