def _get_backend_log():
    try:
        import builtins as _b
        if hasattr(_b, '_web_log'):
            return _b._web_log
    except: pass
    return lambda msg, level='INFO': None

"""
主预测器 - 统一接口
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict
import yaml
import sys
import os
import sqlite3

# 支持直接运行和模块导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader
from sequence_tower import SequenceTower
from factor_tower import FactorTower
from sentiment_tower import SentimentTower
from transformer_pytorch import TransformerTowerPyTorch as TransformerTowerEnhanced
from fusion_model import FusionModel, PredictionResult
from accuracy_enhancer import AccuracyEnhancer
from ensemble_voting import ensemble_predict  # V8.0 集成投票
# V6.0 过滤层已移除 - 导致全部 HOLD
from model_optimizer import ModelOptimizer, get_optimized_weights


class StockPredictor:
    """股票量化预测主类"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化预测器
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = self._default_config()
        
        # 初始化各模块
        self.data_loader = DataLoader(
            source=self.config.get('data', {}).get('source', 'akshare'),
            cache_dir=self.config.get('data', {}).get('cache_dir')
        )
        
        seq_config = self.config.get('model', {})
        self.sequence_tower = SequenceTower(
            sequence_length=seq_config.get('sequence_length', 60),
            forecast_horizon=seq_config.get('forecast_horizon', 5)
        )
        
        self.factor_tower = FactorTower()
        self.sentiment_tower = SentimentTower()
        # PyTorch Transformer 塔 (可训练)
        self.transformer_tower = TransformerTowerEnhanced(
            d_model=128,
            nhead=8,
            num_layers=4,
            seq_len=self.config.get('model', {}).get('sequence_length', 60)
        )
        # 尝试加载已训练的 Transformer 模型
        self.transformer_tower.load()
        
        # V5.4: 获取优化后的权重
        fusion_weights = self.config.get('fusion', {}).get('weights')
        self.fusion_model = FusionModel(weights=fusion_weights)
        self.trading_config = self.config.get('trading', {})
        
        # V5.2: 准确率增强器
        self.accuracy_enhancer = AccuracyEnhancer()
        # self.prediction_filter = PredictionFilter()  # V6.0 已移除
        
        # V5.4: 模型优化器
        self.model_optimizer = ModelOptimizer()
        
        # 置信度校准
        self.calibration_db = None
        self._init_calibration()
    
    def _init_calibration(self):
        """初始化置信度校准数据库"""
        try:
            db_path = Path(__file__).parent.parent / 'data' / 'quant.db'
            if db_path.exists():
                conn = sqlite3.connect(str(db_path))
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS prediction_calibration (
                        symbol TEXT,
                        predict_date TEXT,
                        signal TEXT,
                        confidence REAL,
                        direction TEXT,
                        actual_return REAL,
                        correct INTEGER DEFAULT 0,
                        PRIMARY KEY (symbol, predict_date)
                    )
                ''')
                conn.commit()
                self.calibration_db = str(db_path)
                conn.close()
        except Exception as e:
            print(f"校准DB初始化失败: {e}")
    
    def calibrate_confidence(self, symbol: str, raw_confidence: float, signal: str, 
                             predicted_price: float, actual_price: float | None = None) -> float:
        """
        置信度校准（增强版 — P0-3: 分桶校准 + Platt样式的sigmoid映射）

        Pipeline:
          1. 记录本次预测（如提供实际价格）
          2. 从历史校准数据中拟合校准曲线
             a. 全局校准: 历史准确率 vs 置信度偏差修正
             b. 分桶校准: 将[0,1]分成10个桶，每个桶内统计实际准确率
             c. 插值映射: 将原始置信度映射到桶校准后的值
          3. 返回校准后置信度

        Args:
            symbol: 股票代码
            raw_confidence: 原始置信度 (0-1)
            signal: 预测信号 (BUY/SELL/HOLD)
            predicted_price: 预测的目标价
            actual_price: 实际的收盘价
        """
        try:
            if not self.calibration_db:
                return self._platt_fallback(raw_confidence)

            conn = sqlite3.connect(self.calibration_db)
            c = conn.cursor()
            today = datetime.now().strftime('%Y-%m-%d')

            # --- 步骤1: 记录本次预测 ---
            if actual_price is not None and predicted_price > 0:
                direction = 'UP' if predicted_price > actual_price else 'DOWN'
                actual_return = (actual_price - predicted_price) / predicted_price
                correct = 1 if (signal == 'BUY' and direction == 'UP') or \
                                (signal == 'SELL' and direction == 'DOWN') else 0

                c.execute('''
                    INSERT OR REPLACE INTO prediction_calibration 
                    (symbol, predict_date, signal, confidence, direction, actual_return, correct)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (symbol, today, signal, raw_confidence, direction, actual_return, correct))
                conn.commit()

            # --- 步骤2: 加载历史校准数据 ---
            # 全局：该股票所有校准记录
            global_records = c.execute('''
                SELECT confidence, correct FROM prediction_calibration 
                WHERE symbol = ? ORDER BY predict_date DESC LIMIT 100
            ''', (symbol,)).fetchall()

            # 如果没有足够个股数据，用全市场数据
            if len(global_records) < 20:
                global_records = c.execute('''
                    SELECT confidence, correct FROM prediction_calibration 
                    ORDER BY predict_date DESC LIMIT 200
                ''').fetchall()

            # 同信号的历史记录
            same_signal_records = c.execute('''
                SELECT confidence, correct FROM prediction_calibration 
                WHERE signal = ? ORDER BY predict_date DESC LIMIT 50
            ''', (signal,)).fetchall()
            same_signal_records = same_signal_records if len(same_signal_records) >= 10 else []

            conn.close()

            # --- 步骤3: 分桶校准 ---
            calibrated = self._binning_calibrate(raw_confidence, global_records, same_signal_records)
            return round(calibrated, 3)

        except Exception as e:
            print(f"置信度校准失败: {e}")
            return self._platt_fallback(raw_confidence)

    @staticmethod
    def _platt_fallback(raw_conf: float) -> float:
        """无历史数据时的保守降级"""
        # Platt-like: 原始置信度用 logistic 形状压缩到 0.5-0.92
        return min(max(raw_conf * 0.85 + 0.08, 0.3), 0.92)

    @staticmethod
    def _binning_calibrate(raw_conf: float, global_records: list,
                           signal_records: list) -> float:
        """
        分桶校准（平滑插值版 — P0-3）

        用线性插值替代离散桶映射，保证单调性。
        对每个桶中心取准确率，然后用 np.interp 进行分段线性插值。

        Args:
            raw_conf: 原始置信度 (0-1)
            global_records: 全局历史记录 [(confidence, correct), ...]
            signal_records: 同信号历史记录

        Returns:
            calibrated_confidence: 校准后置信度 (0-1)
        """
        import numpy as np

        primary = signal_records if len(signal_records) >= 10 else global_records
        if len(primary) < 5:
            return min(max(raw_conf, 0.3), 0.9)

        confs = np.array([r[0] for r in primary])
        corrects = np.array([r[1] for r in primary], dtype=float)

        # --- 分桶 ---
        n_bins = max(5, min(10, len(primary) // 5))
        bins = np.linspace(0, 1, n_bins + 1)

        # 计算每个桶中心置信度和真实准确率
        bin_centers = np.zeros(n_bins)
        bin_accuracy = np.zeros(n_bins)
        bin_indices = np.digitize(confs, bins) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)

        for i in range(n_bins):
            mask = bin_indices == i
            if mask.sum() > 0:
                bin_centers[i] = confs[mask].mean()
                bin_accuracy[i] = corrects[mask].mean()
            else:
                # 空桶：用相邻桶平均
                left = i - 1 if i > 0 else i
                right = i + 1 if i < n_bins - 1 else i
                bin_centers[i] = (bins[i] + bins[i + 1]) / 2
                accs = []
                for j in [left, right]:
                    m = bin_indices == j
                    if m.sum() > 0:
                        accs.append(corrects[m].mean())
                bin_accuracy[i] = np.mean(accs) if accs else 0.5

        # --- 分段线性插值（保证单调性）---
        # 对准确率做 isotonic 风格的保序平滑
        # 确保准确率随置信度单调递增
        sorted_idx = np.argsort(bin_centers)
        xs = bin_centers[sorted_idx]
        ys = bin_accuracy[sorted_idx]

        # PAVA (Pool Adjacent Violators) 保证单调
        for _ in range(len(ys)):
            violations = []
            for j in range(len(ys) - 1):
                if ys[j] > ys[j + 1]:
                    violations.append(j)
            if not violations:
                break
            for j in violations:
                w1 = 1.0
                w2 = 1.0
                merged = (ys[j] * w1 + ys[j + 1] * w2) / (w1 + w2)
                ys[j] = ys[j + 1] = merged

        # --- 从插值曲线中查找校准值 ---
        if raw_conf <= xs[0]:
            calibrated = ys[0]
        elif raw_conf >= xs[-1]:
            calibrated = ys[-1]
        else:
            calibrated = float(np.interp(raw_conf, xs, ys))

        # --- 融合原始值（贝叶斯收缩：样本越少越靠近原始值）---
        n = len(primary)
        shrink = 1.0 / (1.0 + np.exp(-0.05 * (n - 20)))
        final = shrink * calibrated + (1 - shrink) * raw_conf

        return float(np.clip(final, 0.1, 0.95))
    
    def _default_config(self) -> Dict:
        """默认配置"""
        return {
            'data': {
                'source': 'akshare',
                'cache_days': 30
            },
            'model': {
                'sequence_length': 60,
                'forecast_horizon': 5
            },
            'fusion': {
                'weights': {
                    'sequence': 0.35,
                    'factor': 0.30,
                    'sentiment': 0.20,
                    'transformer': 0.15
                }
            },
            'trading': {
                'threshold': 0.02,
                'stop_loss': 0.05
            }
        }
    
    def _calibrate_confidence(self, raw_conf: float) -> float:
        """
        Platt 校准：将模型输出的原始置信度映射到真实概率
        
        校准参数基于精选池 1375 个历史预测样本拟合:
        log(P/(1-P)) = 1.98 * log(conf/(1-conf)) - 0.87
        这个公式将 0.65 的原始置信度校准到约 0.49
        """
        import numpy as np
        # 避免 log(0)
        raw_conf = np.clip(raw_conf, 0.001, 0.999)
        logit = np.log(raw_conf / (1 - raw_conf))
        # 校准公式: logit_cal = a * logit + b
        # 基于2026-05-06重训后50只/2695样本拟合
        a, b = 0.135, 0.176
        cal_logit = a * logit + b
        calibrated = 1 / (1 + np.exp(-cal_logit))
        return float(calibrated)
    
    def predict(self, symbol: str, days: int = 120, df=None) -> PredictionResult:
        """
        预测单只股票
        
        Args:
            symbol: 股票代码
            days: 历史数据天数（当 df=None 时使用）
            df: 可选的价格数据 DataFrame（用于回测）
            
        Returns:
            PredictionResult
        """
        # 1. 加载已训练的模型
        # 标准化股票代码格式：支持多种输入 → 标准文件命名 {code}_{exchange}
        normalized_symbol = symbol.upper().strip()
        code = normalized_symbol
        exchange = ''
        
        # 移除已有前缀，提取纯代码
        for prefix in ['SH', 'SZ', 'HK', 'GB_']:
            if code.startswith(prefix):
                code = code[len(prefix):]
                exchange = 'SH' if prefix == 'SH' else 'SZ' if prefix == 'SZ' else prefix
                break
        
        # 移除 .SH/.SZ/.HK 后缀
        for suffix in ['.SH', '.SZ', '.HK', '.US']:
            if code.endswith(suffix):
                code = code[:-len(suffix)]
                exchange = suffix[1:]
                break
        
        # 自动推断交易所
        if not exchange:
            if code.startswith('6'):
                exchange = 'SH'
            elif code.startswith(('0', '3', '2')):
                exchange = 'SZ'
        
        # 构建模型文件名 (格式: {code}_{exchange}_sequence.pth)
        model_filename = f'{code}_{exchange}_sequence.pth'
        model_path = Path('models') / model_filename
        
        # 尝试多种命名格式
        found = False
        for candidate in [
            model_path,
            Path('models') / f'{exchange}{code}_sequence.pth',
            Path('models') / f'{code}.{exchange}_sequence.pth'.upper(),
        ]:
            if candidate.exists():
                self.sequence_tower.load(candidate)
                found = True
                break
        
        if not found and False:
            # debug: list available models
            import os
            print(f'[ModelLoader] 未找到 {symbol} 的模型文件，可用模型: {os.listdir("models")[:5]}...')
        
        # 2. 加载数据
        if df is not None:
            price_df = df.copy()
            price_df['symbol'] = symbol
        else:
            price_df = self.data_loader.load_price_data(symbol, days)
            price_df['symbol'] = symbol
        
        # 3. 加载新闻
        news_data = self.data_loader.load_news(symbol, days=30)
        news_list = news_data.get('news', []) if isinstance(news_data, dict) else news_data

        # ==== 实时价融合 + 跳空检测 ====
        # TODO: Replace requests.get() with httpx.AsyncClient to avoid blocking the event loop
        # The caller (server.py) wraps predict() in run_in_executor as a temporary mitigation
        _gap_warning = None  # 跳空标记：None/('up',pct)/('down',pct)
        try:
            import requests as _req
            prefix = 'sh' if exchange == 'SH' else 'sz'
            _url = f'https://hq.sinajs.cn/list={prefix}{code}'
            _resp = _req.get(_url, timeout=3, headers={'Referer':'https://finance.sina.com.cn'})
            if _resp.text and '=' in _resp.text:
                _parts = _resp.text.split('"')[1].split(',')
                if len(_parts) > 3:
                    _prev_close = float(_parts[2])
                    _prev_close = float(_parts[2])
                    _realtime_price = float(_parts[3])
                    
                    # 验证实时价格有效性
                    if _realtime_price > 0:
                        _gap_pct = (_realtime_price - _prev_close) / _prev_close * 100
                        _last_close = float(price_df['close'].iloc[-1])
                        _hist_gap = abs(_realtime_price - _last_close) / _last_close * 100
                        
                        if _hist_gap > 2:
                            print(f'[实时融合] 历史最新价={_last_close:.2f}, 实时价={_realtime_price:.2f}, '
                                  f'偏差={_hist_gap:.1f}%, 跳空={_gap_pct:+.1f}%, 融合到预测输入')
                            # 替换最后一条 close 为实时价，让模型感知今天的跳空
                            price_df.loc[price_df.index[-1], 'close'] = _realtime_price
                            if _gap_pct > 0:
                                _gap_warning = ('up', _gap_pct)
                            else:
                                _gap_warning = ('down', abs(_gap_pct))
                        else:
                            print(f'[实时融合] 实时价={_realtime_price:.2f}, 偏差={_hist_gap:.1f}% < 2%, 使用历史数据')
                    else:
                        print(f'[实时融合] 实时价无效 ({_realtime_price}), 使用历史数据')
        except Exception as _e:
            print(f'[实时融合] 获取实时价失败: {_e}')
        
        self._last_gap_warning = _gap_warning
        
        # 4. 检查数据是否足够
        if len(price_df) < 10:
            # 数据不足，返回保守预测
            current_price = price_df['close'].iloc[-1] if len(price_df) > 0 else 0
            return {
                'symbol': symbol,
                'signal': 'HOLD',
                'confidence': 0.0,
                'target_price': current_price,
                'current_price': current_price,
                'reason': f'历史数据不足 ({len(price_df)} 条)，无法进行技术分析'
            }
        
# 5. 预测 (V5.2: 增强模式)
        try:
            # 如果是跳空行情，降低置信度
            if _gap_warning:
                print(f'[跳空预警] {_gap_warning[0].upper()} {_gap_warning[1]:.1f}%, 预测置信度将自动打折')
            
            # V5.4: 动态权重优化
            market_regime = self._detect_market_regime(price_df)
            optimized_weights = get_optimized_weights(symbol, market_regime)
            print(f'[V5.4 权重优化] 市场={market_regime} 权重 seq={optimized_weights["sequence"]:.2f} factor={optimized_weights["factor"]:.2f} sent={optimized_weights["sentiment"]:.2f} trans={optimized_weights["transformer"]:.2f}')
            
            # 临时更新融合模型权重
            original_weights = self.fusion_model.weights.copy()
            self.fusion_model.weights = optimized_weights
            
            # 获取基础预测结果
            result = self.fusion_model.predict(
                sequence_tower=self.sequence_tower,
                factor_tower=self.factor_tower,
                sentiment_tower=self.sentiment_tower,
                transformer_tower=self.transformer_tower,
                price_df=price_df,
                news_list=news_list
            )
            
            # 恢复原始权重
            self.fusion_model.weights = original_weights
            
            # V8.3 集成投票 - 宏观市场择时
            macro_market = self._get_macro_market()
            market_state = f"{market_regime}|macro={macro_market}"
            final_signal, final_conf = ensemble_predict(
                (result.signal, result.confidence),
                (result.factor_signal, 0.5),
                (result.transformer_signal, 0.5),
                market_state=macro_market  # V8.3: 用宏观市场
            )
            label = 'V8.1 集成'
            if final_signal != result.signal or abs(final_conf - result.confidence) > 0.05:
                print(f'[{label}] {result.signal}→{final_signal} 置信度：{result.confidence:.2f}→{final_conf:.2f} ({market_state})')
            result.signal = final_signal
            result.confidence = final_conf
                    
        except (ValueError, RuntimeError) as e:
            error_msg = str(e)
            if '未训练' in error_msg or 'not trained' in error_msg.lower() or 'train()' in error_msg:
                print(f'[降级预测] 模型未训练，使用统计方法: {error_msg}')
                result = self._statistical_predict(price_df, symbol, news_list)
            else:
                raise
        
        # 6. 置信度校准已移除 (V7.3)
        _raw_conf = result.confidence
        # result.confidence = self._calibrate_confidence(result.confidence)
        if abs(result.confidence - _raw_conf) > 0.05:
            print(f'[置信度校准] {_raw_conf:.2%} → {result.confidence:.2%}')
        
        # 7. V8.4 动量过滤器 - 补涨检测（只在数据足够长时生效）
        if hasattr(result, 'signal') and price_df is not None and len(price_df) >= 40:
            close = price_df['close']
            ret5 = (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] if len(close) >= 5 else 0
            ret10 = (close.iloc[-1] - close.iloc[-10]) / close.iloc[-10] if len(close) >= 10 else 0
            ret20 = (close.iloc[-1] - close.iloc[-20]) / close.iloc[-20]
            
            # 只在最近10日波动明显时才做动量修正
            if abs(ret10) > 0.05:
                original = result.signal
            # 规则1：预测SELL但已经跌很多 → 超卖反弹
            if result.signal == 'SELL' and ret20 < -0.15:
                result.signal = 'BUY'
                result.confidence = 0.55
                print(f'[V8.5 动量] {original}→BUY (超卖反弹 ret20={ret20:.1%})')
            # 规则2：预测SELL但强势上涨 → 转BUY
            elif result.signal == 'SELL' and ret10 > 0.07:
                result.signal = 'BUY'
                result.confidence = min(result.confidence * 0.8, 0.60)
                print(f'[V8.5 动量] {original}→BUY (强势 ret10={ret10:.1%})')
            # 规则3：预测SELL但小幅上涨 → HOLD
            elif result.signal == 'SELL' and ret10 > 0.02:
                result.signal = 'HOLD'
                result.confidence = 0.50
                print(f'[V8.5 动量] {original}→HOLD (微涨 ret10={ret10:.1%})')
            # 规则4：预测BUY但跌很猛 → HOLD（接飞刀）
            elif result.signal == 'BUY' and ret10 < -0.10:
                result.signal = 'HOLD'
                result.confidence *= 0.7
                print(f'[V8.5 动量] {original}→HOLD (弱势 ret10={ret10:.1%})')
        
        # V9.0: 记录预测到准确率追踪
        try:
            self._log_prediction(symbol, result)
        except:
            pass
        
        return result
    
    # V8.3 大盘择时缓存
    _macro_market = None
    _macro_check_time = 0
    
    def _get_macro_market(self) -> str:
        """V8.3 宏观市场择时 - 检测整体市场方向"""
        import time as _time
        now = _time.time()
        if self._macro_market and now - self._macro_check_time < 300:
            return self._macro_market
        try:
            from data_loader import DataLoader
            loader = DataLoader()
            macro_stocks = ['SH000001', 'SH600519', 'SZ300750', 'SH600036', 'SZ000858']
            up_count = 0
            total = 0
            for sym in macro_stocks:
                try:
                    df = loader.load_price_data(sym, days=60)
                    if len(df) >= 30:
                        chg = (df['close'].iloc[-1] - df['close'].iloc[-20]) / df['close'].iloc[-20]
                        if chg > 0.02: up_count += 1
                        total += 1
                except: pass
            if total >= 3:
                ratio = up_count / total
                if ratio > 0.5: self._macro_market = 'bull'
                elif ratio < 0.3: self._macro_market = 'bear'
                else: self._macro_market = 'sideways'
                self._macro_check_time = now
                return self._macro_market
        except: pass
        return 'sideways'
    
    def _detect_market_regime(self, price_df) -> str:
        """检测市场状态"""
        if len(price_df) < 20:
            return 'normal'
        
        close = price_df['close']
        ma20 = close.iloc[-20:].mean()
        ma60 = close.iloc[-60:].mean() if len(close) >= 60 else ma20
        current = close.iloc[-1]
        
        vol_20d = close.iloc[-20:].pct_change().std()
        change_20d = (current - close.iloc[-20]) / close.iloc[-20] if len(close) >= 20 else 0
        
        if vol_20d > 0.04:
            return 'volatile'
        elif change_20d > 0.1 and current > ma20 > ma60:
            return 'bull'
        elif change_20d < -0.1 and current < ma20 < ma60:
            return 'bear'
        else:
            return 'sideways'
    
    def _statistical_predict(self, price_df, symbol, news_list=None):
        """
        统计预测方法 (模型未训练时的降级方案)
        使用移动平均 + MACD + RSI 综合判断
        """
        import numpy as np
        from dataclasses import dataclass
        
        close = price_df['close'].values
        current_price = float(close[-1])
        
        # 1. 均线趋势
        ma5 = np.mean(close[-5:])
        ma10 = np.mean(close[-10:])
        ma20 = np.mean(close[-20:])
        ma60 = np.mean(close[-60:]) if len(close) >= 60 else np.mean(close)
        
        # 2. MACD
        def _ema(data, period):
            k = 2 / (period + 1)
            result = np.zeros_like(data)
            result[0] = data[0]
            for i in range(1, len(data)):
                result[i] = data[i] * k + result[i-1] * (1 - k)
            return result
        
        ema12 = _ema(close, 12)
        ema26 = _ema(close, 26)
        dif = ema12 - ema26
        dea = _ema(dif, 9)
        macd_bar = 2 * (dif - dea)
        
        # 3. RSI
        delta = np.diff(close[-15:])
        gain = np.mean(delta[delta > 0]) if any(delta > 0) else 0
        loss = -np.mean(delta[delta < 0]) if any(delta < 0) else 1e-10
        rs = gain / loss if loss > 0 else 100
        rsi = 100 - 100 / (1 + rs)
        
        # 4. 布林带
        bb_std = np.std(close[-20:])
        bb_mid = ma20
        bb_upper = bb_mid + 2 * bb_std
        bb_lower = bb_mid - 2 * bb_std
        
        # 5. 线性趋势预测 (5天)
        x = np.arange(20).reshape(-1, 1)
        y = close[-20:]
        try:
            from sklearn.linear_model import LinearRegression
            lr = LinearRegression().fit(x, y)
            future_x = np.arange(20, 30).reshape(-1, 1)
            trend_pred = lr.predict(future_x)
        except ImportError:
            coeffs = np.polyfit(x.flatten(), y, 1)
            trend_pred = np.polyval(coeffs, np.arange(20, 30))
        
        # 6. 综合评分
        score = 0
        signals = []
        
        # 均线 (权重 30%)
        if current_price > ma5 > ma10 > ma20:
            score += 30
            signals.append('多头排列')
        elif current_price < ma5 < ma10:
            score -= 20
            signals.append('短期空头')
        
        # MACD (权重 25%)
        if dif[-1] > dea[-1]:
            score += 25
            if dif[-1] > dif[-2]:
                signals.append('MACD金叉加强')
            else:
                signals.append('MACD多头')
        else:
            score -= 15
            signals.append('MACD空头')
        
        # RSI (权重 15%)
        if rsi < 30:
            score += 15
            signals.append(f'RSI超卖({rsi:.0f})')
        elif rsi > 70:
            score -= 10
            signals.append(f'RSI超买({rsi:.0f})')
        
        # 布林带 (权重 10%)
        if current_price < bb_lower:
            score += 10
            signals.append('跌破下轨')
        elif current_price > bb_upper:
            score -= 5
            signals.append('突破上轨')
        
        # 趋势预测 (权重 20%)
        trend_chg = (trend_pred[-1] - current_price) / current_price
        score += trend_chg * 200
        
        # 置信度（原始）+ 校准
        # 置信度（原始）+ 校准
        signal = 'BUY' if score > 15 else 'SELL' if score < -15 else 'HOLD'
        raw_confidence = min(abs(score) / 80, 0.9)
        confidence = self.calibrate_confidence(symbol, raw_confidence, signal, float(trend_pred[-1]), float(current_price))
        target_price = float(trend_pred[4])
        
        return {
            'symbol': symbol,
            'current_price': current_price,
            'target_price': target_price,
            'predicted_prices': trend_pred[:5].tolist(),
            'signal': signal,
            'confidence': round(confidence, 3),
            'score': round(score, 1),
            'signals': signals,
            'rsi': round(rsi, 1),
            'ma5': round(ma5, 2),
            'ma20': round(ma20, 2),
            'bb_upper': round(bb_upper, 2),
            'bb_lower': round(bb_lower, 2),
            'method': 'statistical_fallback',
            'reason': f'统计预测 ({'; '.join(signals)})'
        }
    
    def _log_prediction(self, symbol, result):
        """记录预测结果到准确率追踪文件"""
        import json
        from pathlib import Path
        from datetime import datetime
        
        try:
            fpath = Path(__file__).parent.parent / 'accuracy_tracking.json'
            if not fpath.exists():
                return
            with open(fpath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            current_price = result.current_price if hasattr(result, 'current_price') else 0
            conf = result.confidence if hasattr(result, 'confidence') else 0.5
            sig = result.signal if hasattr(result, 'signal') else 'HOLD'
            pred_prices = result.predicted_prices if hasattr(result, 'predicted_prices') else []
            pred_5d = round(float(pred_prices[4]), 2) if len(pred_prices) >= 5 else 0
            
            record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": symbol,
                "signal": sig,
                "confidence": round(float(conf), 4),
                "current_price": round(float(current_price), 2),
                "predicted_5d_price": pred_5d
            }
            
            data['predictions'].append(record)
            # 只保留最近 10000 条
            if len(data['predictions']) > 10000:
                data['predictions'] = data['predictions'][-10000:]
            data['summary']['total_predictions'] = len(data['predictions'])
            
            with open(fpath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except:
            pass
    
    def predict_batch(self, symbols: list, days: int = 120) -> list:
        """批量预测"""
        results = []
        for symbol in symbols:
            try:
                result = self.predict(symbol, days)
                results.append(result)
            except Exception as e:
                print(f"预测 {symbol} 失败：{e}")
                results.append(None)
        return results
    
    def backtest(self, symbol: str, start_date: str, end_date: str,
                 initial_capital: float = 100000) -> Dict:
        """
        简单回测
        
        Args:
            symbol: 股票代码
            start_date: 开始日期 YYYY-MM-DD
            end_date: 结束日期 YYYY-MM-DD
            initial_capital: 初始资金
            
        Returns:
            回测结果
        """
        # 加载数据
        price_df = self.data_loader.load_price_data(symbol, days=365)
        
        # 过滤日期范围
        price_df['date'] = pd.to_datetime(price_df['date'])
        mask = (price_df['date'] >= start_date) & (price_df['date'] <= end_date)
        price_df = price_df[mask].reset_index(drop=True)
        
        if len(price_df) < 65:  # 至少需要 60 天历史 +5 天预测
            return {'error': '数据不足'}
        
        # 简单回测逻辑
        capital = initial_capital
        position = 0
        trades = []
        
        for i in range(60, len(price_df) - 5):
            # 使用过去 60 天数据预测
            hist_df = price_df.iloc[i-60:i].copy()
            hist_df['symbol'] = symbol
            
            # 预测
            try:
                seq_pred, seq_conf = self.sequence_tower.predict(hist_df)
                factor_sig, _, factor_conf = self.factor_tower.predict(hist_df)
                sent_sig, _, sent_conf = self.sentiment_tower.predict([])
                
                fused_prices, fused_conf, fused_score = self.fusion_model.fuse(
                    seq_pred, seq_conf, factor_sig, factor_conf,
                    sent_sig, sent_conf, hist_df['close'].iloc[-1]
                )
                
                signal = self.fusion_model.generate_signal(fused_score, fused_conf)
                
                # 执行交易
                current_price = price_df['close'].iloc[i]
                
                if signal == 'BUY' and position == 0:
                    position = capital / current_price
                    capital = 0
                    trades.append({'date': i, 'action': 'BUY', 'price': current_price})
                elif signal == 'SELL' and position > 0:
                    capital = position * current_price
                    position = 0
                    trades.append({'date': i, 'action': 'SELL', 'price': current_price})
            except Exception as e:
                continue
        
        # 最终价值
        final_price = price_df['close'].iloc[-1]
        final_value = capital + position * final_price
        
        return {
            'symbol': symbol,
            'initial_capital': initial_capital,
            'final_value': final_value,
            'return': (final_value - initial_capital) / initial_capital,
            'return_pct': f"{(final_value - initial_capital) / initial_capital * 100:.2f}%",
            'num_trades': len(trades),
            'trades': trades
        }
    
    def format_result(self, result) -> str:
        """格式化输出结果（兼容 PredictionResult 和 dict）"""
        if isinstance(result, dict) and result.get('method') == 'statistical_fallback':
            return self._format_statistical_result(result)

        lines = [
            f"📊 {result.symbol} 预测结果",
            f"当前价格：¥{result.current_price:.2f}",
            f"交易信号：{result.signal}",
            f"置信度：{result.confidence:.2%}",
            "",
            "📈 未来价格预测:",
        ]
        
        for i, (price, ret) in enumerate(zip(result.predicted_prices, result.predicted_returns)):
            lines.append(f"  第{i+1}天：¥{price:.2f} ({ret:+.2%})")
        
        lines.extend([
            "",
            "🔍 因子分析:",
            f"  估值因子：{result.factor_contributions.get('value', {}).get('score', 0):.2f} (权重：{result.factor_contributions.get('value', {}).get('weight', 0):.0%})",
            f"  动量因子：{result.factor_contributions.get('momentum', {}).get('score', 0):.2f} (权重：{result.factor_contributions.get('momentum', {}).get('weight', 0):.0%})",
            f"  质量因子：{result.factor_contributions.get('quality', {}).get('score', 0):.2f} (权重：{result.factor_contributions.get('quality', {}).get('weight', 0):.0%})",
            f"  情绪因子：{result.factor_contributions.get('sentiment', {}).get('score', 0):.2f} (权重：{result.factor_contributions.get('sentiment', {}).get('weight', 0):.0%})",
            "",
            f"📰 舆情分析：{result.sentiment_analysis.get('sentiment_trend', 'neutral')}",
        ])
        
        return "\n".join(lines)
    
    def _format_statistical_result(self, result: dict) -> str:
        """格式化统计预测结果"""
        signal_emoji = {'BUY': '📈 买入', 'SELL': '📉 卖出', 'HOLD': '⏸️ 持有'}
        lines = [
            f"📊 {result['symbol']} 预测结果 [统计降级方案]",
            f"",
            f"当前价格：¥{result['current_price']:.2f}",
            f"交易信号：{signal_emoji.get(result['signal'], result['signal'])}",
            f"综合评分：{result['score']:.1f} / 100",
            f"置信度：{result['confidence']:.1%}",
            f"",
            f"📈 趋势预测 (5天)：",
        ]
        for i, price in enumerate(result['predicted_prices'][:5]):
            chg = (price - result['current_price']) / result['current_price'] * 100
            lines.append(f"  D+{i+1}: ¥{price:.2f} ({chg:+.2f}%)")
        
        lines.extend([
            f"",
            f"🔧 技术信号：{' | '.join(result['signals'])}",
            f"RSI(14)：{result['rsi']:.1f}",
            f"MA5 / MA20：{result['ma5']} / {result['ma20']}",
            f"布林带：{result['bb_lower']} ~ {result['bb_upper']}",
        ])
        return "\n".join(lines)
