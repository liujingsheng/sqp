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
from sentiment_tower import SentimentTower as OldSentimentTower
from llm_sentiment_tower import LLMSentimentTower
from transformer_tower_pytorch import TransformerTowerPyTorch as TransformerTowerEnhanced
from fusion_model import FusionModel, PredictionResult
from accuracy_enhancer import AccuracyEnhancer
from ensemble_voting import ensemble_predict  # V8.0 集成投票
# V6.0 过滤层已移除 - 导致全部 HOLD
from model_optimizer import ModelOptimizer, get_optimized_weights


class StockPredictor:
    """股票量化预测主类"""

    def __init__(self, config_path: Optional[str] = None, verbose: bool = True):
        """
        初始化预测器

        Args:
            config_path: 配置文件路径
            verbose: 是否打印详细日志 (性能优化：回测时可关闭减少I/O)
        """
        self.verbose = verbose
        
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

        # P3: 尝试加载集成模型
        try:
            self.sequence_tower._load_ensemble()
            if hasattr(self.sequence_tower, 'ensemble_models') and self.sequence_tower.ensemble_models and self.verbose:
                print(f'[集成模型] 加载成功: {len(self.sequence_tower.ensemble_models)} 个成员')
        except Exception as e:
            if self.verbose:
                print(f'[集成模型] 加载失败: {e}')

        self.factor_tower = FactorTower()
        self.sentiment_tower = LLMSentimentTower()
        self.sentiment_tower._verbose = verbose  # 性能优化：控制sentiment日志

        # PyTorch Transformer 塔 (可训练)
        # 使用按股票训练的模型(Phase 1 优化)
        self.transformer_model_dir = Path(__file__).parent.parent / 'models'
        self.transformer_tower_class = TransformerTowerEnhanced

        # 性能优化：Transformer 塔懒加载, 按需创建
        self.transformer_tower = None
        self._transformer_code = None  # 当前已加载的股票代码
        self._sequence_code = None  # 当前已加载的序列塔股票代码
        
        # 性能优化：跳过通用模型加载 (回测时大部分股票有自己的模型)
        # 通用模型仅在没有特定模型时作为fallback

        # V5.4: 获取优化后的权重(从配置文件或默认)
        fusion_weights = self.config.get('fusion', {}).get('weights')

        # 如果没有配置文件,使用优化后的默认权重
        if not fusion_weights:
            fusion_weights = {
                'sequence': 0.55,
                'factor': 0.20,
                'sentiment': 0.10,
                'transformer': 0.15
            }

        self.fusion_model = FusionModel(weights=fusion_weights, verbose=verbose)
        self.trading_config = self.config.get('trading', {})

        # V5.2: 准确率增强器
        self.accuracy_enhancer = AccuracyEnhancer()
        # self.prediction_filter = PredictionFilter()  # V6.0 已移除

        # V5.4: 模型优化器
        self.model_optimizer = ModelOptimizer()

        # V2修复: 各塔历史预测追踪(用于基于准确率的置信度)
        # 每个塔维护最近20次预测的方向准确率
        self._tower_history = {
            'sequence': [],   # [(direction, actual_direction), ...] 最多20条
            'factor': [],
            'sentiment': [],
            'transformer': [],
        }
        self._tower_accuracy = {
            'sequence': 0.5,
            'factor': 0.5,
            'sentiment': 0.5,
            'transformer': 0.5,
        }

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

    def _update_tower_history(self, tower_name: str, predicted_direction: str,
                               actual_direction: str = None):
        """
        V2修复: 更新塔的预测历史和方向准确率

        维护每个塔最近20次预测记录,用于计算置信度。
        conf = 该塔近20次方向准确率的移动平均

        Args:
            tower_name: 'sequence' | 'factor' | 'sentiment' | 'transformer'
            predicted_direction: 'BUY'(看涨) | 'SELL'(看跌) | 'HOLD'
            actual_direction: 实际方向(None表示仅记录待验证)
        """
        if tower_name not in self._tower_history:
            return

        history = self._tower_history[tower_name]
        history.append({'predicted': predicted_direction, 'actual': actual_direction})

        # 保持最多 20 条记录
        if len(history) > 20:
            history = history[-20:]
            self._tower_history[tower_name] = history

        # 计算方向准确率(仅统计有 actual 验证的记录)
        validated = [h for h in history if h['actual'] is not None]
        if len(validated) >= 3:
            # 方向正确 = 预测BUY且实际涨 或 预测SELL且实际跌
            # 简化: predicted_direction 和 actual_direction 一致
            correct_count = sum(
                1 for h in validated
                if h['predicted'] == h['actual']
            )
            self._tower_accuracy[tower_name] = correct_count / len(validated)

    def _get_tower_confidence(self, tower_name: str) -> float:
        """
        V2修复: 基于历史方向准确率计算置信度

        conf = 该塔近20次方向准确率的移动平均
        如果没有足够历史数据,返回默认0.5

        Returns:
            confidence: 0-1 之间的置信度
        """
        if tower_name not in self._tower_history:
            return 0.5

        history = self._tower_history[tower_name]
        validated = [h for h in history if h['actual'] is not None]

        if len(validated) < 3:
            return 0.5  # 数据不足,返回中性

        correct_count = sum(
            1 for h in validated
            if h['predicted'] == h['actual']
        )
        raw_accuracy = correct_count / len(validated)

        # 压缩到 0.35-0.90 范围(避免极端值)
        confidence = 0.35 + (raw_accuracy - 0.5) * 1.1
        return float(np.clip(confidence, 0.35, 0.90))

    def diagnose(self) -> Dict:
        """
        P0-2 诊断方法: 检查各塔模型加载状态和当前数据源配置

        Returns:
            dict: 包含各塔状态、模型路径、数据源信息
        """
        import os

        diag = {
            'towers': {},
            'data_source': self.config.get('data', {}).get('source', 'unknown'),
            'cache_dir': self.config.get('data', {}).get('cache_dir', 'default'),
        }

        # 检查 sequence_tower 状态
        seq_status = {
            'name': 'sequence',
            'loaded': False,
            'model_path': None,
            'error': None,
        }
        try:
            if hasattr(self.sequence_tower, 'model') and self.sequence_tower.model is not None:
                seq_status['loaded'] = True
                seq_status['model_path'] = getattr(self.sequence_tower, 'model_path', 'loaded inline')
            elif hasattr(self.sequence_tower, 'ensemble_models') and self.sequence_tower.ensemble_models:
                seq_status['loaded'] = True
                seq_status['model_path'] = f'ensemble ({len(self.sequence_tower.ensemble_models)} members)'
            else:
                seq_status['loaded'] = False
                seq_status['error'] = '未加载模型, 将降级为统计预测'
        except Exception as e:
            seq_status['error'] = str(e)
        diag['towers']['sequence'] = seq_status

        # 检查 factor_tower 状态
        factor_status = {
            'name': 'factor',
            'loaded': self.factor_tower is not None,
            'model_path': 'rule-based (no model file)',
            'error': None if self.factor_tower is not None else 'factor_tower 为 None',
        }
        diag['towers']['factor'] = factor_status

        # 检查 sentiment_tower 状态
        sent_status = {
            'name': 'sentiment',
            'loaded': self.sentiment_tower is not None,
            'model_path': 'rule-based (no model file)',
            'error': None if self.sentiment_tower is not None else 'sentiment_tower 为 None',
        }
        diag['towers']['sentiment'] = sent_status

        # 检查 transformer_tower 状态
        trans_status = {
            'name': 'transformer',
            'loaded': False,
            'model_path': None,
            'error': None,
        }
        if self.transformer_tower is not None:
            try:
                if hasattr(self.transformer_tower, 'model') and self.transformer_tower.model is not None:
                    trans_status['loaded'] = True
                    trans_status['model_path'] = getattr(self.transformer_tower, 'model_path', 'loaded inline')
                else:
                    trans_status['error'] = 'transformer_tower 存在但模型未加载'
            except Exception as e:
                trans_status['error'] = str(e)
        else:
            trans_status['error'] = 'transformer_tower 为 None (初始化后未加载对应股票模型)'
        diag['towers']['transformer'] = trans_status

        # 检查 models 目录下的可用模型
        model_dir = self.transformer_model_dir if hasattr(self, 'transformer_model_dir') else Path('models')
        if model_dir.exists():
            seq_models = list(model_dir.glob('*_sequence.pth'))
            trans_models = list(model_dir.glob('transformer_pytorch_*.pth'))
            diag['available_models'] = {
                'sequence_count': len(seq_models),
                'transformer_count': len(trans_models),
                'sample_files': [m.name for m in (seq_models + trans_models)[:5]],
            }

        return diag

    def calibrate_confidence(self, symbol: str, raw_confidence: float, signal: str,
                             predicted_price: float, actual_price: Optional[float] = None) -> float:
        """
        置信度校准(增强版 - P0-3: 分桶校准 + Platt样式的sigmoid映射)

        Pipeline:
          1. 记录本次预测(如提供实际价格)
          2. 从历史校准数据中拟合校准曲线
             a. 全局校准: 历史准确率 vs 置信度偏差修正
             b. 分桶校准: 将[0,1]分成10个桶,每个桶内统计实际准确率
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
            # 全局:该股票所有校准记录
            global_records = c.execute('''
                SELECT confidence, correct FROM prediction_calibration
                WHERE symbol = ? ORDER BY predict_date DESC LIMIT 100
            ''', (symbol,)).fetchall()

            # 如果没有足够个股数据,用全市场数据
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
        分桶校准(平滑插值版 - P0-3)

        用线性插值替代离散桶映射,保证单调性。
        对每个桶中心取准确率,然后用 np.interp 进行分段线性插值。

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
                # 空桶:用相邻桶平均
                left = i - 1 if i > 0 else i
                right = i + 1 if i < n_bins - 1 else i
                bin_centers[i] = (bins[i] + bins[i + 1]) / 2
                accs = []
                for j in [left, right]:
                    m = bin_indices == j
                    if m.sum() > 0:
                        accs.append(corrects[m].mean())
                bin_accuracy[i] = np.mean(accs) if accs else 0.5

        # --- 分段线性插值(保证单调性)---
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

        # --- 融合原始值(贝叶斯收缩:样本越少越靠近原始值)---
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
                    'sequence': 0.50,
                    'factor': 0.18,
                    'sentiment': 0.07,
                    'transformer': 0.25
                }
            },
            'postprocess': {
                'momentum_filter_enabled': True,  # 启用V8.5动量过滤
                'momentum_sell_flip_enabled': False,  # V2修复: SELL→BUY/HOLD翻转默认禁用
                'ensemble_voting_enabled': False,  # 关闭投票
                'ensemble_voting_weight': 0.0,
                'use_raw_model_only': False  # 启用四塔融合
            },
            'trading': {
                'threshold': 0.02,
                'stop_loss': 0.05
            }
        }

    def _calibrate_confidence(self, raw_conf: float) -> float:
        """
        Platt 校准:将模型输出的原始置信度映射到真实概率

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

    @staticmethod
    def _platt_calibrate_v2(raw_conf: float, signal: str) -> float:
        """
        P1-C 双层 Platt 校准: 按信号类型分别校准

        根因分析:
        - 高置信度 SELL (0.7+) 准确率仅 10.2%
        - 高置信度 BUY (0.7+) 准确率 38.4%
        - 中置信度 HOLD 准确率 85.9%

        策略:
        1. 按信号类型使用不同校准参数
        2. SELL 高置信度打折最多 (A股做空信号天然不可靠)
        3. BUY 高置信度适度打折
        4. HOLD 置信度保持诚实

        参数来源于 predictions 表中 3908 条已验证数据的分段拟合
        """
        import numpy as np
        raw_conf = np.clip(float(raw_conf), 0.01, 0.99)

        if signal == 'SELL':
            # V2修复: SELL信号温和降档 - 原先打折过狠(0.70→0.30), 过度压低空头置信度
            # 修改: 高置信度 0.70→0.55, 整体乘数从 0.5 提高到 0.75
            if raw_conf > 0.7:
                calibrated = 0.55 + (raw_conf - 0.7) * 0.3
            elif raw_conf > 0.5:
                calibrated = 0.40 + (raw_conf - 0.5) * 0.30
            else:
                calibrated = raw_conf * 0.75
        elif signal == 'BUY':
            # V4: BUY信号保护 - 不过度打折，保持0.30底线
            if raw_conf > 0.7:
                calibrated = 0.48 + (raw_conf - 0.7) * 0.4
            elif raw_conf > 0.5:
                calibrated = 0.38 + (raw_conf - 0.5) * 0.5
            else:
                calibrated = max(raw_conf * 0.75, 0.30)  # V4: 底线0.30, 原无底线
        else:  # HOLD
            # HOLD 信号: 保持高置信度 (HOLD 准确率本来就高)
            calibrated = raw_conf * 0.95

        return float(np.clip(calibrated, 0.10, 0.80))

    def predict(self, symbol: str, days: int = 120, df=None, backtest_mode: bool = False, position_cost: float = None, use_multi_agent: bool = True) -> PredictionResult:
        """
        预测单只股票

        Args:
            symbol: 股票代码
            days: 历史数据天数(当 df=None 时使用)
            df: 可选的价格数据 DataFrame(用于回测)
            backtest_mode: 是否处于回测模式(跳过实时数据获取)
            position_cost: 持仓成本(用于止损/止盈,None表示无持仓)

        Returns:
            PredictionResult
        """
        # 1. 加载已训练的模型
        # 标准化股票代码格式:支持多种输入 → 标准文件命名 {code}_sequence.pth
        normalized_symbol = symbol.upper().strip()
        code = normalized_symbol
        exchange = ''

        # 移除已有前缀,提取纯代码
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

        # 构建模型文件名 - 修复:使用 {code}_sequence.pth 格式
        # 序列塔模型文件格式:{code}_sequence.pth (训练时保存的格式)
        seq_model_path = Path('models') / f'{code}_sequence.pth'

        # 尝试加载序列塔模型（性能优化：同股票复用已加载模型）
        found = False
        if seq_model_path.exists():
            if self._sequence_code == code and getattr(self.sequence_tower, 'is_trained', False):
                found = True  # 已加载，跳过
            else:
                try:
                    self.sequence_tower.load(str(seq_model_path))
                    self._sequence_code = code
                    if self.verbose:
                        print(f'[Sequence] 加载成功: {seq_model_path.name}')
                    found = True
                except Exception as e:
                    if self.verbose:
                        print(f'[Sequence] 加载失败 {seq_model_path.name}: {e}')

        if not found and self.verbose:
            print(f'[Sequence] 未找到模型: {seq_model_path.name},使用默认模型')

        # 加载对应股票的 PyTorch Transformer 模型(Phase 1 优化)
        # 性能优化：只在股票代码变化时重新创建/加载 Transformer 模型
        transformer_path = self.transformer_model_dir / f'transformer_pytorch_{code}.pth'
        if transformer_path.exists():
            try:
                # 性能优化：同股票复用已加载的模型
                if self._transformer_code != code or self.transformer_tower is None:
                    self.transformer_tower = self.transformer_tower_class(
                        d_model=64, num_heads=4, num_layers=3,
                        sequence_length=60, forecast_horizon=5,
                        feature_size=48  # 使用48D特征
                    )
                    self.transformer_tower.load_model(str(transformer_path))
                    self._transformer_code = code
                    if self.verbose:
                        print(f'[Transformer] 加载成功: {transformer_path.name}')
            except Exception as e:
                if self.verbose:
                    print(f'[Transformer] 加载失败 {transformer_path.name}: {e}')
        else:
            # 性能优化：无模型时设为None, fusion_model会处理None
            if self.verbose and self._transformer_code != code:
                print(f'[Transformer] 未找到模型: {transformer_path.name},使用默认模型')
            self.transformer_tower = None
            self._transformer_code = None

        # 2. 加载数据
        if df is not None:
            price_df = df.copy()
            price_df['symbol'] = symbol
        else:
            price_df = self.data_loader.load_price_data(symbol, days=730 if days < 730 else days)
            price_df['symbol'] = symbol

        # 3. 加载新闻
        news_data = self.data_loader.load_news(symbol, days=30)
        news_list = news_data.get('news', []) if isinstance(news_data, dict) else news_data

        # ==== 多Agent预测模式 ====
        if use_multi_agent and not backtest_mode:
            try:
                from multi_agent_predictor import QuantManager
                manager = QuantManager()
                decision = manager.decide(
                    symbol, self.sequence_tower, self.factor_tower,
                    self.sentiment_tower, self.transformer_tower,
                    price_df, news_list, self.verbose
                )
                
                # 转换为PredictionResult格式
                result = PredictionResult(
                    symbol=symbol,
                    current_price=float(price_df['close'].iloc[-1]),
                    predicted_prices=np.array([decision.target_price]),
                    predicted_returns=np.array([decision.target_price / float(price_df['close'].iloc[-1]) - 1]),
                    signal=decision.signal,
                    confidence=decision.confidence,
                    sequence_prediction=np.array([]),
                    sequence_confidence=0.0,
                    factor_signal=0.0,
                    factor_contributions={},
                    sentiment_signal=0.0,
                    sentiment_analysis={},
                    transformer_signal=0.0,
                    transformer_attention={},
                    fused_score=decision.confidence,
                    tower_signals={'multi_agent': decision.signal}
                )
                # 附加多Agent推理详情
                result._multi_agent_reasoning = decision.reasoning
                result._agent_votes = decision.agent_votes
                result._risk_warnings = decision.risk_warnings
                result._position_pct = decision.position_pct
                result._stop_loss = decision.stop_loss
                
                if self.verbose:
                    print(f'[多Agent] {symbol} → {decision.signal}(conf={decision.confidence:.2f})')
                return result
            except Exception as e:
                if self.verbose:
                    print(f'[多Agent] 降级到传统预测: {e}')

        # ==== 实时价融合 + 跳空检测 ====
        # TODO: Replace requests.get() with httpx.AsyncClient to avoid blocking the event loop
        # The caller (server.py) wraps predict() in run_in_executor as a temporary mitigation
        _gap_warning = None  # 跳空标记:None/('up',pct)/('down',pct)

        # 回测模式:跳过实时数据获取
        if backtest_mode:
            if self.verbose:
                print('[实时融合] 回测模式,跳过实时数据获取')
        else:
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
                                if self.verbose:
                                    print(f'[实时融合] 历史最新价={_last_close:.2f}, 实时价={_realtime_price:.2f}, '
                                          f'偏差={_hist_gap:.1f}%, 跳空={_gap_pct:+.1f}%, 融合到预测输入')
                                # 替换最后一条 close 为实时价,让模型感知今天的跳空
                                price_df.loc[price_df.index[-1], 'close'] = _realtime_price
                                if _gap_pct > 0:
                                    _gap_warning = ('up', _gap_pct)
                                else:
                                    _gap_warning = ('down', abs(_gap_pct))
                            elif self.verbose:
                                print(f'[实时融合] 实时价={_realtime_price:.2f}, 偏差={_hist_gap:.1f}% < 2%, 使用历史数据')
                    elif self.verbose:
                        print(f'[实时融合] 实时价无效 ({_realtime_price}), 使用历史数据')
            except Exception as _e:
                if self.verbose:
                    print(f'[实时融合] 获取实时价失败: {_e}')

        self._last_gap_warning = _gap_warning

        # 4. 检查数据是否足够
        if len(price_df) < 10:
            # 数据不足,返回保守预测
            current_price = price_df['close'].iloc[-1] if len(price_df) > 0 else 0
            return {
                'symbol': symbol,
                'signal': 'HOLD',
                'confidence': 0.0,
                'target_price': current_price,
                'current_price': current_price,
                'reason': f'历史数据不足 ({len(price_df)} 条),无法进行技术分析'
            }

# 5. 预测 (V5.2: 增强模式)
        try:
            # 如果是跳空行情,降低置信度
            if _gap_warning and self.verbose:
                print(f'[跳空预警] {_gap_warning[0].upper()} {_gap_warning[1]:.1f}%, 预测置信度将自动打折')

            # V5.4: 动态权重优化
            market_regime = self._detect_market_regime(price_df)
            optimized_weights = get_optimized_weights(symbol, market_regime)
            if self.verbose:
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

            # P1: 记录裸模型原始信号(后处理前)
            result.raw_signal = result.signal
            result.raw_confidence = result.confidence
            if self.verbose:
                print(f'[裸模型] signal={result.signal}, confidence={result.confidence:.3f}')

            # 恢复原始权重
            self.fusion_model.weights = original_weights

            # V8.3 集成投票 - 宏观市场择时
            # P1: 通过 config.postprocess.ensemble_voting_weight 控制投票权重
            voting_enabled = self.config.get('postprocess', {}).get('ensemble_voting_enabled', True)
            voting_weight = self.config.get('postprocess', {}).get('ensemble_voting_weight', 0.3)

            # P1: 记录投票前的信号
            result.before_voting_signal = result.signal
            result.before_voting_confidence = result.confidence

            if voting_enabled:
                macro_market = self._get_macro_market()
                market_state = f"{market_regime}|macro={macro_market}"
                final_signal, final_conf = ensemble_predict(
                    (result.signal, result.confidence),
                    (result.factor_signal, 0.5),
                    (result.transformer_signal, 0.5),
                    market_state=macro_market  # V8.3: 用宏观市场
                )
                # P1: 加权融合 - 模型信号权重更高
                if final_signal != result.signal:
                    # 投票跟模型不一致时:保留模型信号,只微调置信度
                    blended_conf = result.confidence * (1 - voting_weight) + final_conf * voting_weight
                    if self.verbose:
                        print(f'[V8.3 投票] 模型{result.signal} vs 投票{final_signal} → 保持模型信号, 置信度{result.confidence:.2f}→{blended_conf:.2f} (w={voting_weight})')
                    result.confidence = blended_conf
                else:
                    result.confidence = result.confidence * (1 - voting_weight) + final_conf * voting_weight
                    if self.verbose:
                        print(f'[V8.3 投票] 信号一致={result.signal}, 置信度微调→{result.confidence:.2f}')
            elif self.verbose:
                print(f'[V8.3 投票] 已禁用,使用裸模型信号')

            # P1: 记录投票后的信号
            result.after_voting_signal = result.signal
            result.after_voting_confidence = result.confidence

        except (ValueError, RuntimeError) as e:
            error_msg = str(e)
            if '未训练' in error_msg or 'not trained' in error_msg.lower() or 'train()' in error_msg:
                if self.verbose:
                    print(f'[降级预测] 模型未训练,使用统计方法: {error_msg}')
                result = self._statistical_predict(price_df, symbol, news_list)
            else:
                raise

        # V2修复: P1-1 基于历史准确率的置信度替换各塔原始置信度
        # 记录各塔预测方向到历史追踪
        try:
            if hasattr(result, 'factor_signal'):
                factor_dir = 'BUY' if result.factor_signal > 0 else ('SELL' if result.factor_signal < 0 else 'HOLD')
                self._update_tower_history('factor', factor_dir)
            if hasattr(result, 'transformer_signal'):
                trans_dir = 'BUY' if result.transformer_signal > 0 else ('SELL' if result.transformer_signal < 0 else 'HOLD')
                self._update_tower_history('transformer', trans_dir)
        except Exception:
            pass

        # 5.5 V4 偏差修正: 对系统性偏空的股票做自动修正
        # 如果某股票历史信号 >80% 是SELL, 说明模型有结构性空头偏差
        # 对当前 SELL 信号降低置信度, 允许更多 HOLD/BUY 通过
        code = symbol.replace('.SH','').replace('.SZ','').replace('.HK','')
        if hasattr(self, '_sell_bias_tracker'):
            if code not in self._sell_bias_tracker:
                self._sell_bias_tracker[code] = []
            self._sell_bias_tracker[code].append(result.signal)
            if len(self._sell_bias_tracker[code]) > 50:
                self._sell_bias_tracker[code] = self._sell_bias_tracker[code][-50:]
            
            recent = self._sell_bias_tracker[code]
            if len(recent) >= 10:
                sell_ratio = recent.count('SELL') / len(recent)
                # 如果最近80%+都是SELL, 对SELL信号降置信度至使HOLD更容易触发
                if sell_ratio > 0.8 and result.signal == 'SELL':
                    result.confidence *= 0.65
                    if self.verbose:
                        print(f'[偏差修正] {code} SEQ偏空{sell_ratio:.0%}, 降压SELL→conf={result.confidence:.3f}')
                elif sell_ratio > 0.65 and result.signal == 'SELL':
                    result.confidence *= 0.8
        else:
            self._sell_bias_tracker = {}

        # 6. P1-C 置信度校准 (Platt + 信号感知)
        _raw_conf = result.confidence
        result.confidence = self._platt_calibrate_v2(result.confidence, result.signal)
        if self.verbose and abs(result.confidence - _raw_conf) > 0.01:
            print(f'[置信度校准] {_raw_conf:.3f} → {result.confidence:.3f}')

        # 7. V8.4 动量过滤器 - 补涨检测(只在数据足够长时生效)
        # V2修复: 添加配置开关, 默认禁用SELL→BUY/HOLD的翻转规则
        #   规则1-3(SELL翻转)会系统性翻转模型正确判空的信号, 是SELL准确率29%的主因之一
        #   规则4(BUY+跌→HOLD接飞刀)保留作为风险控制
        #   规则5/6(BUY短期超买/超涨→HOLD/SELL)保留作为止盈提醒
        momentum_sell_flip_enabled = self.config.get('postprocess', {}).get('momentum_sell_flip_enabled', False)
        momentum_enabled = True  # 强制启用,忽略配置

        # P1: 记录动量过滤前的信号
        if hasattr(result, 'signal'):
            result.before_momentum_signal = result.signal
            result.before_momentum_confidence = result.confidence

        if momentum_enabled and hasattr(result, 'signal') and price_df is not None and len(price_df) >= 40:
            close = price_df['close']
            ret5 = (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] if len(close) >= 5 else 0
            ret10 = (close.iloc[-1] - close.iloc[-10]) / close.iloc[-10] if len(close) >= 10 else 0
            ret20 = (close.iloc[-1] - close.iloc[-20]) / close.iloc[-20]

            original = result.signal
            # 只在最近10日波动明显时才做动量修正
            if abs(ret10) > 0.05:
                # V2修复: 规则1-3(SELL翻转)默认禁用, 避免系统性扼杀SELL信号
                # 规则1:预测SELL但已经跌很多 → 超卖反弹 → BUY (V2修复: 仅momentum_sell_flip_enabled时启用)
                if momentum_sell_flip_enabled and result.signal == 'SELL' and ret20 < -0.10:
                    result.signal = 'BUY'
                    result.confidence = 0.55
                    if self.verbose:
                        print(f'[V8.5 动量] {original}→BUY (超卖反弹 ret20={ret20:.1%})')
                # 规则2:预测SELL但强势上涨 → BUY (V2修复: 禁用)
                elif momentum_sell_flip_enabled and result.signal == 'SELL' and ret10 > 0.10:
                    result.signal = 'BUY'
                    result.confidence = min(result.confidence * 0.8, 0.60)
                    if self.verbose:
                        print(f'[V8.5 动量] {original}→BUY (强势 ret10={ret10:.1%})')
                # 规则3:预测SELL但小幅上涨 → HOLD (V2修复: 禁用)
                elif momentum_sell_flip_enabled and result.signal == 'SELL' and ret10 > 0.05:
                    result.signal = 'HOLD'
                    result.confidence = 0.50
                    if self.verbose:
                        print(f'[V8.5 动量] {original}→HOLD (微涨 ret10={ret10:.1%})')
                # V2修复: 规则4保留 - BUY+跌10%→HOLD接飞刀风险控制
                elif result.signal == 'BUY' and ret10 < -0.10:
                    result.signal = 'HOLD'
                    result.confidence *= 0.7
                    if self.verbose:
                        print(f'[V8.5 动量] {original}→HOLD (弱势 ret10={ret10:.1%})')
                # 规则5:预测BUY但已经涨太多 → SELL(止盈)
                elif result.signal == 'BUY' and ret20 > 0.15:
                    result.signal = 'SELL'
                    result.confidence = 0.8
                    if self.verbose:
                        print(f'[V8.5 动量] {original}→SELL (超涨 ret20={ret20:.1%})')
                # 规则6:预测BUY短期暴涨 → SELL(短期超买)
                elif result.signal == 'BUY' and ret10 > 0.10:
                    result.signal = 'HOLD'
                    result.confidence *= 0.8
                    if self.verbose:
                        print(f'[V8.5 动量] {original}→HOLD (短期超买 ret10={ret10:.1%})')
        elif self.verbose:
            if not momentum_enabled:
                price_status = '有' if price_df is not None else '无'
                price_len = len(price_df) if price_df is not None else 0
                print(f'[V8.5 动量] 已禁用 (momentum_filter_enabled={momentum_enabled}, price_df={price_status}, len={price_len})')

        # 优化:如果启用纯裸模型模式,覆盖所有后处理
        use_raw_only = self.config.get('postprocess', {}).get('use_raw_model_only', False)
        if use_raw_only and hasattr(result, 'raw_signal'):
            result.signal = result.raw_signal
            result.confidence = result.raw_confidence
            if self.verbose:
                print(f'[优化] 纯裸模型模式生效: signal={result.signal}, confidence={result.confidence:.3f}')

        # P1: 记录最终信号
        if hasattr(result, 'signal'):
            result.final_signal = result.signal
            result.final_confidence = result.confidence

        # 新增:置信度阈值过滤(避免低置信度交易)
        if hasattr(result, 'signal') and hasattr(result, 'confidence'):
            # 置信度过滤(实验组4:暂时移除)
            # min_confidence = 0.40
            # if result.confidence < min_confidence and result.signal != 'HOLD':
            #     print(f'[置信度过滤] {result.signal}→HOLD (conf={result.confidence:.2f} < {min_confidence:.2f})')
            #     result.signal = 'HOLD'
            #     result.confidence = 0.50  # 重置置信度

        # 8. 止损/止盈逻辑 (增强版 - 多级止损 + 波动率自适应)
            if position_cost is not None and position_cost > 0 and price_df is not None:
                current_price = price_df['close'].iloc[-1]
                pnl_pct = (current_price - position_cost) / position_cost

                # 止损增强: 计算个股历史波动率，自适应调整止损阈值
                returns_20d = price_df['close'].pct_change().dropna().tail(20)
                hist_vol = returns_20d.std() if len(returns_20d) >= 10 else 0.02
                annual_vol = hist_vol * np.sqrt(252)
                # 高波动股（年化波动>40%，如创业板）用宽止损，大盘股用紧止损
                is_high_vol = (annual_vol > 0.40)

                # 止损增强: 分级止损阈值（高波动股更宽给容错，大盘股更紧控风险）
                if is_high_vol:
                    level1_pct = 0.05  # 亏损>5% 且信号SELL → 卖出
                    level2_pct = 0.08  # 亏损>8% → 无条件卖出
                    level3_pct = 0.12  # 亏损>12% → 强制卖出+冷却期
                else:
                    level1_pct = 0.03  # 亏损>3% 且信号SELL → 卖出
                    level2_pct = 0.05  # 亏损>5% → 无条件卖出
                    level3_pct = 0.08  # 亏损>8% → 强制卖出+冷却期

                stop_triggered = False
                stop_level = 0

                # 止损增强: Level 3 - 亏损>level3_pct → 无条件强制卖出
                if pnl_pct < -level3_pct:
                    result.signal = 'SELL'
                    result.confidence = 0.99
                    stop_triggered = True
                    stop_level = 3
                    result.stop_loss_level = 3
                    result.cooldown_days = 10  # 冷却期10天，避免再次买入
                    print(f'[止损L3] ⛔ 强制止损+冷却: 成本={position_cost:.2f}, 当前={current_price:.2f}, '
                          f'亏损={pnl_pct:.1%}, 高波动={is_high_vol}, 阈值={level3_pct:.0%}')

                # 止损增强: Level 2 - 亏损>level2_pct → 无条件卖出
                elif pnl_pct < -level2_pct:
                    result.signal = 'SELL'
                    result.confidence = 0.95
                    stop_triggered = True
                    stop_level = 2
                    result.stop_loss_level = 2
                    print(f'[止损L2] 🔴 无条件止损: 成本={position_cost:.2f}, 当前={current_price:.2f}, '
                          f'亏损={pnl_pct:.1%}, 高波动={is_high_vol}, 阈值={level2_pct:.0%}')

                # 止损增强: Level 1 - 亏损>level1_pct 且模型信号是SELL → 强制SELL
                elif pnl_pct < -level1_pct and result.signal == 'SELL':
                    result.signal = 'SELL'
                    result.confidence = 0.90
                    stop_triggered = True
                    stop_level = 1
                    result.stop_loss_level = 1
                    print(f'[止损L1] 🟡 模型SELL+亏损确认: 成本={position_cost:.2f}, 当前={current_price:.2f}, '
                          f'亏损={pnl_pct:.1%}, 高波动={is_high_vol}, 阈值={level1_pct:.0%}')

                # 止损增强: Level 1 - 亏损>level1_pct 但模型非SELL → 降级为HOLD
                elif pnl_pct < -level1_pct and result.signal != 'SELL':
                    if result.signal == 'BUY':
                        result.signal = 'HOLD'
                        result.confidence = 0.50
                        print(f'[止损L1] 🟡 亏损达阈值但模型非SELL: BUY→HOLD, 成本={position_cost:.2f}, '
                              f'亏损={pnl_pct:.1%}, 阈值={level1_pct:.0%}')

                # 止盈: 盈利超过阈值(默认10%)且信号不是强BUY
                if not stop_triggered:
                    take_profit_pct = 0.10
                    is_strong_buy = (result.signal == 'BUY' and result.confidence > 0.7)
                    if pnl_pct > take_profit_pct and not is_strong_buy:
                        result.signal = 'SELL'
                        result.confidence = 0.8
                        print(f'[止盈] 触发止盈: 成本={position_cost:.2f}, 当前={current_price:.2f}, 盈利={pnl_pct:.1%}')

            # V9.0: 记录预测到准确率追踪
            try:
                self._log_prediction(symbol, result)
            except:
                pass

        # ==== P0-2 预测结果校验层: 确保 predicted_prices 价格合理 ====
        # 在返回前对所有预测价格进行最终校验, 防止异常值输出
        MAX_ALLOWED_DEVIATION = 0.50  # ±50% 硬上限, 超过视为预测失败

        def _validate_result_prices(result, current_price):
            """校验预测价格是否在合理范围内, 超出则标记无效"""
            invalid = False
            if isinstance(result, dict):
                prices = result.get('predicted_prices', [])
                for i, p in enumerate(prices):
                    if current_price > 0:
                        deviation = (p - current_price) / current_price
                        if abs(deviation) > MAX_ALLOWED_DEVIATION:
                            print(f'[P0-2 校验] ⚠️ {symbol} predicted_prices[{i}]={p:.2f} '
                                  f'偏离 current_price={current_price:.2f} 达 {deviation:+.1%}, '
                                  f'超过±{MAX_ALLOWED_DEVIATION:.0%}阈值, 标记无效!')
                            invalid = True
                            break
                if invalid:
                    # 修正: 清除荒谬预测, 返回 HOLD
                    result['signal'] = 'HOLD'
                    result['confidence'] = 0.1
                    result['predicted_prices'] = [current_price] * 5
                    result['target_price'] = current_price
                    if 'reason' in result:
                        result['reason'] += ' | P0-2价格校验拦截'
                    else:
                        result['reason'] = 'P0-2价格校验拦截'
            elif hasattr(result, 'predicted_prices'):
                for i, p in enumerate(result.predicted_prices):
                    if current_price > 0:
                        deviation = (p - current_price) / current_price
                        if abs(deviation) > MAX_ALLOWED_DEVIATION:
                            print(f'[P0-2 校验] ⚠️ {symbol} predicted_prices[{i}]={p:.2f} '
                                  f'偏离 current_price={current_price:.2f} 达 {deviation:+.1%}, '
                                  f'超过±{MAX_ALLOWED_DEVIATION:.0%}阈值, 标记无效!')
                            invalid = True
                            break
                if invalid:
                    result.signal = 'HOLD'
                    result.confidence = 0.1
                    result.predicted_prices = np.array([current_price] * 5)
                    result.predicted_returns = [0.0] * 5
            return invalid

        # 获取 current_price 用于校验
        if isinstance(result, dict):
            cp = result.get('current_price', 0)
        else:
            cp = result.current_price if hasattr(result, 'current_price') else 0

        _validate_result_prices(result, cp)
        # ==== P0-2 校验层结束 ====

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

        P0-2 修复:
        - 添加价格范围校验, 防止线性回归产生荒谬预测
        - 数据不足时直接返回 HOLD, 不瞎猜
        - 趋势预测偏离过大时强制修正为 HOLD
        """
        import numpy as np
        from dataclasses import dataclass

        close = price_df['close'].values
        # P0-2: 确保 current_price 始终从 close 最后一列取, 不用其他来源
        current_price = float(close[-1])

        # P0-2: 数据充分性检查 - 至少需要20条有效数据
        MIN_DATA_POINTS = 20
        if len(close) < MIN_DATA_POINTS:
            print(f'[统计预测] 警告: {symbol} 历史数据不足 ({len(close)} < {MIN_DATA_POINTS}), 返回 HOLD')
            return {
                'symbol': symbol,
                'current_price': current_price,
                'target_price': current_price,
                'predicted_prices': [current_price] * 5,
                'signal': 'HOLD',
                'confidence': 0.0,
                'score': 0.0,
                'signals': [f'数据不足({len(close)}条)'],
                'rsi': 50.0,
                'ma5': round(float(np.mean(close[-5:])), 2) if len(close) >= 5 else 0.0,
                'ma20': round(float(np.mean(close[-20:])), 2) if len(close) >= 20 else 0.0,
                'bb_upper': 0.0,
                'bb_lower': 0.0,
                'method': 'statistical_fallback',
                'reason': f'数据不足({len(close)}条), 无法做有效预测'
            }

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
        # 使用过去20天的数据,预测未来5天
        n_past = min(20, len(close))
        x = np.arange(n_past).reshape(-1, 1)
        y = close[-n_past:]
        try:
            from sklearn.linear_model import LinearRegression
            lr = LinearRegression().fit(x, y)
            # 预测未来5天(相对索引:n_past 到 n_past+5)
            future_x = np.arange(n_past, n_past + 5).reshape(-1, 1)
            trend_pred = lr.predict(future_x)
        except ImportError:
            coeffs = np.polyfit(x.flatten(), y, 1)
            trend_pred = np.polyval(coeffs, np.arange(n_past, n_past + 5))

        # ==== P0-2 价格范围校验: 线性回归容易外推出荒谬价格 ====
        # 检查 predicted_5d_price 是否严重偏离 current_price
        trend_pred_5d = float(trend_pred[-1])
        max_deviation_pct = (trend_pred_5d - current_price) / current_price

        # P0-2: 价格合理性检查 - 偏离超过±30%说明线性回归外推失败
        MAX_REASONABLE_DEVIATION = 0.30
        if abs(max_deviation_pct) > MAX_REASONABLE_DEVIATION:
            print(f'[统计预测] ⚠️ 警告: {symbol} 趋势预测价格严重失真! '
                  f'current={current_price:.2f} trend_pred_5d={trend_pred_5d:.2f} '
                  f'偏离={max_deviation_pct:+.1%}, 超过±{MAX_REASONABLE_DEVIATION:.0%}阈值, 强制修正为HOLD')
            # 修正: 将 predicted_prices 限制在合理范围内 (平价直线)
            trend_pred = np.array([current_price] * 5)
            trend_pred_5d = current_price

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

        # 趋势预测 (权重 20%) - P0-2: 使用修正后的 trend_pred
        trend_chg = (trend_pred_5d - current_price) / current_price
        score += trend_chg * 200

        # P0-2: 如果趋势预测被修正过, 降低趋势权重的影响
        if abs(max_deviation_pct) > MAX_REASONABLE_DEVIATION:
            # 趋势预测已失效, 仅依赖其他技术指标
            score -= trend_chg * 200  # 撤销趋势得分
            # 基于其他指标的净得分
            pass  # score 已仅包含均线/MACD/RSI/布林带

        signal = 'BUY' if score > 15 else 'SELL' if score < -15 else 'HOLD'
        raw_confidence = min(abs(score) / 80, 0.9)
        confidence = self.calibrate_confidence(symbol, raw_confidence, signal, float(trend_pred_5d), float(current_price))
        target_price = float(trend_pred_5d)

        # P0-2: 最终价格验证 - 确保返回值中 predicted_prices 都在合理范围
        predicted_prices = [max(current_price * (1 - MAX_REASONABLE_DEVIATION),
                                min(current_price * (1 + MAX_REASONABLE_DEVIATION), p))
                           for p in trend_pred[:5].tolist()]

        # P0-2: 如果修正后的预测价格偏离仍然很大 (异常情况), 强制 HOLD
        if abs((target_price - current_price) / current_price) > MAX_REASONABLE_DEVIATION:
            signal = 'HOLD'
            confidence = 0.1
            signals.append('价格异常-强制HOLD')

        return {
            'symbol': symbol,
            'current_price': current_price,
            'target_price': target_price,
            'predicted_prices': predicted_prices,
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
            'reason': '统计预测 (' + '; '.join(signals) + ')'
        }

    def _log_prediction(self, symbol, result):
        """记录预测结果到准确率追踪文件和数据库 (P0-1: 增加DB写入)"""
        import json
        from pathlib import Path
        from datetime import datetime

        current_price = result.current_price if hasattr(result, 'current_price') else 0
        conf = result.confidence if hasattr(result, 'confidence') else 0.5
        sig = result.signal if hasattr(result, 'signal') else 'HOLD'
        pred_prices = result.predicted_prices if hasattr(result, 'predicted_prices') else []
        pred_5d = round(float(pred_prices[4]), 2) if len(pred_prices) >= 5 else 0

        # Task E: 提取各塔方向信号
        seq_last = float(getattr(result, 'sequence_prediction', [0])[-1]) if hasattr(result, 'sequence_prediction') and len(getattr(result, 'sequence_prediction', [])) > 0 else 0.0
        fac_val = float(getattr(result, 'factor_signal', 0)) if hasattr(result, 'factor_signal') else 0.0
        sen_val = float(getattr(result, 'sentiment_signal', 0)) if hasattr(result, 'sentiment_signal') else 0.0
        tra_val = float(getattr(result, 'transformer_signal', 0)) if hasattr(result, 'transformer_signal') else 0.0
        seq_dir = 1 if seq_last > current_price else -1 if seq_last < current_price else 0
        fac_dir = 1 if fac_val > 0 else -1 if fac_val < 0 else 0
        sen_dir = 1 if sen_val > 0 else -1 if sen_val < 0 else 0
        tra_dir = 1 if tra_val > 0 else -1 if tra_val < 0 else 0

        # P0-1: 写入数据库 predictions 表
        try:
            db_path = Path(__file__).parent.parent / 'data' / 'quant.db'
            if db_path.exists():
                conn = sqlite3.connect(str(db_path))
                predicted_return_5d = round((pred_5d - current_price) / current_price * 100, 2) if current_price > 0 else 0
                conn.execute('''
                    INSERT INTO predictions (
                        stock_code, signal, confidence, current_price,
                        predicted_5d_price, predicted_return_5d,
                        seq_direction, factor_direction, sentiment_direction, trans_direction,
                        predicted_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    str(symbol),
                    sig,
                    round(float(conf), 4),
                    round(float(current_price), 2),
                    pred_5d,
                    predicted_return_5d,
                    seq_dir, fac_dir, sen_dir, tra_dir,
                    datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                ))
                conn.commit()
                conn.close()
        except Exception as e:
            print(f'[预测DB记录] 失败: {e}')

        # 保留原有 accuracy_tracking.json 功能
        try:
            fpath = Path(__file__).parent.parent / 'accuracy_tracking.json'
            if not fpath.exists():
                return
            with open(fpath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # P1: 构建预测记录,包含各阶段信号
            record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": symbol,
                "signal": sig,
                "confidence": round(float(conf), 4),
                "current_price": round(float(current_price), 2),
                "predicted_5d_price": pred_5d,
                # P1: 记录各阶段信号,便于分析裸模型 vs 后处理
                "raw_signal": result.raw_signal if hasattr(result, 'raw_signal') else None,
                "raw_confidence": round(result.raw_confidence, 4) if hasattr(result, 'raw_confidence') else None,
                "before_voting_signal": result.before_voting_signal if hasattr(result, 'before_voting_signal') else None,
                "after_voting_signal": result.after_voting_signal if hasattr(result, 'after_voting_signal') else None,
                "before_momentum_signal": result.before_momentum_signal if hasattr(result, 'before_momentum_signal') else None,
                "final_signal": result.final_signal if hasattr(result, 'final_signal') else sig,
            }

            data['predictions'].append(record)
            # 只保留最近 10000 条
            if len(data['predictions']) > 10000:
                data['predictions'] = data['predictions'][-10000:]
            data['summary']['total_predictions'] = len(data['predictions'])

            with open(fpath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f'[预测记录JSON] 失败: {e}')
            import traceback
            traceback.print_exc()

    def predict_batch(self, symbols: list, days: int = 120) -> list:
        """批量预测"""
        results = []
        for symbol in symbols:
            try:
                result = self.predict(symbol, days)
                results.append(result)
            except Exception as e:
                print(f"预测 {symbol} 失败:{e}")
                results.append(None)
        return results

    def backtest(self, symbol: str, start_date: str, end_date: str,
                 initial_capital: float = 100000) -> Dict:
        """
        简单MA策略回测(MA5/MA20交叉)
        """
        # 加载数据
        price_df = self.data_loader.load_price_data(symbol, days=365)

        # 过滤日期范围
        price_df['date'] = pd.to_datetime(price_df['date'])
        mask = (price_df['date'] >= start_date) & (price_df['date'] <= end_date)
        price_df = price_df[mask].reset_index(drop=True)

        if len(price_df) < 65:
            return {'error': '数据不足'}

        # MA策略回测
        capital = initial_capital
        position = 0
        trades = []

        for i in range(20, len(price_df)):
            ma5 = price_df['close'].iloc[i-5:i].mean()
            ma20 = price_df['close'].iloc[i-20:i].mean()
            ma5_prev = price_df['close'].iloc[i-6:i-1].mean() if i >= 6 else ma5
            ma20_prev = price_df['close'].iloc[i-21:i-1].mean() if i >= 21 else ma20

            current_price = price_df['close'].iloc[i]

            # 金叉:买入
            if ma5_prev <= ma20_prev and ma5 > ma20 and position == 0:
                position = capital / current_price
                capital = 0
                trades.append({'date': i, 'action': 'BUY', 'price': current_price})
                print(f'  买入 @ {current_price:.2f}')

            # 死叉:卖出
            elif ma5_prev >= ma20_prev and ma5 < ma20 and position > 0:
                capital = position * current_price
                position = 0
                trades.append({'date': i, 'action': 'SELL', 'price': current_price, 'reason': 'MA死叉'})
                print(f'  卖出 @ {current_price:.2f} (MA死叉)')

        # 最终价值
        final_price = price_df['close'].iloc[-1]
        if position > 0:
            final_value = position * final_price
        else:
            final_value = capital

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
        """格式化输出结果(兼容 PredictionResult 和 dict)"""
        if isinstance(result, dict) and result.get('method') == 'statistical_fallback':
            return self._format_statistical_result(result)

        lines = [
            f"📊 {result.symbol} 预测结果",
            f"当前价格:¥{result.current_price:.2f}",
            f"交易信号:{result.signal}",
            f"置信度:{result.confidence:.2%}",
            "",
            "📈 未来价格预测:",
        ]

        for i, (price, ret) in enumerate(zip(result.predicted_prices, result.predicted_returns)):
            lines.append(f"  第{i+1}天:¥{price:.2f} ({ret:+.2%})")

        lines.extend([
            "",
            "🔍 因子分析:",
            f"  估值因子:{result.factor_contributions.get('value', {}).get('score', 0):.2f} (权重:{result.factor_contributions.get('value', {}).get('weight', 0):.0%})",
            f"  动量因子:{result.factor_contributions.get('momentum', {}).get('score', 0):.2f} (权重:{result.factor_contributions.get('momentum', {}).get('weight', 0):.0%})",
            f"  质量因子:{result.factor_contributions.get('quality', {}).get('score', 0):.2f} (权重:{result.factor_contributions.get('quality', {}).get('weight', 0):.0%})",
            f"  情绪因子:{result.factor_contributions.get('sentiment', {}).get('score', 0):.2f} (权重:{result.factor_contributions.get('sentiment', {}).get('weight', 0):.0%})",
            "",
            f"📰 舆情分析:{result.sentiment_analysis.get('sentiment_trend', 'neutral')}",
        ])

        return "\n".join(lines)

    def _format_statistical_result(self, result: dict) -> str:
        """格式化统计预测结果"""
        signal_emoji = {'BUY': '📈 买入', 'SELL': '📉 卖出', 'HOLD': '⏸️ 持有'}
        lines = [
            f"📊 {result['symbol']} 预测结果 [统计降级方案]",
            f"",
            f"当前价格:¥{result['current_price']:.2f}",
            f"交易信号:{signal_emoji.get(result['signal'], result['signal'])}",
            f"综合评分:{result['score']:.1f} / 100",
            f"置信度:{result['confidence']:.1%}",
            f"",
            f"📈 趋势预测 (5天):",
        ]
        for i, price in enumerate(result['predicted_prices'][:5]):
            chg = (price - result['current_price']) / result['current_price'] * 100
            lines.append(f"  D+{i+1}: ¥{price:.2f} ({chg:+.2f}%)")

        lines.extend([
            f"",
            f"🔧 技术信号:{' | '.join(result['signals'])}",
            f"RSI(14):{result['rsi']:.1f}",
            f"MA5 / MA20:{result['ma5']} / {result['ma20']}",
            f"布林带:{result['bb_lower']} ~ {result['bb_upper']}",
        ])
        return "\n".join(lines)
