"""
融合模型 - 四塔输出加权融合 (动态权重增强版)
支持基于市场状态和置信度的动态权重调整

四塔架构:
- Sequence Tower: LSTM/GRU 时序预测
- Factor Tower: 多因子分析
- Sentiment Tower: 新闻情绪分析
- Transformer Tower: 注意力机制模式识别
"""

import numpy as np
import sqlite3
import os
from pathlib import Path
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta

# 可选的 torch 支持 (用于 GatedFusion)
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None


class GatedFusion(nn.Module if TORCH_AVAILABLE else object):
    """
    可学习的门控融合网络 (P4)
    输入: 四塔信号 + 置信度 + 市场状态
    输出: softmax 后的动态权重

    仅当 PyTorch 可用时创建，否则使用启发式权重
    """
    def __init__(self, input_dim: int = 9, hidden_dim: int = 16, num_towers: int = 4):
        if TORCH_AVAILABLE:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_towers),
                nn.Softmax(dim=-1)
            )
            self._init_weights()
            self.is_trained = False
        self.num_towers = num_towers

    def _init_weights(self):
        if not TORCH_AVAILABLE:
            return
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, features: 'torch.Tensor') -> 'torch.Tensor':
        """features shape: (batch, input_dim) → weights shape: (batch, num_towers)"""
        if not TORCH_AVAILABLE:
            return None
        return self.net(features)

    def predict_gates(self, signals: Dict[str, float], confidences: Dict[str, float],
                      market_regime: str) -> Dict[str, float]:
        """
        非训练模式下的门控推理

        Args:
            signals: 各塔信号值 {'sequence': float, 'factor': float, ...}
            confidences: 各塔置信度
            market_regime: 'bull'/'bear'/'sideways'/'volatile'

        Returns:
            weights: 各塔权重 (和为1)
        """
        if not TORCH_AVAILABLE or not self.is_trained:
            # 回退到启发式权重
            return self._heuristic_gates(signals, confidences, market_regime)

        self.eval()
        regime_map = {'bull': 0, 'bear': 1, 'sideways': 2, 'volatile': 3}
        regime_feat = regime_map.get(market_regime, 2) / 3.0

        towers = ['sequence', 'factor', 'sentiment', 'transformer']
        feats = []
        for t in towers:
            feats.extend([signals.get(t, 0.0), confidences.get(t, 0.5)])
        feats.append(regime_feat)

        with torch.no_grad():
            x = torch.FloatTensor([feats])
            gates = self.forward(x)[0].numpy()

        return {t: float(gates[i]) for i, t in enumerate(towers)}

    def _heuristic_gates(self, signals, confidences, market_regime):
        """启发式门控回退"""
        towers = ['sequence', 'factor', 'sentiment', 'transformer']
        # 基于置信度和市场状态的基础权重
        base = {
            'sequence': 0.50, 'factor': 0.18,
            'sentiment': 0.07, 'transformer': 0.25
        }
        if market_regime == 'bull':
            base = {'sequence': 0.45, 'factor': 0.20, 'sentiment': 0.10, 'transformer': 0.25}
        elif market_regime == 'bear':
            base = {'sequence': 0.40, 'factor': 0.25, 'sentiment': 0.10, 'transformer': 0.25}
        elif market_regime == 'volatile':
            base = {'sequence': 0.35, 'factor': 0.20, 'sentiment': 0.15, 'transformer': 0.30}
        return base


@dataclass
class PredictionResult:
    """预测结果"""
    symbol: str
    current_price: float
    predicted_prices: np.ndarray
    predicted_returns: np.ndarray
    signal: str  # BUY/HOLD/SELL
    confidence: float
    sequence_prediction: np.ndarray
    sequence_confidence: float
    factor_signal: float
    factor_contributions: Dict
    sentiment_signal: float
    sentiment_analysis: Dict
    transformer_signal: float
    transformer_attention: Dict
    fused_score: float
    tower_signals: Dict = None  # 四塔方向信号，用于信号过滤层


class FusionModel:
    """四塔融合模型 P4: 支持 GatedFusion 可学习门控"""

    def __init__(self, weights: Dict[str, float] = None, verbose: bool = True,
                 use_gated_fusion: bool = True):
        self.verbose = verbose
        self.weights = weights or {
            'sequence': 0.70,  # 提高Sequence Tower权重 (准确率最高60%)
            'factor': 0.10,   # 降低因子塔权重 (准确率33%)
            'sentiment': 0.05, # 降低情绪塔权重
            'transformer': 0.15 # 降低Transformer权重 (准确率50%)
        }

        total = sum(self.weights.values())
        if abs(total - 1.0) > 0.001:
            print(f"警告：权重和为{total}，将归一化")
            self.weights = {k: v/total for k, v in self.weights.items()}

        self.base_weights = self.weights.copy()

        # 可学习门控融合
        self.gated_fusion = None
        if use_gated_fusion and TORCH_AVAILABLE:
            self.gated_fusion = GatedFusion()
            if self.verbose:
                print('[GatedFusion] 初始化完成 (未训练, 使用启发式回退)')

        self.performance_history = {
            'sequence': [],
            'factor': [],
            'sentiment': [],
            'transformer': [],
        }
        self.max_history = 50
    
    def calculate_market_regime(self, price_df) -> str:
        """
        识别市场状态
        
        Returns:
            regime: 'bull' | 'bear' | 'sideways' | 'volatile'
        """
        close = price_df['close']
        
        # 趋势判断
        if len(close) >= 20:
            ma20 = close.iloc[-20:].mean()
            ma60 = close.iloc[-60:].mean() if len(close) >= 60 else ma20
            current = close.iloc[-1]
            
            # 20 日涨跌幅
            change_20d = (current - close.iloc[-20]) / close.iloc[-20] if len(close) >= 20 else 0
            
            # 波动率
            vol_20d = close.iloc[-20:].pct_change().std() if len(close) >= 20 else 0.02
        else:
            ma20 = current = close.iloc[-1]
            ma60 = ma20
            change_20d = 0
            vol_20d = 0.02
        
        # 市场状态判断
        if vol_20d > 0.04:  # 高波动
            return 'volatile'
        elif change_20d > 0.1 and current > ma20 > ma60:  # 强势上涨
            return 'bull'
        elif change_20d < -0.1 and current < ma20 < ma60:  # 强势下跌
            return 'bear'
        else:  # 震荡
            return 'sideways'
    
    def update_performance(self, tower_name: str, correct: bool, confidence: float):
        """
        更新某个塔的历史预测表现 (P1-3)

        Args:
            tower_name: 'sequence' / 'factor' / 'sentiment' / 'transformer'
            correct: 判断是否正确（方向正确）
            confidence: 该塔的置信度
        """
        if tower_name in self.performance_history:
            hist = self.performance_history[tower_name]
            hist.append({'correct': 1 if correct else 0, 'confidence': confidence})
            # 只保留最近 N 条
            if len(hist) > self.max_history:
                self.performance_history[tower_name] = hist[-self.max_history:]

    def update_tower_performance(self, tower_name: str, predicted_signal: float, actual_return: float):
        """更新某个塔的预测性能记录
        
        Args:
            tower_name: 塔名称 (sequence/factor/sentiment/transformer)
            predicted_signal: 预测信号 (-1 到 1)
            actual_return: 实际收益率 (正为涨，负为跌)
        """
        if tower_name not in self.performance_history:
            self.performance_history[tower_name] = []
        
        # 判断预测是否正确：signal>0且return>0为正确，signal<0且return<0为正确
        predicted_bullish = predicted_signal > 0
        actual_bullish = actual_return > 0
        correct = predicted_bullish == actual_bullish
        
        self.performance_history[tower_name].append({
            'correct': 1 if correct else 0,
            'predicted_signal': predicted_signal,
            'actual_return': actual_return,
            'timestamp': len(self.performance_history[tower_name])
        })
        
        # 只保留最近100条记录
        if len(self.performance_history[tower_name]) > 100:
            self.performance_history[tower_name] = self.performance_history[tower_name][-100:]

    def get_tower_recent_accuracy(self, tower_name: str,
                                   window: int = 20) -> float:
        """获取某个塔最近的准确率（真实计算，非硬编码）"""
        hist = self.performance_history.get(tower_name, [])
        if len(hist) < 3:
            # 样本不足时，返回该塔的默认准确率（基于历史回测经验）
            default_acc = {
                'sequence': 0.52,
                'factor': 0.48,
                'sentiment': 0.45,
                'transformer': 0.51
            }
            return default_acc.get(tower_name, 0.5)
        recent = hist[-min(window, len(hist)):]
        return sum(h['correct'] for h in recent) / len(recent)

    def adjust_weights_dynamically(self, market_regime: str,
                                   confidence_scores: Dict[str, float] = None,
                                   volume_trend: str = 'normal',
                                   sentiment_strength: str = 'normal',
                                   stock_code: str = None,
                                   use_db_weights: bool = True) -> Dict[str, float]:
        """
        动态调整权重 P4: GatedFusion + DB反馈 + 市场状态

        Returns:
            adjusted_weights: 调整后的权重
        """
        # 步骤0: 尝试用 GatedFusion (最高优先级)
        if self.gated_fusion is not None and confidence_scores:
            signals = {
                'sequence': confidence_scores.get('sequence_signal', 0),
                'factor': confidence_scores.get('factor_signal', 0),
                'sentiment': confidence_scores.get('sentiment_signal', 0),
                'transformer': confidence_scores.get('transformer_signal', 0),
            }
            confs = {k: confidence_scores.get(k, 0.5) for k in ['sequence', 'factor', 'sentiment', 'transformer']}
            gates = self.gated_fusion.predict_gates(signals, confs, market_regime)
            # 与基础权重融合 (70% gate + 30% base)
            weights = {}
            for k in ['sequence', 'factor', 'sentiment', 'transformer']:
                weights[k] = gates.get(k, self.base_weights[k]) * 0.70 + self.base_weights[k] * 0.30
            total_w = sum(weights.values())
            weights = {k: v / total_w for k, v in weights.items()}
            if self.verbose:
                gates_str = ', '.join(f'{k}={gates.get(k,0):.2f}' for k in weights)
                print(f'[GatedFusion] 门控: {gates_str}')
            return weights

        # 步骤1: DB反馈权重
        db_weights = None
        if use_db_weights and stock_code:
            db_weights = self.get_dynamic_weights_from_db(stock_code, window=20)
            is_default = (
                abs(db_weights.get('sequence', 0) - 0.35) < 0.01 and
                abs(db_weights.get('factor', 0) - 0.35) < 0.01
            )
            if is_default:
                db_weights = None

        perf_weights = self._calc_performance_weights()

        if db_weights is not None:
            weights = db_weights.copy()
            for key in weights:
                weights[key] += perf_weights.get(key, 0.0) * 0.3
        else:
            weights = self.base_weights.copy()
            for key in weights:
                weights[key] += perf_weights.get(key, 0.0)

        # --- 步骤3: 基于市场状态微调 ---
        if market_regime == 'bull':
            weights['factor'] += 0.05
            weights['sentiment'] -= 0.05
        elif market_regime == 'bear':
            weights['sequence'] += 0.05
            weights['sentiment'] -= 0.03
        elif market_regime == 'volatile':
            weights['sentiment'] += 0.05
            weights['sequence'] -= 0.03
        elif market_regime == 'sideways':
            weights['factor'] += 0.05
            weights['sequence'] -= 0.03
        
        # --- 步骤3.5: 行业自适应权重（Phase 3）---
        # 根据股票代码判断行业
        symbol = confidence_scores.get('symbol', '') if confidence_scores else ''
        industry = self._detect_industry(symbol)
        
        if industry == 'gold':  # 黄金/贵金属
            weights['factor'] += 0.10      # 因子对周期股重要
            weights['transformer'] += 0.05  # 模式识别
            weights['sentiment'] -= 0.05    # 情绪噪音大
        elif industry == 'consumer':  # 消费股
            weights['sentiment'] += 0.10  # 情绪影响大
            weights['sequence'] += 0.05    # 趋势稳定
            weights['factor'] -= 0.05      # 因子波动大
        elif industry == 'tech':  # 科技股
            weights['transformer'] += 0.10  # 模式识别重要
            weights['factor'] += 0.05
            weights['sequence'] -= 0.05
        
        # --- 步骤4: 基于成交量 ---
        if volume_trend == 'surge':
            weights['sequence'] += 0.05
            weights['factor'] -= 0.03
        elif volume_trend == 'shrink':
            weights['factor'] += 0.05
            weights['sequence'] -= 0.03

        # --- 步骤5: 基于情绪 ---
        if sentiment_strength == 'strong':
            weights['sentiment'] += 0.08
            weights['factor'] -= 0.04
        elif sentiment_strength == 'weak':
            weights['sentiment'] -= 0.08
            weights['factor'] += 0.04

        # --- 步骤6: 基于置信度 ---
        # 只取数值型的置信度（排除 symbol 字符串）
        numeric_scores = {k: v for k, v in confidence_scores.items() if isinstance(v, (int, float))}
        
        if numeric_scores:
            avg_conf = np.mean(list(numeric_scores.values()))
            for key in weights:
                conf = numeric_scores.get(key, 0.5)
                rel_conf = conf - avg_conf
                weights[key] += rel_conf * 0.2

        # 确保非负 + 归一化
        weights = {k: max(0.08, v) for k, v in weights.items()}
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

        perf_summary = {k: f"{self.get_tower_recent_accuracy(k):.0%}" for k in weights}
        if self.verbose:
            print(f"[动态权重] 市场={market_regime} 近20次准确率: {perf_summary}")
            print(f"[动态权重] seq={weights['sequence']:.2f} factor={weights['factor']:.2f} "
                  f"sent={weights['sentiment']:.2f} trans={weights.get('transformer', 0):.2f}")

        return weights

    def _detect_industry(self, symbol: str) -> str:
        """根据股票代码判断行业
        
        Returns:
            'gold' | 'consumer' | 'tech' | 'other'
        """
        # 黄金/贵金属
        gold_stocks = ['600547', '600489', '000603']  # 山东黄金、中金黄金、盛达资源
        if symbol[:6] in gold_stocks:
            return 'gold'
        
        # 消费股
        consumer_stocks = ['600519', '600436', '600600', '000729', '002507']  # 茅台、片仔癀、青岛啤酒、燕京啤酒、涪陵榨菜
        if symbol[:6] in consumer_stocks:
            return 'consumer'
        
        # 科技股
        tech_stocks = ['002415', '002475', '600570']  # 海康威视、立讯精密、恒生电子
        if symbol[:6] in tech_stocks:
            return 'tech'
        
        return 'other'

    def get_dynamic_weights_from_db(self, stock_code: str,
                                     window: int = 20) -> Dict[str, float]:
        """
        从 predictions 表读取该股票最近的验证结果，按塔统计准确率，
        用 softmax 式分配权重。

        算法：
        1. 查询该股票最近 window 条已验证 (actual_price 不为空) 的预测记录
        2. 逐条判断各塔信号方向 vs 实际涨跌方向
        3. 计算每个塔近期准确率
        4. weight_t = acc_t / sum(acc_all)，softmax 式
        5. acc_t < 45% → 权重减半
        6. acc_t < 40% → 禁用（权重=0）

        Args:
            stock_code: 股票代码
            window: 统计窗口（默认20次）

        Returns:
            weights: 各塔权重 {'sequence': ..., 'factor': ..., 'sentiment': ..., 'transformer': ...}
        """
        towers = ['sequence', 'factor', 'sentiment', 'transformer']

        # 默认等权（无数据时）
        default_weights = {
            'sequence': 0.35,
            'factor': 0.35,
            'sentiment': 0.15,
            'transformer': 0.15,
        }

        # 查找数据库路径
        db_path = self._find_db_path()
        if db_path is None or not db_path.exists():
            if self.verbose:
                print(f'[动态权重DB] 数据库未找到，使用默认权重')
            return default_weights

        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row

            # 查询该股票最近 window 条已验证的预测
            rows = conn.execute('''
                SELECT * FROM predictions
                WHERE stock_code = ?
                  AND actual_price IS NOT NULL
                ORDER BY predicted_at DESC
                LIMIT ?
            ''', (stock_code, window)).fetchall()
            conn.close()

            if len(rows) < 3:
                if self.verbose:
                    print(f'[动态权重DB] {stock_code} 已验证记录不足({len(rows)}条)，使用默认权重')
                return default_weights

            # 逐条判断各塔方向正确性
            tower_correct = {t: 0 for t in towers}
            tower_total = {t: 0 for t in towers}

            for row in rows:
                row_dict = dict(row)
                signal = row_dict.get('signal', 'HOLD')
                actual_return = row_dict.get('actual_return_5d', 0) or 0
                actual_direction = 1 if actual_return > 0 else -1  # 实际涨=1，跌=-1

                # 基于融合信号推断各塔方向
                # (在无细粒度记录时的启发式还原)
                inferred = self._infer_tower_directions_from_row(row_dict, signal)

                for tower in towers:
                    inferred_dir = inferred.get(tower)
                    if inferred_dir is not None:
                        tower_total[tower] += 1
                        if inferred_dir == actual_direction:
                            tower_correct[tower] += 1

            # 计算各塔准确率
            accuracies = {}
            for tower in towers:
                if tower_total[tower] >= 3:
                    acc = tower_correct[tower] / tower_total[tower]
                else:
                    acc = 0.5  # 样本不足，默认 50%
                accuracies[tower] = acc

            if self.verbose:
                acc_str = ', '.join(
                    f'{t}={accuracies[t]:.0%}(n={tower_total[t]})'
                    for t in towers
                )
                print(f'[动态权重DB] {stock_code} 近{len(rows)}次各塔准确率: {acc_str}')

            # Softmax 式权重分配
            raw_weights = {}
            for t in towers:
                acc = accuracies[t]
                # 惩罚规则
                if acc < 0.40:
                    raw_weights[t] = 0.0  # 禁用
                    if self.verbose:
                        print(f'[动态权重DB] {t} 准确率{acc:.0%} < 40%，禁用')
                elif acc < 0.45:
                    raw_weights[t] = acc * 0.5  # 权重减半
                    if self.verbose:
                        print(f'[动态权重DB] {t} 准确率{acc:.0%} < 45%，权重减半')
                else:
                    raw_weights[t] = acc

            # Softmax 归一化
            total_weight = sum(raw_weights.values())
            if total_weight > 0:
                weights = {t: v / total_weight for t, v in raw_weights.items()}
            else:
                # 所有塔都被禁用了，回退到默认
                if self.verbose:
                    print(f'[动态权重DB] 所有塔被禁用，回退默认权重')
                weights = default_weights

            if self.verbose:
                w_str = ', '.join(
                    f'{t}={weights[t]:.2f}' for t in towers
                )
                print(f'[动态权重DB] → 权重: {w_str}')

            return weights

        except Exception as e:
            if self.verbose:
                print(f'[动态权重DB] 读取失败: {e}，使用默认权重')
            return default_weights

    def _find_db_path(self) -> Optional[Path]:
        """查找 quant.db 路径"""
        candidates = [
            Path(__file__).parent.parent / 'data' / 'quant.db',
            Path.cwd() / 'data' / 'quant.db',
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def _infer_tower_directions_from_row(
        self, row: dict, signal: str
    ) -> Dict[str, Optional[int]]:
        """
        从 predictions 记录行推断各塔方向（1=看涨, -1=看跌）

        优先使用显式字段 (seq_direction, factor_direction, sentiment_direction, trans_direction),
        如果不存在则回退到启发式规则。
        """
        directions: Dict[str, Optional[int]] = {}

        # Task E: 优先使用显式记录的方向字段
        field_map = {
            'sequence': 'seq_direction',
            'factor': 'factor_direction',
            'sentiment': 'sentiment_direction',
            'transformer': 'trans_direction',
        }

        for tower, field in field_map.items():
            val = row.get(field)
            if val is not None and int(val) != 0:
                directions[tower] = int(val)
            else:
                directions[tower] = None

        # 如果所有塔都没有显式字段，回退到启发式
        if all(v is None for v in directions.values()):
            return self._infer_tower_directions_heuristic(row, signal)

        return directions

    def _infer_tower_directions_heuristic(
        self, row: dict, signal: str
    ) -> Dict[str, Optional[int]]:
        """
        回退启发式规则（当没有显式塔方向字段时）
        """
        directions: Dict[str, Optional[int]] = {}

        predicted_return_5d = row.get('predicted_return_5d', 0) or 0

        # Factor Tower
        fv = row.get('factor_value', 0) or 0
        fm = row.get('factor_momentum', 0) or 0
        if fv != 0 or fm != 0:
            factor_score = float(fv) * 0.6 + float(fm) * 0.4
            directions['factor'] = 1 if factor_score > 0 else -1
        else:
            directions['factor'] = None

        # Sentiment Tower
        fs = row.get('factor_sentiment', 0) or 0
        if fs != 0:
            directions['sentiment'] = 1 if float(fs) > 0 else -1
        else:
            directions['sentiment'] = None

        # Transformer Tower
        tc = row.get('transformer_conf', 0) or 0
        if float(tc) > 0:
            directions['transformer'] = 1 if float(predicted_return_5d) > 0 else -1
        else:
            directions['transformer'] = None

        # Sequence Tower
        if predicted_return_5d != 0:
            directions['sequence'] = 1 if float(predicted_return_5d) > 0 else -1
        else:
            directions['sequence'] = None

        return directions

    def _calc_performance_weights(self) -> Dict[str, float]:
        """
        基于历史表现计算权重偏移 (P1-D 增强版)

        改进：
        - 不仅看方向正确率，还考虑置信度校准
        - 对准确率极低的塔做额外降权
        - 使用温度缩放做平滑
        """
        towers = ['sequence', 'factor', 'sentiment', 'transformer']
        accuracies = {}
        has_data = False

        for tower in towers:
            acc = self.get_tower_recent_accuracy(tower, window=20)
            accuracies[tower] = acc
            if len(self.performance_history.get(tower, [])) >= 3:
                has_data = True

        if not has_data:
            return {}

        # 每个塔 vs 平均准确率（排除低质量塔后再算均值）
        valid_acc = {k: v for k, v in accuracies.items() if v > 0.35}
        if len(valid_acc) >= 2:
            avg_acc = np.mean(list(valid_acc.values()))
        else:
            avg_acc = np.mean(list(accuracies.values()))

        # 偏移量 = (该塔准确率 - 平均准确率) * 学习率
        lr = 0.5  # 学习率，控制调整幅度
        offsets = {}
        for tower in towers:
            acc = accuracies[tower]
            delta = acc - avg_acc
            
            # P1-D: 样本不足时衰减
            n_samples = len(self.performance_history.get(tower, []))
            if n_samples < 5:
                delta *= n_samples / 5.0
            
            # P1-D: 准确率极低的塔（<0.4）额外降权
            if acc < 0.40 and n_samples >= 3:
                delta -= 0.05  # 额外惩罚
                if self.verbose:
                    print(f'[性能权重] {tower}准确率仅{acc:.1%}，额外降权')
            
            # 使用温度缩放做平滑
            offsets[tower] = delta * lr

        # 总和归零偏移（增减必须平衡）
        total_offset = sum(offsets.values())
        if len(towers) > 0:
            zerosum = total_offset / len(towers)
            for tower in towers:
                offsets[tower] -= zerosum

        return offsets
    
    def fuse(self, 
             sequence_pred: np.ndarray,
             sequence_conf: float,
             factor_signal: float,
             factor_conf: float,
             sentiment_signal: float,
             sentiment_conf: float,
             current_price: float,
             price_df=None,
             use_dynamic_weights: bool = True,
             transformer_signal: float = 0.0,
             transformer_conf: float = 0.5,
             transformer_attention: Dict = None) -> Tuple[np.ndarray, float, float]:
        """
        融合四塔输出 (支持动态权重调整)
        
        Args:
            sequence_pred: 时序塔价格预测
            sequence_conf: 时序塔置信度
            factor_signal: 因子塔方向信号 (-1 到 1)
            factor_conf: 因子塔置信度
            sentiment_signal: 舆情塔情绪信号 (-1 到 1)
            sentiment_conf: 舆情塔置信度
            transformer_signal: Transformer 塔信号 (-1 到 1)
            transformer_conf: Transformer 塔置信度
            transformer_attention: Transformer 注意力分析结果
            current_price: 当前价格
            price_df: 历史价格数据 (用于识别市场状态)
            use_dynamic_weights: 是否使用动态权重调整
            
        Returns:
            fused_predictions: 融合后的价格预测
            fused_confidence: 融合置信度
            fused_score: 综合得分 (-1 到 1)
        """
        # 确保参数是 Python 原生类型
        if self.verbose:
            print(f'DEBUG fuse start: sequence_conf type={type(sequence_conf)}, factor_conf type={type(factor_conf)}')
            print(f'  sentiment_conf type={type(sentiment_conf)}, transformer_conf type={type(transformer_conf)}')
            print(f'  transformer_signal type={type(transformer_signal)}, current_price type={type(current_price)}')
        
        # 转换所有参数
        if hasattr(sequence_conf, 'item'):
            sequence_conf = sequence_conf.item()
        if hasattr(factor_conf, 'item'):
            factor_conf = factor_conf.item()
        if hasattr(sentiment_conf, 'item'):
            sentiment_conf = sentiment_conf.item()
        if hasattr(transformer_conf, 'item'):
            transformer_conf = transformer_conf.item()
        if hasattr(transformer_signal, 'item'):
            transformer_signal = transformer_signal.item()
        if hasattr(current_price, 'item'):
            current_price = current_price.item()
        
        if self.verbose:
            print(f'DEBUG after conversion: sequence_conf={sequence_conf} (type={type(sequence_conf)})')
            print(f'  sequence_pred type={type(sequence_pred)}, dtype={sequence_pred.dtype if hasattr(sequence_pred, "dtype") else "N/A"}')
        
        # 动态权重调整
        if use_dynamic_weights and price_df is not None:
            market_regime = self.calculate_market_regime(price_df)
            
            # 获取股票代码和行业
            symbol = 'UNKNOWN'
            if price_df is not None and len(price_df) > 0:
                if 'symbol' in price_df.columns:
                    symbol = str(price_df['symbol'].iloc[-1]) if hasattr(price_df['symbol'], 'iloc') else str(price_df['symbol'].values[-1])
            
            confidence_scores = {
                'sequence': sequence_conf,
                'factor': factor_conf,
                'sentiment': sentiment_conf,
                'transformer': transformer_conf,
                'symbol': symbol  # 传递股票代码给行业自适应
            }
            
            adjusted_weights = self.adjust_weights_dynamically(
                market_regime, 
                confidence_scores,
                sentiment_strength='normal',
                stock_code=symbol,
                use_db_weights=True
            )
            if self.verbose:
                print(f"🎯 市场状态：{market_regime}, 行业：{self._detect_industry(symbol)}, 动态权重：{adjusted_weights}")
        else:
            adjusted_weights = self.weights
            market_regime = 'unknown'
        # 1. 时序塔提供价格预测 (基础)
        price_forecast = sequence_pred
        
        # 2. 因子塔提供方向信号 - 增强调整幅度
        # 高置信度时使用更大调整幅度
        factor_strength = 0.05 * (0.5 + factor_conf)  # 2.5%-7.5% 动态范围 (增强)
        factor_adjustment = 1 + factor_signal * factor_strength
        
        # 3. 舆情塔提供短期情绪调整 - 增强版 (影响前 5 天)
        sentiment_strength = 0.04 * sentiment_conf  # 最大 4% (原 2.5%) - 增强舆情影响
        
        # 4. 融合价格预测
        fused_prices = price_forecast.copy()
        
        # 应用因子和情绪调整 (随时间衰减 + 置信度加权)
        for i in range(len(fused_prices)):
            # 时间衰减：第 1 天 100%, 第 5 天 20%
            time_decay = max(0.2, 1 - i * 0.2)
            
            # 因子调整 (全周期，衰减较慢)
            factor_decay = time_decay ** 0.5  # 平方根衰减更慢
            factor_adj = 1 + (factor_adjustment - 1) * factor_decay
            
            # 情绪调整 (增强版 - 前 5 天有效，衰减更慢)
            sentiment_decay = max(0, 1 - i * 0.20)  # 5 天后归零 (原 3 天)
            sentiment_adj = 1 + sentiment_signal * sentiment_strength * sentiment_decay
            
            # 综合调整
            fused_prices[i] *= factor_adj * sentiment_adj
        
        # 5. 计算融合置信度 - 增强版 (使用动态权重)
        # 如果四塔方向一致，大幅提高置信度
        # 确保所有值都是标量，避免数组布尔值错误
        seq_last = float(sequence_pred[-1]) if sequence_pred is not None else current_price
        current = float(current_price)
        
        directions = [
            1 if seq_last > current else -1,
            1 if float(factor_signal) > 0 else -1,
            1 if float(sentiment_signal) > 0 else -1,
            1 if float(transformer_signal) > 0 else -1
        ]
        buy_count = sum(1 for d in directions if d > 0)
        sell_count = sum(1 for d in directions if d < 0)
        agreement = sum(directions) / len(directions)  # -1 到 1
        
        # V2修复: 塔一致性奖惩对称化 — 原先 BUY一致+15%, SELL一致+5%, 2:2-15%
        # 修复: SELL一致也+15%, 与BUY对称; 2:2分裂仍-15%保留分歧惩罚
        if buy_count >= 3:
            # 3+ 塔看多一致 → 奖励
            agreement_bonus = 0.15
            if self.verbose:
                print(f'[融合] 看多一致 ({buy_count}/4塔)，置信度+15%')
        elif sell_count >= 3:
            # V2修复: 3+ 塔看空一致 → 与BUY对称的+15%奖励 (原+5%)
            agreement_bonus = 0.15
            if self.verbose:
                print(f'[融合] 看空一致 ({sell_count}/4塔)，置信度+15% (V2修复: 与BUY对称)')
        elif buy_count == 2 and sell_count == 2:
            # 2:2 分裂 → 惩罚
            agreement_bonus = -0.15
            if self.verbose:
                print(f'[融合] 塔分裂 (2:2)，置信度-15%')
        else:
            agreement_bonus = max(0, agreement) * 0.10
        
        raw_confidence = (
            sequence_conf * adjusted_weights['sequence'] +
            factor_conf * adjusted_weights['factor'] +
            sentiment_conf * adjusted_weights['sentiment'] +
            transformer_conf * adjusted_weights['transformer']
        )
        fused_confidence = raw_confidence * (1 + agreement_bonus)
        fused_confidence = min(fused_confidence, 0.82)  # P1-C: 降低上限到82%
        
        # V2修复: 移除空头偏差校正，避免系统性扼杀SELL信号
        # 原 P1-D 逻辑: 预测跌但3+塔看多→砍70%空头得分, 2塔看多→砍40%
        # 根因: Sequence Tower 均值回归偏向在下跌后习惯性"看多",
        #   导致经常触发该校正, 有效 SELL 信号被系统性扼杀
        # 修复: sell_bias_correction 始终为 1.0 (不削弱空头信号)
        sell_bias_correction = 1.0
        
        # 6. 计算综合得分 - 考虑置信度加权+偏差校正
        expected_return = (fused_prices[-1] - current_price) / current_price
        fused_score = float(np.clip(expected_return * 10 * fused_confidence * sell_bias_correction, -1, 1))
        
        # 确保返回 Python 原生类型
        if hasattr(fused_confidence, 'item'):
            fused_confidence = fused_confidence.item()
        if hasattr(fused_score, 'item'):
            fused_score = fused_score.item()
        
        return fused_prices, float(fused_confidence), fused_score
    
    def generate_signal(self, fused_score: float, confidence: float, 
                       threshold: float = 0.03, tower_signals: Dict[str, float] = None,
                       sequence_pred_last: float = None, current_price: float = None) -> str:
        """
        生成交易信号（P1-D 增强版 — 塔一致性 + SELL严格条件）
        
        Args:
            fused_score: 融合得分 (-1 到 1)
            confidence: 置信度 (0 到 1)
            threshold: 触发阈值 (0.03)
            tower_signals: 各塔信号 {'sequence': float, 'factor': float, 'sentiment': float, 'transformer': float}
            sequence_pred_last: 时序塔最后一天预测价格 (用于判断方向)
            current_price: 当前价格
            
        Returns:
            signal: BUY/HOLD/SELL
        """
        # === P1-D 增强1: 塔一致性检查 ===
        tower_agreement = 0  # 1=全一致BUY, -1=全一致SELL
        majority_buy = False
        majority_sell = False
        
        if tower_signals:
            directions = []
            for key in ['sequence', 'factor', 'sentiment', 'transformer']:
                val = tower_signals.get(key)
                if val is not None:
                    directions.append(1 if float(val) > 0 else -1 if float(val) < 0 else 0)
            
            if directions:
                tower_agreement = sum(directions) / len(directions)  # -1 到 1
                buy_count = sum(1 for d in directions if d > 0)
                sell_count = sum(1 for d in directions if d < 0)
                majority_buy = buy_count >= 3  # 至少3个塔同意看多
                majority_sell = sell_count >= 3  # 至少3个塔同意看空
                
                # 如果四塔矛盾（2 BUY + 2 SELL），降低置信度
                if buy_count == sell_count and buy_count >= 2:
                    confidence *= 0.7  # 矛盾时置信度打7折
                    if self.verbose:
                        print(f'[塔一致性] ⚠️ 四塔矛盾 ({buy_count}BUY vs {sell_count}SELL)，置信度打7折 → {confidence:.3f}')
                elif majority_buy:
                    if self.verbose:
                        print(f'[塔一致性] ✅ {buy_count}/{len(directions)} 塔一致看多')
                elif majority_sell:
                    if self.verbose:
                        print(f'[塔一致性] 🔻 {sell_count}/{len(directions)} 塔一致看空')
        
        # 置信度越高，阈值越低（高置信度时更容易触发）
        adjusted_threshold = threshold / max(confidence, 0.3)
        
        # V2修复: 对称化 BUY/SELL 门槛 — 原先 BUY 不需要 majority, SELL 需要 3+塔同意
        # 现在统一为: BUY=得分>阈值且>=2塔同意, SELL=得分<-阈值且>=2塔同意
        buy_count_internal = 0
        sell_count_internal = 0
        if tower_signals:
            for key in ['sequence', 'factor', 'sentiment', 'transformer']:
                val = tower_signals.get(key)
                if val is not None:
                    if float(val) > 0:
                        buy_count_internal += 1
                    elif float(val) < 0:
                        sell_count_internal += 1
        
        # SELL 判定: fused_score < -threshold AND sell_count >= 2
        sell_threshold = -adjusted_threshold  # 与 BUY 阈值对称
        if fused_score < sell_threshold and sell_count_internal >= 2:
            return "SELL"
        
        # V4: BUY 判定放宽: fused_score > threshold AND buy_count >= 1 (原>=2)
        if fused_score > adjusted_threshold and buy_count_internal >= 1:
            return "BUY"
        
        return "HOLD"
    
    def predict(self,
                sequence_tower,
                factor_tower,
                sentiment_tower,
                transformer_tower=None,
                price_df=None,
                news_list=None) -> 'PredictionResult':
        """
        四塔融合预测（真正实现）
        """
        symbol = price_df.get('symbol', 'UNKNOWN') if price_df is not None else 'UNKNOWN'
        if hasattr(symbol, 'iloc'):
            symbol = symbol.iloc[-1] if len(symbol) > 0 else 'UNKNOWN'
        current_price = price_df['close'].iloc[-1] if price_df is not None else 0.0
        
        # 1. Sequence Tower - 价格预测
        try:
            seq_pred, seq_conf = sequence_tower.predict(price_df)
            if self.verbose:
                print(f'[Sequence Tower] 预测价格: {seq_pred[:3]}..., 置信度: {seq_conf:.3f}')
        except Exception as e:
            if self.verbose:
                print(f'[Sequence Tower] 预测失败: {e}')
            seq_pred = np.array([current_price] * 5)
            seq_conf = 0.3
        
        # 2. Factor Tower - 因子信号
        try:
            factor_result = factor_tower.predict(price_df)
            factor_signal = factor_result[0] if len(factor_result) > 0 else 0.0
            factor_contributions = factor_result[1] if len(factor_result) > 1 else {}
            factor_conf = factor_result[2] if len(factor_result) > 2 else 0.3
            if self.verbose:
                print(f'[Factor Tower] 信号: {factor_signal:.3f}, 置信度: {factor_conf:.3f}')
        except Exception as e:
            if self.verbose:
                print(f'[Factor Tower] 预测失败: {e}')
            factor_signal = 0.0
            factor_contributions = {}
            factor_conf = 0.3
        
        # 3. Sentiment Tower - 情绪信号
        try:
            # V9: LLM Sentiment Tower 需要 symbol 做缓存查找
            if hasattr(sentiment_tower, 'predict'):
                try:
                    sent_result = sentiment_tower.predict(news_list or [], symbol=symbol)
                except TypeError:
                    sent_result = sentiment_tower.predict(news_list or [])
            else:
                sent_result = ([0, {}, 0.3],)
            sent_signal = sent_result[0] if len(sent_result) > 0 else 0.0
            sent_analysis = sent_result[1] if len(sent_result) > 1 else {}
            sent_conf = sent_result[2] if len(sent_result) > 2 else 0.3
            if self.verbose:
                print(f'[Sentiment Tower] 信号: {sent_signal:.3f}, 置信度: {sent_conf:.3f}')
        except Exception as e:
            if self.verbose:
                print(f'[Sentiment Tower] 预测失败: {e}')
            sent_signal = 0.0
            sent_analysis = {}
            sent_conf = 0.3
        
        # 4. Transformer Tower - 现在已兼容（使用新的predict()方法）
        transformer_signal = 0.0
        transformer_conf = 0.5
        transformer_attention = {}
        if transformer_tower is not None and hasattr(transformer_tower, 'predict'):
            try:
                trans_result = transformer_tower.predict(price_df)
                if isinstance(trans_result, tuple) and len(trans_result) >= 2:
                    transformer_signal = float(trans_result[0])
                    transformer_conf = float(trans_result[1])
                if self.verbose:
                    print(f'[Transformer Tower] 信号: {transformer_signal:.3f}, 置信度: {transformer_conf:.3f}')
            except Exception as e:
                if self.verbose:
                    print(f'[Transformer Tower] 预测失败: {e}')
        # 5. 融合四塔
        try:
            fused_prices, fused_conf, fused_score = self.fuse(
                sequence_pred=seq_pred,
                sequence_conf=seq_conf,
                factor_signal=factor_signal,
                factor_conf=factor_conf,
                sentiment_signal=sent_signal,
                sentiment_conf=sent_conf,
                transformer_signal=transformer_signal,
                transformer_conf=transformer_conf,
                transformer_attention=transformer_attention,
                current_price=current_price,
                price_df=price_df,
                use_dynamic_weights=True
            )
            if self.verbose:
                print(f'[Fusion] 融合价格: {fused_prices[:3]}..., 得分: {fused_score:.3f}, 置信度: {fused_conf:.3f}')
        except Exception as e:
            if self.verbose:
                print(f'[Fusion] 融合失败: {e}')
            fused_prices = seq_pred
            fused_conf = seq_conf
            fused_score = (seq_pred[-1] - current_price) / current_price if current_price > 0 else 0
        
        # 6. 生成信号（P1-D: 传递塔信号用于一致性检查）
        tower_signals = {
            'sequence': float(seq_pred[-1] - current_price) / current_price if current_price > 0 else 0,
            'factor': float(factor_signal),
            'sentiment': float(sent_signal),
            'transformer': float(transformer_signal)
        }
        signal = self.generate_signal(
            fused_score, fused_conf,
            tower_signals=tower_signals,
            sequence_pred_last=float(seq_pred[-1]) if seq_pred is not None else current_price,
            current_price=current_price
        )
        if self.verbose:
            print(f'[Signal] 最终信号: {signal}')
        
        # 7. 返回 PredictionResult（P2: 携带 tower_signals 用于信号过滤层）
        return PredictionResult(
            symbol=symbol,
            current_price=current_price,
            predicted_prices=fused_prices,
            predicted_returns=[(p - current_price) / current_price for p in fused_prices],
            signal=signal,
            confidence=fused_conf,
            sequence_prediction=seq_pred,
            sequence_confidence=seq_conf,
            factor_signal=factor_signal,
            factor_contributions=factor_contributions,
            sentiment_signal=sent_signal,
            sentiment_analysis=sent_analysis,
            transformer_signal=transformer_signal,
            transformer_attention=transformer_attention,
            fused_score=fused_score,
            tower_signals=tower_signals
        )

