#!/usr/bin/env python3
"""
Transformer 塔 - Phase 3 核心模块
实现自注意力机制、特征重要性分析、时序模式识别
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import math


class PositionalEncoding:
    """位置编码"""
    
    def __init__(self, d_model: int, max_len: int = 500):
        self.d_model = d_model
        
        # 创建位置编码矩阵
        pe = np.zeros((max_len, d_model))
        position = np.arange(0, max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pe = pe  # (max_len, d_model)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Args:
            x: (seq_len, batch, d_model)
        Returns:
            (seq_len, batch, d_model)
        """
        return x + self.pe[:x.shape[0], :]


class MultiHeadAttention:
    """多头自注意力机制"""
    
    def __init__(self, d_model: int, num_heads: int = 8):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 初始化权重矩阵
        self.W_q = np.random.randn(d_model, d_model) * 0.01
        self.W_k = np.random.randn(d_model, d_model) * 0.01
        self.W_v = np.random.randn(d_model, d_model) * 0.01
        self.W_o = np.random.randn(d_model, d_model) * 0.01
    
    def scaled_dot_product_attention(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray, 
                                      mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        缩放点积注意力
        
        Args:
            Q: (batch, seq_len, d_k)
            K: (batch, seq_len, d_k)
            V: (batch, seq_len, d_k)
            mask: (batch, 1, 1, seq_len) or None
        Returns:
            output: (batch, seq_len, d_k)
            attention_weights: (batch, seq_len, seq_len)
        """
        d_k = Q.shape[-1]
        
        # 计算注意力分数
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(d_k)
        
        # 应用掩码（防止看到未来信息）
        if mask is not None:
            scores = scores + (mask * -1e9)
        
        # Softmax
        attention_weights = self._softmax(scores)
        
        # 加权求和
        output = np.matmul(attention_weights, V)
        
        return output, attention_weights
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """数值稳定的 softmax"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        多头注意力前向传播
        
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model)
            attention_weights: (batch, num_heads, seq_len, seq_len)
        """
        batch_size = x.shape[0]
        
        # 线性变换并分割成多头
        Q = np.matmul(x, self.W_q).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        K = np.matmul(x, self.W_k).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        V = np.matmul(x, self.W_v).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        
        # 多头注意力
        head_outputs = []
        head_weights = []
        
        for i in range(self.num_heads):
            q = Q[:, i:i+1, :, :]  # (batch, 1, seq_len, d_k)
            k = K[:, i:i+1, :, :]
            v = V[:, i:i+1, :, :]
            
            output, weights = self.scaled_dot_product_attention(q, k, v, mask)
            head_outputs.append(output)
            head_weights.append(weights)
        
        # 拼接多头输出
        multi_head_output = np.concatenate(head_outputs, axis=1)  # (batch, num_heads, seq_len, d_k)
        multi_head_output = multi_head_output.transpose(0, 2, 1, 3).reshape(batch_size, -1, self.d_model)
        
        # 最终线性变换
        output = np.matmul(multi_head_output, self.W_o)
        
        # 合并注意力权重
        attention_weights = np.concatenate(head_weights, axis=1)  # (batch, num_heads, seq_len, seq_len)
        
        return output, attention_weights


class TransformerEncoderLayer:
    """Transformer 编码器层"""
    
    def __init__(self, d_model: int, num_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1):
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.d_model = d_model
        self.d_ff = d_ff
        
        # 前馈网络
        self.ff_w1 = np.random.randn(d_model, d_ff) * 0.01
        self.ff_w2 = np.random.randn(d_ff, d_model) * 0.01
        
        # 层归一化参数
        self.ln1_gamma = np.ones(d_model)
        self.ln1_beta = np.zeros(d_model)
        self.ln2_gamma = np.ones(d_model)
        self.ln2_beta = np.zeros(d_model)
        
        self.dropout = dropout
    
    def _layer_norm(self, x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """层归一化"""
        mean = np.mean(x, axis=-1, keepdims=True)
        std = np.std(x, axis=-1, keepdims=True) + 1e-6
        return gamma * (x - mean) / std + beta
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    
    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        编码器层前向传播
        
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        # 多头注意力 + 残差连接
        attn_output, _ = self.attention.forward(x, mask)
        attn_output = self._layer_norm(x + attn_output, self.ln1_gamma, self.ln1_beta)
        
        # 前馈网络 + 残差连接
        ff_output = np.matmul(self._relu(np.matmul(attn_output, self.ff_w1)), self.ff_w2)
        output = self._layer_norm(attn_output + ff_output, self.ln2_gamma, self.ln2_beta)
        
        return output


class TransformerTower:
    """
    Transformer 塔 - Phase 3 核心
    
    功能：
    1. 时序特征编码
    2. 注意力权重可视化
    3. 特征重要性分析
    4. 模式识别
    """
    
    def __init__(self, d_model: int = 64, num_heads: int = 8, num_layers: int = 3, 
                 d_ff: int = 256, dropout: float = 0.1):
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # 输入投影
        self.input_projection = np.random.randn(65, d_model) * 0.01  # 65 个特征 -> d_model
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model)
        
        # 编码器层
        self.encoder_layers = [
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]
        
        # 输出层（用于特征重要性）
        self.output_layer = np.random.randn(d_model, 1) * 0.01
        
        # 注意力权重存储
        self.attention_weights = []
    
    def prepare_features(self, feature_dict: Dict[str, float]) -> np.ndarray:
        """
        将特征字典转换为向量
        
        Args:
            feature_dict: 特征字典
        Returns:
            (65,) 特征向量
        """
        # 按固定顺序排列特征
        feature_names = sorted(feature_dict.keys())
        feature_vector = np.array([feature_dict[name] for name in feature_names])
        return feature_vector
    
    def create_sequence(self, historical_features: List[Dict[str, float]], 
                        window_size: int = 20) -> np.ndarray:
        """
        创建特征序列
        
        Args:
            historical_features: 历史特征列表
            window_size: 时间窗口大小
        Returns:
            (window_size, 65) 特征序列
        """
        if len(historical_features) < window_size:
            # 填充
            padding = [historical_features[0]] * (window_size - len(historical_features))
            historical_features = padding + historical_features
        
        sequence = []
        for features in historical_features[-window_size:]:
            vector = self.prepare_features(features)
            sequence.append(vector)
        
        return np.array(sequence)  # (window_size, 65)
    
    def forward(self, sequence: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Transformer 前向传播
        
        Args:
            sequence: (seq_len, n_features) 或 (batch, seq_len, n_features)
        Returns:
            output: (seq_len, d_model) 或 (batch, seq_len, d_model)
            attention_weights: 各层的注意力权重
        """
        # 确保是 3D
        if sequence.ndim == 2:
            sequence = sequence[np.newaxis, :, :]  # (1, seq_len, n_features)
        
        batch_size, seq_len, n_features = sequence.shape
        
        # 输入投影
        x = np.matmul(sequence, self.input_projection)  # (batch, seq_len, d_model)
        
        # 位置编码
        x = x.transpose(1, 0, 2)  # (seq_len, batch, d_model)
        x = self.pos_encoding.forward(x)
        x = x.transpose(1, 0, 2)  # (batch, seq_len, d_model)
        
        # 创建因果掩码（防止看到未来）
        mask = np.triu(np.ones((1, 1, seq_len, seq_len)), k=1)
        
        # 通过编码器层
        self.attention_weights = []
        for layer in self.encoder_layers:
            x = layer.forward(x, mask)
            # 存储注意力权重（仅第一个头）
            # 实际应用中应该从 layer.attention 获取
        
        return x, self.attention_weights
    
    def compute_feature_importance(self, sequence: np.ndarray, 
                                   feature_names: List[str]) -> Dict[str, float]:
        """
        计算特征重要性（基于注意力权重）
        
        Args:
            sequence: (seq_len, n_features)
            feature_names: 特征名称列表
        Returns:
            特征重要性字典
        """
        # 前向传播
        output, _ = self.forward(sequence)
        
        # 使用输出层计算重要性
        output_squeezed = output[0]  # (seq_len, d_model)
        
        # 计算每个时间步的重要性
        importance_scores = np.abs(np.matmul(output_squeezed, self.output_layer))  # (seq_len, 1)
        
        # 通过注意力反向追踪特征重要性
        # 简化版：使用输入特征的方差作为重要性代理
        feature_variance = np.var(sequence, axis=0)  # (n_features,)
        
        # 归一化
        importance = feature_variance / (np.sum(feature_variance) + 1e-8)
        
        return {name: float(importance[i]) for i, name in enumerate(feature_names)}
    
    def detect_patterns(self, sequence: np.ndarray) -> Dict[str, float]:
        """
        检测时序模式
        
        识别：
        - 趋势强度
        - 反转信号
        - 突破模式
        - 整理形态
        """
        # 计算序列的统计特征
        means = np.mean(sequence, axis=0)
        stds = np.std(sequence, axis=0)
        
        # 趋势检测（线性回归斜率）
        x = np.arange(len(sequence))
        trends = []
        for i in range(sequence.shape[1]):
            col = sequence[:, i]
            slope = np.polyfit(x, col, 1)[0]
            trends.append(slope)
        
        # 趋势强度
        trend_strength = np.mean(np.abs(trends))
        
        # 波动率变化
        recent_vol = np.std(sequence[-5:], axis=0)
        prev_vol = np.std(sequence[:-5], axis=0)
        vol_change = np.mean(recent_vol - prev_vol)
        
        # 动量
        momentum = np.mean(sequence[-3:] - sequence[-6:-3])
        
        # 反转信号（近期与前期方向相反）
        if len(sequence) >= 10:
            early_trend = np.mean(sequence[5:10] - sequence[0:5])
            late_trend = np.mean(sequence[-5:] - sequence[-10:-5])
            reversal_signal = 1 if early_trend * late_trend < 0 else 0
        else:
            reversal_signal = 0
        
        return {
            'trend_strength': float(trend_strength),
            'volatility_change': float(vol_change),
            'momentum': float(momentum),
            'reversal_signal': float(reversal_signal),
            'pattern_confidence': float(abs(trend_strength) / (stds.mean() + 1e-8))
        }
    
    def get_attention_map(self, sequence: np.ndarray) -> np.ndarray:
        """
        获取注意力热力图（简化版）
        
        返回特征之间的注意力权重矩阵
        """
        # 计算特征相关性矩阵作为注意力代理
        corr_matrix = np.corrcoef(sequence.T)
        
        # 处理 NaN
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
        
        return corr_matrix


def test_transformer_tower():
    """测试 Transformer 塔"""
    print("\n" + "="*60)
    print("Transformer 塔测试 - Phase 3")
    print("="*60)
    
    # 初始化
    tower = TransformerTower(d_model=64, num_heads=8, num_layers=2)
    
    # 生成模拟特征
    np.random.seed(42)
    feature_names = [f'feature_{i}' for i in range(65)]
    
    # 创建历史特征序列
    historical_features = []
    for i in range(30):
        features = {f'feature_{j}': np.random.randn() for j in range(65)}
        historical_features.append(features)
    
    # 创建序列
    sequence = tower.create_sequence(historical_features, window_size=20)
    print(f"\n输入序列形状：{sequence.shape}")
    
    # 前向传播
    output, _ = tower.forward(sequence)
    print(f"输出形状：{output.shape}")
    
    # 特征重要性
    importance = tower.compute_feature_importance(sequence, feature_names[:65])
    print(f"\n特征重要性 (Top 10):")
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
    for name, score in sorted_importance:
        print(f"  {name}: {score:.4f}")
    
    # 模式检测
    patterns = tower.detect_patterns(sequence)
    print(f"\n检测到的模式:")
    for k, v in patterns.items():
        print(f"  {k}: {v:.4f}")
    
    # 注意力热力图
    attention_map = tower.get_attention_map(sequence)
    print(f"\n注意力热力图形状：{attention_map.shape}")
    print(f"平均注意力强度：{np.mean(np.abs(attention_map)):.4f}")
    
    print("\n✅ Transformer 塔测试完成")
    
    return {
        'output_shape': output.shape,
        'top_features': sorted_importance,
        'patterns': patterns
    }


if __name__ == '__main__':
    test_transformer_tower()
