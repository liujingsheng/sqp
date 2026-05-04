#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版三塔融合模型
支持多周期输入、注意力机制、情绪融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple


class EnhancedFusionModel(nn.Module):
    """增强版三塔融合模型
    
    架构：
    - Sequence Tower: 多周期 K 线序列 (LSTM + Attention)
    - Factor Tower: 技术特征 + 情绪特征 (MLP)
    - Sentiment Tower: 情绪信号融合
    - Fusion Layer: 注意力融合 + 预测头
    """
    
    def __init__(self, 
                 seq_input_dim: int = 6,      # K 线特征维度 (OHLCV + turnover)
                 seq_hidden_dim: int = 128,    # 序列塔隐藏层
                 seq_num_layers: int = 3,      # LSTM 层数
                 factor_input_dim: int = 100,  # 特征塔输入维度
                 factor_hidden_dim: int = 64,  # 特征塔隐藏层
                 sentiment_dim: int = 10,      # 情绪塔维度
                 fusion_hidden_dim: int = 128, # 融合层隐藏层
                 output_dim: int = 1,          # 输出维度
                 dropout: float = 0.3,         # Dropout 率
                 ):
        super().__init__()
        
        self.seq_hidden_dim = seq_hidden_dim
        self.num_layers = seq_num_layers
        
        # ==================== Sequence Tower (多周期) ====================
        # 1 分钟 K 线塔
        self.seq_1m_lstm = nn.LSTM(
            input_size=seq_input_dim,
            hidden_size=seq_hidden_dim,
            num_layers=seq_num_layers,
            batch_first=True,
            dropout=dropout if seq_num_layers > 1 else 0,
            bidirectional=True
        )
        
        # 5 分钟 K 线塔
        self.seq_5m_lstm = nn.LSTM(
            input_size=seq_input_dim,
            hidden_size=seq_hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        # 日线塔
        self.seq_d_lstm = nn.LSTM(
            input_size=seq_input_dim,
            hidden_size=seq_hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        # 注意力机制
        self.seq_attention = nn.MultiheadAttention(
            embed_dim=seq_hidden_dim * 2,  # bidirectional
            num_heads=8,
            dropout=dropout
        )
        
        # ==================== Factor Tower ====================
        self.factor_tower = nn.Sequential(
            nn.Linear(factor_input_dim, factor_hidden_dim * 2),
            nn.LayerNorm(factor_hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(factor_hidden_dim * 2, factor_hidden_dim),
            nn.LayerNorm(factor_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(factor_hidden_dim, factor_hidden_dim // 2),
            nn.LayerNorm(factor_hidden_dim // 2),
            nn.GELU(),
        )
        
        # ==================== Sentiment Tower ====================
        self.sentiment_tower = nn.Sequential(
            nn.Linear(sentiment_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.GELU(),
        )
        
        # ==================== Fusion Layer ====================
        # 融合所有塔的输出
        fusion_input_dim = (
            seq_hidden_dim * 2 +           # 1m sequence (bidirectional)
            seq_hidden_dim +               # 5m sequence
            seq_hidden_dim +               # daily sequence
            factor_hidden_dim // 2 +       # factor tower
            16                             # sentiment tower
        )
        
        self.fusion_tower = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.LayerNorm(fusion_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # ==================== Prediction Heads ====================
        # 多步预测头
        self.pred_1d = nn.Linear(fusion_hidden_dim // 2, output_dim)
        self.pred_5d = nn.Linear(fusion_hidden_dim // 2, output_dim)
        self.pred_10d = nn.Linear(fusion_hidden_dim // 2, output_dim)
        
        # 方向分类头（辅助任务）
        self.direction_head = nn.Linear(fusion_hidden_dim // 2, 3)  # 涨/平/跌
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(self, 
                seq_1m: torch.Tensor,      # [batch, seq_len_1m, 6]
                seq_5m: torch.Tensor,      # [batch, seq_len_5m, 6]
                seq_d: torch.Tensor,       # [batch, seq_len_d, 6]
                factors: torch.Tensor,     # [batch, factor_dim]
                sentiment: torch.Tensor,   # [batch, sentiment_dim]
                return_features: bool = False
                ) -> Dict:
        """前向传播
        
        Args:
            seq_1m: 1 分钟 K 线序列
            seq_5m: 5 分钟 K 线序列
            seq_d: 日线序列
            factors: 技术特征向量
            sentiment: 情绪特征向量
            return_features: 是否返回中间特征
        
        Returns:
            {
                'pred_1d': 1 天预测,
                'pred_5d': 5 天预测,
                'pred_10d': 10 天预测,
                'direction': 方向预测,
                'features': 融合特征 (可选)
            }
        """
        batch_size = seq_1m.size(0)
        
        # ==================== Sequence Tower ====================
        # 1 分钟塔
        seq_1m_out, (h_1m, c_1m) = self.seq_1m_lstm(seq_1m)
        # 注意力聚合
        seq_1m_attn, _ = self.seq_attention(
            seq_1m_out, seq_1m_out, seq_1m_out
        )
        seq_1m_feat = seq_1m_attn.mean(dim=1)  # [batch, hidden*2]
        
        # 5 分钟塔
        seq_5m_out, _ = self.seq_5m_lstm(seq_5m)
        seq_5m_feat = seq_5m_out.mean(dim=1)  # [batch, hidden]
        
        # 日线塔
        seq_d_out, _ = self.seq_d_lstm(seq_d)
        seq_d_feat = seq_d_out.mean(dim=1)  # [batch, hidden]
        
        # ==================== Factor Tower ====================
        factor_feat = self.factor_tower(factors)
        
        # ==================== Sentiment Tower ====================
        sentiment_feat = self.sentiment_tower(sentiment)
        
        # ==================== Fusion ====================
        fused = torch.cat([
            seq_1m_feat,
            seq_5m_feat,
            seq_d_feat,
            factor_feat,
            sentiment_feat
        ], dim=1)
        
        fusion_feat = self.fusion_tower(fused)
        
        # ==================== Predictions ====================
        pred_1d = self.pred_1d(fusion_feat)
        pred_5d = self.pred_5d(fusion_feat)
        pred_10d = self.pred_10d(fusion_feat)
        
        direction = self.direction_head(fusion_feat)
        
        result = {
            'pred_1d': pred_1d,
            'pred_5d': pred_5d,
            'pred_10d': pred_10d,
            'direction': direction,
        }
        
        if return_features:
            result['features'] = fusion_feat
        
        return result
    
    def predict_single(self, 
                       seq_1m: np.ndarray,
                       seq_5m: np.ndarray,
                       seq_d: np.ndarray,
                       factors: np.ndarray,
                       sentiment: np.ndarray,
                       device: str = 'cpu'
                       ) -> Dict:
        """单样本预测
        
        Args:
            seq_1m: 1 分钟 K 线 [seq_len, 6]
            seq_5m: 5 分钟 K 线 [seq_len, 6]
            seq_d: 日线 [seq_len, 6]
            factors: 特征向量 [factor_dim]
            sentiment: 情绪向量 [sentiment_dim]
            device: 计算设备
        
        Returns:
            预测结果字典
        """
        self.eval()
        
        with torch.no_grad():
            # 转换为 Tensor
            seq_1m_t = torch.FloatTensor(seq_1m).unsqueeze(0).to(device)
            seq_5m_t = torch.FloatTensor(seq_5m).unsqueeze(0).to(device)
            seq_d_t = torch.FloatTensor(seq_d).unsqueeze(0).to(device)
            factors_t = torch.FloatTensor(factors).unsqueeze(0).to(device)
            sentiment_t = torch.FloatTensor(sentiment).unsqueeze(0).to(device)
            
            # 前向传播
            output = self.forward(
                seq_1m_t, seq_5m_t, seq_d_t, factors_t, sentiment_t
            )
            
            # 提取结果
            result = {
                'pred_1d': output['pred_1d'].cpu().numpy()[0, 0],
                'pred_5d': output['pred_5d'].cpu().numpy()[0, 0],
                'pred_10d': output['pred_10d'].cpu().numpy()[0, 0],
                'direction_probs': F.softmax(output['direction'], dim=1).cpu().numpy()[0],
            }
            
            # 方向标签
            dir_labels = ['bearish', 'neutral', 'bullish']
            result['direction'] = dir_labels[np.argmax(result['direction_probs'])]
            
            return result


class SimpleFusionModel(nn.Module):
    """简化版融合模型（用于无 GPU 环境或快速测试）"""
    
    def __init__(self,
                 input_dim: int = 150,
                 hidden_dim: int = 128,
                 output_dim: int = 1,
                 dropout: float = 0.3):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
        )
        
        self.pred_1d = nn.Linear(hidden_dim // 4, output_dim)
        self.pred_5d = nn.Linear(hidden_dim // 4, output_dim)
        self.direction = nn.Linear(hidden_dim // 4, 3)
    
    def forward(self, x: torch.Tensor) -> Dict:
        feat = self.model(x)
        return {
            'pred_1d': self.pred_1d(feat),
            'pred_5d': self.pred_5d(feat),
            'direction': self.direction(feat),
        }


if __name__ == '__main__':
    # 测试模型
    model = EnhancedFusionModel()
    
    # 模拟输入
    batch_size = 4
    seq_1m = torch.randn(batch_size, 60, 6)   # 60 条 1 分钟 K 线
    seq_5m = torch.randn(batch_size, 48, 6)   # 48 条 5 分钟 K 线
    seq_d = torch.randn(batch_size, 60, 6)    # 60 条日线
    factors = torch.randn(batch_size, 100)    # 100 维特征
    sentiment = torch.randn(batch_size, 10)   # 10 维情绪
    
    output = model(seq_1m, seq_5m, seq_d, factors, sentiment)
    
    print("=== 模型输出测试 ===")
    print(f"1 天预测形状：{output['pred_1d'].shape}")
    print(f"5 天预测形状：{output['pred_5d'].shape}")
    print(f"10 天预测形状：{output['pred_10d'].shape}")
    print(f"方向预测形状：{output['direction'].shape}")
    
    # 参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量：{total_params:,}")
    print(f"可训练参数量：{trainable_params:,}")
