"""
GNN 图神经网络 - 股票关联关系建模
基于PyTorch实现的轻量级GNN，无需PyTorch Geometric
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class StockGraph:
    """股票关联图构建"""

    def __init__(self):
        self.sectors = self._load_sectors()
        self.corr_matrix = None
        self.node_features = None
        self.edge_index = None
        self.stock_list = []

    def _load_sectors(self) -> Dict:
        path = Path(__file__).parent.parent.parent / 'stock_pool.json'
        if not path.exists():
            return {}
        with open(path) as f:
            pool = json.load(f).get('watchlist', [])
        sectors = {}
        for s in pool:
            code = s['symbol']
            sector = s.get('sector', '其他')
            if sector not in sectors:
                sectors[sector] = []
            sectors[sector].append(code)
        return sectors

    def build_from_prices(self, price_data: Dict[str, pd.DataFrame]) -> Dict:
        """
        从价格数据构建股票关联图
        price_data: { 'code': DataFrame with 'close' column }
        Returns: { 'num_nodes': int, 'num_edges': int, 'edge_index': tensor, 'features': tensor }
        """
        codes = list(price_data.keys())
        self.stock_list = codes
        n = len(codes)

        if n < 2:
            return {'num_nodes': n, 'num_edges': 0}

        # 构建价格收益率矩阵
        returns = []
        valid_codes = []
        for code in codes:
            df = price_data[code]
            if df is None or len(df) < 30:
                continue
            close = df['close'].values if 'close' in df.columns else df.iloc[:, 1].values
            ret = np.diff(np.log(close[-60:]))  # 60日对数收益率
            returns.append(ret)
            valid_codes.append(code)

        if len(valid_codes) < 2:
            return {'num_nodes': len(valid_codes), 'num_edges': 0}

        # 计算相关性矩阵
        ret_matrix = np.vstack(returns)  # (n_stocks, n_days)
        self.corr_matrix = np.corrcoef(ret_matrix)  # (n_stocks, n_stocks)

        # 构建边 (相关性 > 0.6 或 < -0.4)
        edges = []
        edge_weights = []
        for i in range(len(valid_codes)):
            for j in range(i + 1, len(valid_codes)):
                corr = self.corr_matrix[i, j]
                if abs(corr) > 0.5:  # 显著相关
                    edges.append([i, j])
                    edges.append([j, i])
                    edge_weights.append(corr)
                    edge_weights.append(corr)

        # 节点特征 (每个股票的技术指标)
        features = []
        for code in valid_codes:
            df = price_data[code]
            close = df['close'].values if 'close' in df.columns else df.iloc[:, 1].values

            # 特征：收益率、波动率、动量、RSI等
            feat = [
                float(np.mean(close[-5:]) / np.mean(close[-20:]) - 1) if len(close) >= 20 else 0,  # 短期趋势
                float(np.mean(close[-20:]) / np.mean(close[-60:]) - 1) if len(close) >= 60 else 0,  # 中期趋势
                float(np.std(close[-20:]) / np.mean(close[-20:])) if len(close) >= 20 else 0,  # 波动率
                float((close[-1] / np.mean(close[-20:]) - 1)) if len(close) >= 20 else 0,  # 当前位置
                float(np.sum(np.diff(close[-5:]) > 0) / 5) if len(close) >= 5 else 0,  # 5日上涨比例
            ]
            features.append(feat)

        self.node_features = torch.FloatTensor(features)
        if edges:
            self.edge_index = torch.LongTensor(edges).t().contiguous()
        else:
            self.edge_index = torch.zeros((2, 1), dtype=torch.long)

        self.stock_list = valid_codes

        return {
            'num_nodes': len(valid_codes),
            'num_edges': len(edges) // 2,
            'total_stocks': n,
        }

    def get_sector_adj_matrix(self) -> torch.Tensor:
        """基于行业归属的邻接矩阵"""
        n = len(self.stock_list)
        adj = torch.eye(n)

        code_to_idx = {code: i for i, code in enumerate(self.stock_list)}

        for sector, codes in self.sectors.items():
            indices = [code_to_idx.get(c) for c in codes if c in code_to_idx]
            for i in indices:
                for j in indices:
                    if i != j:
                        adj[i, j] = 1.0

        return adj


class SimpleGNN(nn.Module):
    """轻量级GNN - 消息传递神经网络"""

    def __init__(self, input_dim: int = 5, hidden_dim: int = 32, output_dim: int = 8):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.message_layer = nn.Linear(hidden_dim, hidden_dim)
        self.update_layer = nn.Linear(hidden_dim * 2, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: (n_nodes, input_dim) 节点特征
        adj: (n_nodes, n_nodes) 邻接矩阵
        Returns: (n_nodes, output_dim) 节点嵌入
        """
        # 输入投影
        h = self.relu(self.input_proj(x))  # (n, hidden)

        # 消息传递 (简化的GCN)
        neighbor_agg = adj @ h  # (n, hidden) 邻居消息聚合
        neighbor_agg = self.message_layer(neighbor_agg)

        # 更新节点状态 (拼接自身+邻居)
        h_updated = torch.cat([h, neighbor_agg], dim=1)
        h = self.relu(self.update_layer(h_updated))
        h = self.dropout(h)

        # 输出嵌入
        embedding = self.output_layer(h)
        return embedding


class GNNAnalyzer:
    """GNN分析器 - 生成股票嵌入用于预测"""

    def __init__(self):
        self.device = get_device()
        self.graph = StockGraph()
        self.model = None
        self.embeddings = None

    def train(self, price_data: Dict[str, pd.DataFrame], epochs: int = 100) -> Dict:
        """训练GNN生成股票嵌入"""
        # 构建图
        graph_info = self.graph.build_from_prices(price_data)
        if graph_info['num_nodes'] < 3:
            return {'status': 'error', 'message': '节点不足'}

        # 初始化模型
        input_dim = self.graph.node_features.shape[1]
        self.model = SimpleGNN(input_dim=input_dim).to(self.device)

        # 邻接矩阵
        adj = self.graph.get_sector_adj_matrix().to(self.device)
        x = self.graph.node_features.to(self.device)

        # 自监督训练：重构邻接矩阵
        optimizer = optim.Adam(self.model.parameters(), lr=0.01)

        losses = []
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()

            embeddings = self.model(x, adj)  # (n, output_dim)

            # 解码：内积→相似度
            sim = embeddings @ embeddings.t()  # (n, n)
            sim = torch.sigmoid(sim)

            # 损失：重构误差
            loss = nn.MSELoss()(sim, adj)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        self.embeddings = self.model(x, adj).detach().cpu().numpy()

        return {
            'status': 'success',
            'nodes': graph_info['num_nodes'],
            'edges': graph_info['num_edges'],
            'final_loss': losses[-1],
            'embedding_dim': self.embeddings.shape[1],
        }

    def predict_sector_rotation(self) -> Dict:
        """基于GNN嵌入预测行业轮动"""
        if self.embeddings is None or not self.graph.stock_list:
            return {'status': 'error', 'message': '未训练'}

        # 行业中心嵌入
        sector_centers = {}
        for sector, codes in self.graph.sectors.items():
            indices = [i for i, c in enumerate(self.graph.stock_list) if c in codes]
            if indices:
                sector_centers[sector] = np.mean(self.embeddings[indices], axis=0)

        # 计算行业间距离
        sectors = list(sector_centers.keys())
        distances = {}
        for i, s1 in enumerate(sectors):
            for j, s2 in enumerate(sectors):
                if i < j:
                    dist = np.linalg.norm(sector_centers[s1] - sector_centers[s2])
                    distances[f'{s1}_{s2}'] = round(float(dist), 3)

        # 最近邻行业（可能发生轮动）
        sorted_dist = sorted(distances.items(), key=lambda x: x[1])

        return {
            'status': 'success',
            'sectors_analyzed': len(sectors),
            'closest_sectors': sorted_dist[:5],
            'far_sectors': sorted_dist[-5:],
            'top_cluster': sorted_dist[0] if sorted_dist else [],
        }


if __name__ == '__main__':
    print("🧠 GNN 图神经网络测试")
    print(f"  设备: {get_device()}")

    # 模拟数据
    from src.data_loader import DataLoader
    loader = DataLoader()

    # 获取几只股票数据
    symbols = ['600519.SH', '000858.SZ', '601318.SH', '600036.SH',
               '300750.SZ', '002594.SZ', '600276.SH', '000333.SZ']
    price_data = {}
    for s in symbols:
        df = loader.load_price_data(s, days=100)
        if df is not None:
            price_data[s] = df

    analyzer = GNNAnalyzer()
    result = analyzer.train(price_data)
    print(f"  图: {result.get('nodes',0)}节点, {result.get('edges',0)}边")
    print(f"  Loss: {result.get('final_loss',0):.4f}")

    rotation = analyzer.predict_sector_rotation()
    print(f"  行业分析: {rotation.get('sectors_analyzed',0)}个行业")
    for pair in rotation.get('closest_sectors', [])[:3]:
        print(f"    近邻: {pair[0].replace('_',' → ')} = {pair[1]}")
