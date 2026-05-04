"""
强化学习调仓引擎 - DQN自动交易决策
"""
import numpy as np
import pandas as pd
from collections import deque
import random
from typing import Dict, List, Optional
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class TradingEnv:
    """交易环境 - 强化学习的模拟环境"""

    def __init__(self, price_df: pd.DataFrame, initial_balance: float = 100000):
        self.price_df = price_df
        self.initial_balance = initial_balance
        self.reset()

    def reset(self):
        self.balance = self.initial_balance
        self.position = 0  # 持股数量
        self.step_idx = 60  # 从第60天开始
        self.max_steps = len(self.price_df) - 10
        self.total_pnl = 0
        self.trade_count = 0
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """状态：价格序列 + 持仓信息"""
        prices = self.price_df['close'].values
        idx = self.step_idx

        # 60天价格序列
        price_seq = prices[idx - 60:idx]
        price_norm = (price_seq - np.mean(price_seq)) / (np.std(price_seq) + 1e-8)

        # 技术指标
        ma5 = np.mean(prices[idx - 5:idx]) if idx >= 5 else prices[idx]
        ma20 = np.mean(prices[idx - 20:idx]) if idx >= 20 else prices[idx]
        current = prices[idx]

        # 状态向量
        state = np.concatenate([
            price_norm[-20:],  # 最近20天
            [self.balance / self.initial_balance],
            [self.position / 1000],  # 归一化
            [current / ma20 - 1],  # 位置
            [ma5 / ma20 - 1],  # 趋势
        ])
        return state

    def step(self, action: int):
        """
        执行动作
        action: 0=持有, 1=买入, 2=卖出
        Returns: (next_state, reward, done)
        """
        current_price = self.price_df['close'].values[self.step_idx]
        next_price = self.price_df['close'].values[self.step_idx + 1]

        reward = 0
        if action == 1:  # 买入
            buy_qty = int(self.balance * 0.3 / current_price)
            if buy_qty > 0:
                self.position += buy_qty
                self.balance -= buy_qty * current_price
                self.trade_count += 1
        elif action == 2:  # 卖出
            if self.position > 0:
                sell_qty = int(self.position * 0.5)
                self.balance += sell_qty * next_price
                self.position -= sell_qty
                self.trade_count += 1

        # 奖励 = 总资产变化率
        total_before = self.balance + self.position * current_price
        total_after = self.balance + self.position * next_price
        reward = (total_after - total_before) / self.initial_balance

        # 惩罚过多交易
        reward -= self.trade_count * 0.001

        self.step_idx += 1
        done = self.step_idx >= self.max_steps or self.balance < 1000

        return self._get_state(), reward, done

    def get_portfolio_value(self) -> float:
        current = self.price_df['close'].values[self.step_idx]
        return self.balance + self.position * current


class DQN(nn.Module):
    """深度Q网络"""

    def __init__(self, state_dim: int = 25, hidden_dim: int = 128, action_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """经验回放缓冲区"""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        state = np.array([b[0] for b in batch])
        action = np.array([b[1] for b in batch])
        reward = np.array([b[2] for b in batch])
        next_state = np.array([b[3] for b in batch])
        done = np.array([b[4] for b in batch])
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


class RLTradingAgent:
    """强化学习交易智能体"""

    def __init__(self, state_dim: int = 24, action_dim: int = 3):
        self.device = get_device()
        self.action_dim = action_dim

        self.policy_net = DQN(state_dim, action_dim=action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim=action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.001)
        self.memory = ReplayBuffer(10000)

        self.batch_size = 64
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.target_update = 10

        self.training_step = 0
        self.trained = False

    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        """选择动作"""
        if not eval_mode and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t)
            return int(q_values.argmax().item())

    def train_step(self):
        """训练一步"""
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # 当前Q值
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # 目标Q值
        next_q = self.target_net(next_states).max(1)[0].detach()
        target_q = rewards + (1 - dones) * self.gamma * next_q

        loss = nn.MSELoss()(current_q.squeeze(), target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # 更新epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.training_step += 1

        # 更新目标网络
        if self.training_step % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def train(self, price_df: pd.DataFrame, episodes: int = 100) -> Dict:
        """训练智能体"""
        env = TradingEnv(price_df)
        episode_rewards = []

        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            done = False

            while not done:
                action = self.select_action(state)
                next_state, reward, done = env.step(action)
                self.memory.push(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                self.train_step()

            episode_rewards.append(total_reward)

            if (episode + 1) % 20 == 0:
                avg_reward = np.mean(episode_rewards[-20:])
                print(f"  Episode {episode + 1}/{episodes}, Avg Reward: {avg_reward:.4f}, Epsilon: {self.epsilon:.3f}")

        self.trained = True
        final_value = env.get_portfolio_value()

        return {
            'status': 'success',
            'episodes': episodes,
            'avg_reward': float(np.mean(episode_rewards[-20:])),
            'final_portfolio': float(final_value),
            'total_return': float((final_value / env.initial_balance - 1) * 100),
        }

    def predict_action(self, state: np.ndarray) -> int:
        """预测动作 (评估模式)"""
        return self.select_action(state, eval_mode=True)


class RLPositionOptimizer:
    """强化学习仓位优化器 - 集成到现有系统"""

    def __init__(self):
        self.agent = None
        self.trained = False

    def optimize(self, symbol: str) -> Dict:
        """优化给定股票的交易策略"""
        from src.data_loader import DataLoader

        loader = DataLoader()
        df = loader.load_price_data(symbol, days=500)
        if df is None or len(df) < 100:
            return {'status': 'error', 'message': '数据不足'}

        self.agent = RLTradingAgent()
        result = self.agent.train(df, episodes=100)
        self.trained = True

        # 生成建议
        prices = df['close'].values
        current = prices[-1]
        state = self._get_current_state(df)

        action = self.agent.predict_action(state)
        action_map = {0: '持有', 1: '买入', 2: '卖出'}

        return {
            'status': 'success',
            'symbol': symbol,
            'rl_action': action_map.get(action, '持有'),
            'final_portfolio': result.get('final_portfolio', 0),
            'total_return': result.get('total_return', 0),
            'avg_reward': result.get('avg_reward', 0),
            'current_price': float(current),
        }

    def _get_current_state(self, df: pd.DataFrame) -> np.ndarray:
        prices = df['close'].values
        idx = len(prices) - 1
        price_seq = prices[idx - 60:idx]
        price_norm = (price_seq - np.mean(price_seq)) / (np.std(price_seq) + 1e-8)
        ma5 = np.mean(prices[idx - 5:idx]) if idx >= 5 else prices[idx]
        ma20 = np.mean(prices[idx - 20:idx]) if idx >= 20 else prices[idx]

        return np.concatenate([
            price_norm[-20:],
            [0.5],  # 当前现金比例
            [0.0],  # 当前持仓
            [prices[idx] / ma20 - 1],
            [ma5 / ma20 - 1],
        ])


if __name__ == '__main__':
    print("🤖 强化学习交易引擎测试")

    # 模拟数据
    np.random.seed(42)
    prices = np.cumsum(np.random.randn(300) * 1.5 + 0.01) + 100
    df = pd.DataFrame({'close': prices, 'open': prices * 0.99,
                       'high': prices * 1.01, 'low': prices * 0.99, 'volume': np.random.randint(1e6, 1e7, 300)})

    print(f"\n📈 DQN训练 ({len(df)}天数据)...")
    agent = RLTradingAgent()
    result = agent.train(df, episodes=60)
    print(f"  最终资产: ¥{result['final_portfolio']:,.0f}")
    print(f"  总收益: {result['total_return']:+.1f}%")

    print(f"\n🔄 仓位优化器测试")
    opt = RLPositionOptimizer()
    r = opt.optimize('600519.SH')
    print(f"  RL建议: {r.get('rl_action','?')} | 回测收益: {r.get('total_return',0):+.1f}%")
