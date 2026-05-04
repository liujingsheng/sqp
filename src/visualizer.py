"""
可视化模块 - K 线图 + 预测曲线 + 舆情指标
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import os

# 获取股票名称
def get_stock_name(symbol: str) -> str:
    """
    根据股票代码获取公司名称
    
    Args:
        symbol: 股票代码 (如 600519.SH)
        
    Returns:
        公司名称
    """
    # 常见股票名称映射（避免网络请求）
    stock_names = {
        '600519': '贵州茅台',
        '000858': '五粮液',
        '000568': '泸州老窖',
        '300750': '宁德时代',
        '301308': '江波龙',
        '601318': '中国平安',
        '600036': '招商银行',
        '000333': '美的集团',
        '600276': '恒瑞医药',
        '002594': '比亚迪',
    }
    
    if symbol.endswith('.SH') or symbol.endswith('.SZ'):
        stock_code = symbol.split('.')[0]
        name = stock_names.get(stock_code, None)
        if name:
            return name
    
    # 尝试通过网络获取（备用方案）
    try:
        import akshare as ak
        if symbol.endswith('.SH') or symbol.endswith('.SZ'):
            stock_code = symbol.split('.')[0]
            df = ak.stock_individual_info_em(symbol=stock_code)
            name_row = df[df['item'] == '公司名称']
            if len(name_row) > 0:
                return name_row['value'].iloc[0]
    except Exception:
        pass
    
    return symbol

# matplotlib 作为可选依赖
try:
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.pyplot import figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None


class StockVisualizer:
    """股票可视化工具"""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        if not MATPLOTLIB_AVAILABLE:
            print("⚠️  警告：matplotlib 未安装，可视化功能将被禁用")
            return
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def plot_kline_with_prediction(self, 
                                    dates: List[datetime],
                                    close_prices: List[float],
                                    predicted_prices: Optional[List[float]] = None,
                                    predicted_dates: Optional[List[datetime]] = None,
                                    sentiment_scores: Optional[List[float]] = None,
                                    symbol: str = "Unknown",
                                    save_name: str = "kline_prediction.png") -> str:
        """
        绘制 K 线图（简化版，使用收盘价）+ 预测曲线 + 舆情指标
        
        Args:
            dates: 日期列表
            close_prices: 收盘价列表
            predicted_prices: 预测价格列表（可选）
            predicted_dates: 预测日期列表（可选）
            sentiment_scores: 舆情得分列表（可选）
            symbol: 股票代码
            save_name: 保存文件名
            
        Returns:
            保存路径
        """
        if not MATPLOTLIB_AVAILABLE:
            print(f"📊 {symbol} 预测结果（文本模式）:")
            print(f"   最新价格：{close_prices[-1]:.2f}")
            if predicted_prices is not None and len(predicted_prices) > 0:
                # predicted_prices 是 2D 数组，取第一天的第一个预测值
                first_pred = float(predicted_prices[0].flatten()[0])
                print(f"   预测价格：{first_pred:.2f} (第 1 天)")
                if len(predicted_prices) > 1:
                    avg_pred = float(np.mean(predicted_prices))
                    print(f"   平均预测：{avg_pred:.2f}")
            return save_name
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), 
                                        gridspec_kw={'height_ratios': [3, 1]})
        
        # === 上图：价格和预测 ===
        # 获取股票名称
        stock_name = get_stock_name(symbol)
        
        # 历史价格
        ax1.plot(dates, close_prices, 'b-', linewidth=2, label='历史价格', marker='o', markersize=4)
        
        # 预测价格
        if predicted_prices is not None and predicted_dates is not None:
            # 预测部分用虚线
            ax1.plot(predicted_dates, predicted_prices, 'r--', linewidth=2, 
                    label='预测价格', marker='x', markersize=6)
            
            # 连接最后一个实际价格和第一个预测价格
            if len(predicted_dates) > 0:
                ax1.plot([dates[-1], predicted_dates[0]], 
                        [close_prices[-1], predicted_prices[0]], 
                        'b-', alpha=0.3)
        
        ax1.set_ylabel('价格', fontsize=12)
        ax1.set_title(f'{symbol} {stock_name} - 价格走势与预测', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # 格式化 x 轴日期
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # === 下图：舆情得分 ===
        if sentiment_scores is not None:
            colors = ['red' if s > 0 else 'green' if s < 0 else 'gray' for s in sentiment_scores]
            ax2.bar(dates, sentiment_scores, color=colors, alpha=0.6, width=0.8)
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax2.set_ylabel('舆情得分', fontsize=12)
            ax2.set_title('舆情情感指标', fontsize=12)
            ax2.set_ylim(-1.2, 1.2)
            ax2.grid(True, alpha=0.3)
            
            # 格式化 x 轴日期
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        else:
            ax2.text(0.5, 0.5, '无舆情数据', ha='center', va='center', 
                    transform=ax2.transAxes, fontsize=14, alpha=0.5)
            ax2.set_axis_off()
        
        plt.tight_layout()
        
        # 保存图片
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 图表已保存：{save_path}")
        return save_path
    
    def plot_sentiment_distribution(self, 
                                     sentiment_scores: List[float],
                                     dates: Optional[List[datetime]] = None,
                                     symbol: str = "Unknown",
                                     save_name: str = "sentiment_dist.png") -> str:
        """
        绘制舆情得分分布图
        
        Args:
            sentiment_scores: 舆情得分列表
            dates: 日期列表（可选）
            symbol: 股票代码
            save_name: 保存文件名
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # === 左图：得分分布直方图 ===
        ax1.hist(sentiment_scores, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='中性线')
        ax1.set_xlabel('舆情得分')
        ax1.set_ylabel('频数')
        ax1.set_title(f'{symbol} - 舆情得分分布')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # === 右图：时间序列（如果有日期） ===
        if dates is not None:
            colors = ['red' if s > 0 else 'green' if s < 0 else 'gray' for s in sentiment_scores]
            ax2.scatter(dates, sentiment_scores, c=colors, alpha=0.6, s=50)
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax2.set_xlabel('日期')
            ax2.set_ylabel('舆情得分')
            ax2.set_title(f'{symbol} - 舆情得分时间序列')
            ax2.set_ylim(-1.2, 1.2)
            ax2.grid(True, alpha=0.3)
            
            # 格式化 x 轴日期
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        else:
            ax2.text(0.5, 0.5, '无日期数据', ha='center', va='center', 
                    transform=ax2.transAxes, fontsize=14, alpha=0.5)
            ax2.set_axis_off()
        
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 舆情分布图已保存：{save_path}")
        return save_path
    
    def plot_feature_importance(self, 
                                 feature_names: List[str],
                                 importance_scores: List[float],
                                 top_n: int = 15,
                                 save_name: str = "feature_importance.png") -> str:
        """
        绘制特征重要性图
        
        Args:
            feature_names: 特征名称列表
            importance_scores: 重要性得分列表
            top_n: 显示前 N 个特征
            save_name: 保存文件名
        """
        # 排序并取前 N 个
        indices = np.argsort(importance_scores)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_scores = [importance_scores[i] for i in indices]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_features)))
        bars = ax.barh(range(len(top_features)), top_scores, color=colors)
        
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.invert_yaxis()  # 最重要的在顶部
        ax.set_xlabel('重要性得分')
        ax.set_title('Top {} 特征重要性'.format(top_n))
        ax.grid(True, alpha=0.3, axis='x')
        
        # 在柱子上添加数值标签
        for i, (bar, score) in enumerate(zip(bars, top_scores)):
            ax.text(score + 0.01, i, f'{score:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 特征重要性图已保存：{save_path}")
        return save_path
    
    def generate_ascii_chart(self, prices: List[float], 
                             width: int = 60, height: int = 15) -> str:
        """
        生成 ASCII 字符图表（终端友好）
        
        Args:
            prices: 价格列表
            width: 图表宽度
            height: 图表高度
            
        Returns:
            ASCII 图表字符串
        """
        if not prices:
            return "无数据"
        
        min_price = min(prices)
        max_price = max(prices)
        price_range = max_price - min_price if max_price > min_price else 1
        
        # 采样数据点以匹配宽度
        step = max(1, len(prices) // width)
        sampled_prices = prices[::step][:width]
        
        # 创建字符画布
        canvas = [[' ' for _ in range(width)] for _ in range(height)]
        
        # 绘制价格线
        for i, price in enumerate(sampled_prices):
            if i >= width:
                break
            y_pos = int((price - min_price) / price_range * (height - 1))
            y_pos = height - 1 - y_pos  # 翻转 y 轴
            canvas[y_pos][i] = '●'
        
        # 转换为字符串
        lines = []
        for row in canvas:
            lines.append(''.join(row))
        
        # 添加价格标签
        result = []
        result.append(f"最高：{max_price:.2f}")
        result.extend(lines)
        result.append(f"最低：{min_price:.2f}")
        
        return '\n'.join(result)


# 便捷函数
def create_visualization(output_dir: str = "output") -> StockVisualizer:
    """创建可视化工具实例"""
    return StockVisualizer(output_dir)
