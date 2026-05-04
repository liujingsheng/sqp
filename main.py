#!/usr/bin/env python3
"""
股票量化预测系统 - 主程序（增强版）
融合技术指标 + 舆情分析 + 机器学习 + 可视化
支持批量股票分析
"""

import argparse
import json
import os
from typing import List, Optional
from datetime import datetime, timedelta

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.sequence_tower import SequenceTower
from src.factor_tower import FactorTower
from src.sentiment_tower import SentimentTower
from src.fusion_model import FusionModel
from src.visualizer import StockVisualizer


def analyze_single_stock(symbol: str, 
                         days: int = 60,
                         predict_days: int = 5,
                         use_real_news: bool = False,
                         stock_name: str = "",
                         output_dir: str = "output",
                         verbose: bool = True) -> dict:
    """
    分析单只股票
    
    Args:
        symbol: 股票代码
        days: 历史数据天数
        predict_days: 预测天数
        use_real_news: 是否使用真实新闻（否则用模拟数据）
        stock_name: 股票名称（用于新闻搜索）
        output_dir: 输出目录
        verbose: 是否打印详细信息
        
    Returns:
        分析结果字典
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"📈 分析股票：{symbol} ({stock_name})")
        print(f"{'='*60}")
    
    # 1. 加载数据
    loader = DataLoader()
    df = loader.load_price_data(symbol, days=days)
    
    if df is None or len(df) == 0:
        print(f"❌ 无法加载 {symbol} 的数据")
        return None
    
    if verbose:
        print(f"✅ 加载数据：{len(df)} 天")
    
    # 2. 特征工程
    feature_engineer = FeatureEngineer()
    features = feature_engineer.extract_features(df)
    
    if verbose:
        print(f"✅ 提取特征：{len(features)} 个")
    
    # 3. 舆情分析
    sentiment_tower = SentimentTower(use_advanced_dict=True)
    
    if use_real_news:
        news_list = sentiment_tower.fetch_real_news(symbol, stock_name, days=30)
        sentiment_scores = [sentiment_tower.analyze_text(news['content']) for news in news_list]
    else:
        news_list = sentiment_tower.generate_mock_news(symbol, days=days)
        sentiment_scores = [sentiment_tower.analyze_text(news['content']) for news in news_list]
    
    avg_sentiment = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0
    
    if verbose:
        print(f"✅ 舆情分析：{len(news_list)} 条，平均得分 {avg_sentiment:.3f}")
    
    # 4. 双塔预测
    sequence_tower = SequenceTower()
    seq_pred, seq_conf = sequence_tower.predict(df)
    
    factor_tower = FactorTower()
    factor_pred, factor_contrib, factor_conf = factor_tower.predict(df)
    
    if verbose:
        print(f"✅ 时序塔预测：{seq_pred}")
        print(f"✅ 因子塔预测：{factor_pred}")
    
    # 5. 融合模型
    fusion_model = FusionModel()
    current_price = df['close'].iloc[-1]
    fused_prices, fused_conf, fused_score = fusion_model.fuse(seq_pred, seq_conf, factor_pred, factor_conf, avg_sentiment, 0.5, current_price)
    
    if verbose:
        print(f"✅ 融合预测：价格={fused_prices}, 置信度={fused_conf:.3f}, 得分={fused_score:.3f}")
    
    # 6. 可视化
    visualizer = StockVisualizer(output_dir=output_dir)
    
    dates = [datetime.now() - timedelta(days=i) for i in range(len(df)-1, -1, -1)]
    close_prices = df['close'].tolist()
    
    # 预测日期长度必须与预测价格长度匹配（fused_prices 来自 LSTM，长度固定为 5）
    pred_count = len(fused_prices) if hasattr(fused_prices, '__len__') else predict_days
    pred_dates = [datetime.now() + timedelta(days=i+1) for i in range(pred_count)]
    
    # 保存图表
    chart_path = visualizer.plot_kline_with_prediction(
        dates=dates,
        close_prices=close_prices,
        predicted_prices=fused_prices,
        predicted_dates=pred_dates,
        sentiment_scores=sentiment_scores[-len(dates):] if len(sentiment_scores) >= len(dates) else None,
        symbol=symbol,
        save_name=f"{symbol.replace('.', '_')}_prediction.png"
    )
    
    # 7. 返回结果
    result = {
        'symbol': symbol,
        'stock_name': stock_name,
        'current_price': close_prices[-1] if close_prices else 0,
        'predicted_prices': fused_prices,
        'predicted_change': (fused_prices[-1] - close_prices[-1]) / close_prices[-1] * 100 if close_prices else 0,
        'sentiment_score': sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0,
        'news_count': len(news_list),
        'chart_path': chart_path,
        'timestamp': datetime.now().isoformat()
    }
    
    if verbose:
        print(f"\n📊 图表已保存：{chart_path}")
        print(f"📈 当前价格：{result['current_price']:.2f}")
        # 实际预测天数（fused_prices 的长度）
        actual_days = len(result['predicted_prices'])
        print(f"🔮 预测 {actual_days} 天后：{result['predicted_prices'][-1]:.2f}")
        print(f"📉 预期涨跌幅：{result['predicted_change']:+.2f}%")
        print(f"💭 舆情得分：{result['sentiment_score']:+.3f}")
    
    return result


def analyze_batch_stocks(symbols: List[str], 
                         output_dir: str = "output",
                         **kwargs) -> List[dict]:
    """
    批量分析多只股票
    
    Args:
        symbols: 股票代码列表
        output_dir: 输出目录
        **kwargs: 传递给 analyze_single_stock 的参数
        
    Returns:
        结果列表
    """
    results = []
    
    print(f"\n🚀 开始批量分析 {len(symbols)} 只股票...")
    
    for i, symbol in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] ", end="")
        result = analyze_single_stock(symbol, output_dir=output_dir, **kwargs)
        if result:
            results.append(result)
    
    # 生成汇总报告
    if results:
        summary_path = generate_batch_summary(results, output_dir)
        print(f"\n✅ 批量分析完成！汇总报告：{summary_path}")
    
    return results


def generate_batch_summary(results: List[dict], output_dir: str = "output") -> str:
    """生成批量分析汇总报告"""
    import json
    import numpy as np
    
    # 转换 numpy 数组为列表（JSON 序列化）
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        return obj
    
    results_serializable = convert_numpy(results)
    
    summary = {
        'total_stocks': len(results_serializable),
        'timestamp': datetime.now().isoformat(),
        'results': results_serializable,
        'statistics': {
            'avg_predicted_change': sum(r['predicted_change'] for r in results_serializable) / len(results_serializable),
            'avg_sentiment': sum(r['sentiment_score'] for r in results_serializable) / len(results_serializable),
            'positive_count': sum(1 for r in results_serializable if r['predicted_change'] > 0),
            'negative_count': sum(1 for r in results_serializable if r['predicted_change'] < 0)
        }
    }
    
    summary_path = os.path.join(output_dir, 'batch_analysis_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    # 生成文本摘要
    txt_path = os.path.join(output_dir, 'batch_analysis_summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("股票批量分析汇总报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"分析时间：{summary['timestamp']}\n")
        f.write(f"股票数量：{len(results)}\n\n")
        
        f.write("汇总统计:\n")
        f.write(f"  平均预期涨跌幅：{summary['statistics']['avg_predicted_change']:+.2f}%\n")
        f.write(f"  平均舆情得分：{summary['statistics']['avg_sentiment']:+.3f}\n")
        f.write(f"  看涨股票：{summary['statistics']['positive_count']} 只\n")
        f.write(f"  看跌股票：{summary['statistics']['negative_count']} 只\n\n")
        
        f.write("-" * 60 + "\n")
        f.write("个股详情:\n")
        f.write("-" * 60 + "\n\n")
        
        # 按预期涨跌幅排序
        sorted_results = sorted(results, key=lambda x: x['predicted_change'], reverse=True)
        
        for i, r in enumerate(sorted_results, 1):
            f.write(f"{i:2d}. {r['symbol']} ({r.get('stock_name', '')})\n")
            f.write(f"    当前价格：{r['current_price']:.2f}\n")
            f.write(f"    预期涨跌幅：{r['predicted_change']:+.2f}%\n")
            f.write(f"    舆情得分：{r['sentiment_score']:+.3f}\n")
            f.write(f"    图表：{os.path.basename(r['chart_path'])}\n\n")
    
    print(f"📄 文本报告：{txt_path}")
    return summary_path


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='股票量化预测系统')
    
    parser.add_argument('--symbol', '-s', type=str, help='股票代码')
    parser.add_argument('--name', '-n', type=str, default='', help='股票名称')
    parser.add_argument('--batch', '-b', type=str, help='批量分析，股票代码列表文件（每行一个）')
    parser.add_argument('--days', '-d', type=int, default=60, help='历史数据天数')
    parser.add_argument('--predict-days', '-p', type=int, default=5, help='预测天数')
    parser.add_argument('--real-news', action='store_true', help='使用真实新闻（否则用模拟数据）')
    parser.add_argument('--output', '-o', type=str, default='output', help='输出目录')
    parser.add_argument('--quiet', '-q', action='store_true', help='安静模式，减少输出')
    
    args = parser.parse_args()
    
    # 批量分析
    if args.batch:
        with open(args.batch, 'r', encoding='utf-8') as f:
            symbols = [line.strip() for line in f if line.strip()]
        
        analyze_batch_stocks(
            symbols,
            output_dir=args.output,
            days=args.days,
            predict_days=args.predict_days,
            use_real_news=args.real_news,
            verbose=not args.quiet
        )
    
    # 单只股票分析
    elif args.symbol:
        analyze_single_stock(
            args.symbol,
            days=args.days,
            predict_days=args.predict_days,
            use_real_news=args.real_news,
            stock_name=args.name,
            output_dir=args.output,
            verbose=not args.quiet
        )
    
    # 无参数，显示帮助
    else:
        parser.print_help()
        print("\n示例:")
        print("  python main.py -s 600519.SH -n 贵州茅台")
        print("  python main.py -b stocks.txt --real-news")
        print("  python main.py -s 00700.HK -n 腾讯控股 -p 10")


if __name__ == '__main__':
    main()
