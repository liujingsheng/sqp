#!/usr/bin/env python3
"""
股票量化预测 CLI
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime as dt

# 行业轮动模块
try:
    from src.industry_rotation import IndustryRotationDetector
    _rotation_detector = IndustryRotationDetector()
    HAS_ROTATION = True
except Exception:
    HAS_ROTATION = False

# 北向资金模块
try:
    from src.north_bound_flow import NorthBoundFlow
    _north_flow = NorthBoundFlow()
    HAS_NORTH = True
except Exception:
    HAS_NORTH = False

# 添加 src 到路径
sys.path.insert(0, str(Path(__file__).parent))


def get_predictor(config_path=None):
    """延迟导入 predictor，避免必须安装 torch 才能使用新功能"""
    from src.predictor import StockPredictor
    return StockPredictor(config_path=config_path)

def get_fusion_tower(base_dir=None):
    """延迟导入 fusion tower"""
    from src.fusion_tower import FusionTower
    return FusionTower(data_dir=base_dir)


def main():
    parser = argparse.ArgumentParser(description='股票量化预测 - 三塔融合架构')
    subparsers = parser.add_subparsers(dest='command', help='命令')
    
    # predict 命令
    predict_parser = subparsers.add_parser('predict', help='预测股票')
    predict_parser.add_argument('--symbol', type=str, help='股票代码')
    predict_parser.add_argument('--symbols', type=str, help='多个股票代码 (逗号分隔)')
    predict_parser.add_argument('--days', type=int, default=120, help='历史数据天数')
    predict_parser.add_argument('--config', type=str, help='配置文件路径')
    
    # backtest 命令
    backtest_parser = subparsers.add_parser('backtest', help='回测')
    backtest_parser.add_argument('--symbol', type=str, required=True, help='股票代码')
    backtest_parser.add_argument('--start', type=str, help='开始日期 YYYY-MM-DD')
    backtest_parser.add_argument('--end', type=str, help='结束日期 YYYY-MM-DD')
    backtest_parser.add_argument('--days', type=int, default=90, help='回测天数')
    backtest_parser.add_argument('--capital', type=float, default=100000, help='初始资金')
    
    # train 命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--symbol', type=str, help='训练股票代码')
    train_parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    
    # report 命令（新增）
    report_parser = subparsers.add_parser('report', help='生成定时报告')
    report_parser.add_argument('type', choices=['morning', 'closing', 'review'], 
                               help='报告类型：morning(开盘前), closing(收盘时), review(复盘)')
    report_parser.add_argument('--symbols', type=str, help='股票池配置 (逗号分隔)')
    report_parser.add_argument('--output', type=str, help='输出文件路径')
    
    # news 命令（新增）
    news_parser = subparsers.add_parser('news', help='新闻监控')
    news_parser.add_argument('action', choices=['scan', 'summary', 'sentiment', 'signal'],
                             help='操作：scan(扫描), summary(摘要), sentiment(情绪分析), signal(交易信号)')
    news_parser.add_argument('--sources', type=str, help='新闻源 (逗号分隔)')
    news_parser.add_argument('--symbol', type=str, help='股票代码（用于情绪分析和交易信号）')
    
    # gold 命令（新增）
    gold_parser = subparsers.add_parser('gold', help='黄金价格')
    gold_parser.add_argument('action', choices=['query', 'predict'],
                             help='操作：query(查询), predict(预测)')
    gold_parser.add_argument('--metal', type=str, default='gold',
                             help='金属类型：gold, silver, platinum, palladium')
    
    # ensemble 命令（Phase 4 集成学习优化）
    ensemble_parser = subparsers.add_parser('ensemble', help='集成学习优化')
    ensemble_parser.add_argument('--symbol', type=str, help='股票代码')
    ensemble_parser.add_argument('--pool', action='store_true', help='优化整个股票池')
    
    # backtest-pool 命令（Phase 5 回测系统）
    backtest_pool_parser = subparsers.add_parser('backtest-pool', help='回测系统（支持股票池）')
    backtest_pool_parser.add_argument('--symbol', type=str, help='股票代码')
    backtest_pool_parser.add_argument('--threshold', type=float, default=0.55, help='开仓阈值（默认 0.55）')
    backtest_pool_parser.add_argument('--pool', action='store_true', help='回测整个股票池')
    
    args = parser.parse_args()
    
    # 延迟初始化预测器（仅当需要时）
    predictor = None
    config_path = getattr(args, 'config', None)
    
    # 仅旧命令需要 predictor，新命令不需要
    needs_predictor = args.command in ['predict', 'backtest', 'train', 'factors']
    
    if needs_predictor:
        predictor = get_predictor(config_path=config_path)
    
    if args.command == 'predict':
        if args.symbol:
            result = predictor.predict(args.symbol, args.days)
            print(predictor.format_result(result))
            # 行业轮动信息
            if HAS_ROTATION:
                try:
                    rotation = _rotation_detector.detect_rotation()
                    if rotation['sector_rankings']:
                        print(f"\n🏭 行业轮动 TOP5:")
                        for r in rotation['sector_rankings'][:5]:
                            print(f"    {r['sector']:>6s}: {r['score']:5.1f} (5d:{r['5d_momentum']:+.1f}%)")
                        print(f"  {'🟢' if len(rotation['hot_sectors'])>0 else '⚪'} 热门: {', '.join(rotation['hot_sectors'][:3]) or '无'}")
                        print(f"  {'🔵' if len(rotation['cold_sectors'])>0 else '⚪'} 冷门: {', '.join(rotation['cold_sectors'][:3]) or '无'}")
                except:
                    pass
            # 北向资金信息
            if HAS_NORTH:
                try:
                    flow = _north_flow.get_north_flow()
                    if flow.get('total_in', 0) != 0:
                        print(f"\n💰 北向资金 (30日): 净买入 {flow['total_in']:.0f}亿  | 趋势: {flow['trend']} | 强度: {flow['strength']:.0%}")
                except:
                    pass
            # 跨市场联动
            if HAS_NORTH:
                try:
                    from src.cross_market import CrossMarketFactor
                    cm = CrossMarketFactor()
                    snap = cm.get_market_snapshot()
                    emoji_map = {'positive': '🟢', 'negative': '🔴', 'neutral': '⚪'}
                    risk_map = {'normal': '低', 'elevated': '中', 'divergence_high': '高', 'extreme': '⚠️极高'}
                    print(f"\n🌍 全球市场: {emoji_map.get(snap['overall_sentiment'],'⚪')} {snap['overall_sentiment']} | 风险: {risk_map.get(snap['risk_level'],'?')}")
                    for name, data in list(snap.get('markets', {}).items())[:5]:
                        if 'error' not in data:
                            print(f"    {name}: {data.get('current','?')} ({data.get('change_1d','?')})")
                except:
                    pass
        elif args.symbols:
            symbols = [s.strip() for s in args.symbols.split(',')]
            results = predictor.predict_batch(symbols, args.days)
            for result in results:
                if result:
                    print(predictor.format_result(result))
                    print("-" * 50)
        else:
            predict_parser.print_help()
    
    elif args.command == 'backtest':
        from datetime import datetime, timedelta
        if not args.start:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=args.days)
            args.start = start_date.strftime('%Y-%m-%d')
            args.end = end_date.strftime('%Y-%m-%d')
        
        result = predictor.backtest(
            args.symbol,
            args.start,
            args.end,
            initial_capital=args.capital
        )
        
        if 'error' in result:
            print(f"回测失败：{result['error']}")
        else:
            print(f"📊 {result['symbol']} 回测结果")
            print(f"初始资金：¥{result['initial_capital']:,.0f}")
            print(f"最终价值：¥{result['final_value']:,.0f}")
            print(f"收益率：{result['return_pct']}")
            print(f"交易次数：{result['num_trades']}")
    
    elif args.command == 'train':
        if args.symbol:
            price_df = predictor.data_loader.load_price_data(args.symbol, days=365)
            price_df['symbol'] = args.symbol
            
            # 训练 Sequence Tower (LSTM)
            print("\n🔄 训练 Sequence Tower (LSTM)...")
            predictor.sequence_tower.train(price_df, epochs=args.epochs)
            model_path = Path('models') / f'{args.symbol.replace(".", "_")}_sequence.pth'
            predictor.sequence_tower.save(model_path)
            print(f"✅ LSTM 模型保存：{model_path}")
            
            # 训练 Transformer Tower
            print("\n🔄 训练 Transformer Tower (Attention)...")
            tf_result = predictor.transformer_tower.train(price_df, epochs=min(args.epochs, 80))
            if tf_result.get('status') == 'success':
                tf_path = predictor.transformer_tower.save()
                print(f"✅ Transformer 模型保存：{tf_path}")
                print(f"   最终 Loss: {tf_result['final_loss']:.6f}, 样本数: {tf_result['samples']}")
            else:
                print(f"❌ Transformer 训练失败: {tf_result.get('message', '未知错误')}")
            
            print(f"\n🎯 {args.symbol} 全部训练完成！")
        else:
            train_parser.print_help()
    
    elif args.command == 'report':
        from src.report_generator import ReportGenerator
        base_dir = Path(__file__).parent
        generator = ReportGenerator(predictor, base_dir=base_dir)
        
        if args.type == 'morning':
            report = generator.generate_morning_report(symbols_file=args.symbols)
        elif args.type == 'closing':
            report = generator.generate_closing_report(symbols_file=args.symbols)
        elif args.type == 'review':
            report = generator.generate_review_report(symbols_file=args.symbols)
        
        output_path = args.output or f'reports/{args.type}_{dt.now().strftime("%Y%m%d")}.md'
        generator.save_report(report, output_path)
        print(f"报告已生成：{output_path}")
    
    elif args.command == 'news':
        from src.news_monitor import NewsMonitor
        from src.sentiment_tower_enhanced import EnhancedSentimentTower
        base_dir = Path(__file__).parent
        monitor = NewsMonitor(base_dir=base_dir)
        sentiment_tower = EnhancedSentimentTower(data_dir=base_dir)
        
        if args.action == 'scan':
            sources = args.sources.split(',') if args.sources else ['solidot', 'ithome', 'sspai', 'ruanyifeng']
            results = monitor.scan_sources(sources)
            print(f"扫描完成，共发现 {len(results)} 条新闻")
            for item in results[:10]:
                print(f"  - {item['title']} ({item['source']})")
        
        elif args.action == 'summary':
            summary = monitor.generate_summary()
            print(summary)
        
        elif args.action == 'sentiment':
            if not args.symbol:
                print("❌ 请提供股票代码：--symbol sh600519")
                return
            
            # 获取实时行情
            if predictor is None:
                predictor = get_predictor(config_path=config_path)
            quote = predictor.data_loader.get_realtime_price(args.symbol) or {}
            
            # 情绪分析（使用 enhance 版本）
            sentiment_result = sentiment_tower.analyze(args.symbol, quote)
            
            # 保存情绪历史
            sentiment_tower.save_sentiment_history(args.symbol, sentiment_result)
            
            # 计算综合情绪指数
            composite = sentiment_tower.calculate_composite_sentiment(args.symbol, sentiment_result)
            
            print(f"📊 {args.symbol} 情绪分析")
            print(f"  综合得分：{composite['composite_score']:.4f}")
            print(f"  置信度：{composite['confidence']:.2%}")
            print(f"  信号：{composite['signal']}")
            print(f"\n  组成成分:")
            print(f"    基础情绪：{composite['components']['base_sentiment']:.4f}")
            print(f"    动量得分：{composite['components']['momentum']:.4f}")
            print(f"    一致性：{composite['components']['consistency']:.4f}")
            print(f"\n  动量详情:")
            print(f"    一阶导数：{composite['components']['momentum_detail']['momentum_1st']:.4f}")
            print(f"    二阶导数：{composite['components']['momentum_detail']['momentum_2nd']:.4f}")
            print(f"    趋势斜率：{composite['components']['momentum_detail']['trend_slope']:.4f}")
        
        elif args.action == 'signal':
            if not args.symbol:
                print("❌ 请提供股票代码：--symbol sh600519")
                return
            
            # 获取实时行情
            if predictor is None:
                predictor = get_predictor(config_path=config_path)
            quote = predictor.data_loader.get_realtime_price(args.symbol) or {}
            
            # 情绪分析
            sentiment_result = sentiment_tower.analyze(args.symbol, quote)
            
            # 生成交易信号
            signal = sentiment_tower.generate_trading_signal(args.symbol, quote, sentiment_result)
            
            print(f"🦐 {args.symbol} 交易信号")
            print(f"  信号：{signal['signal']}")
            print(f"  强度：{signal['strength']}")
            print(f"  置信度：{signal['confidence']:.2%}")
            print(f"  建议操作：{signal['action']}")
            print(f"\n  推理依据:")
            for reason in signal['reasoning']:
                print(f"    • {reason}")
    
    elif args.command == 'ensemble':
        from src.ensemble_optimizer import EnsembleOptimizer
        optimizer = EnsembleOptimizer()
        
        if args.pool:
            # 优化整个股票池
            pool_file = Path(__file__).parent / 'stock_pool.json'
            if pool_file.exists():
                with open(pool_file, 'r', encoding='utf-8') as f:
                    pool = json.load(f)
                
                print(f"📦 优化股票池：{len(pool.get('stocks', []))} 只股票")
                for stock in pool.get('stocks', [])[:5]:  # 限制前 5 只
                    optimizer.run_full_optimization(stock['code'])
            else:
                print("❌ 股票池文件不存在")
        elif args.symbol:
            # 优化单只股票
            optimizer.run_full_optimization(args.symbol)
        else:
            print("❌ 请提供股票代码：--symbol sh600519 或使用 --pool")
    
    elif args.command == 'backtest-pool':
        from src.backtest_engine import BacktestEngine
        engine = BacktestEngine()
        
        if args.pool:
            # 回测整个股票池
            pool_file = Path(__file__).parent / 'stock_pool.json'
            if pool_file.exists():
                with open(pool_file, 'r', encoding='utf-8') as f:
                    pool = json.load(f)
                
                print(f"📦 回测股票池：{len(pool.get('stocks', []))} 只股票")
                for stock in pool.get('stocks', [])[:5]:  # 限制前 5 只
                    engine.run_full_backtest(stock['code'], threshold=args.threshold)
            else:
                print("❌ 股票池文件不存在")
        elif args.symbol:
            # 回测单只股票
            engine.run_full_backtest(args.symbol, threshold=args.threshold)
        else:
            print("❌ 请提供股票代码：--symbol sh600519 或使用 --pool")
    
    elif args.command == 'gold':
        from src.gold_tracker import GoldTracker
        tracker = GoldTracker()
        
        if args.action == 'query':
            result = tracker.query_price(args.metal)
            if result:
                print(f"💰 {result['name']} 价格")
                print(f"  现价：${result['price']:.2f}")
                print(f"  涨跌：{result['change']:+.2f}%")
                print(f"  更新时间：{result['updated']}")
        
        elif args.action == 'predict':
            prediction = tracker.predict(args.metal)
            print(f"📈 {prediction['name']} 价格预测")
            print(f"  现价：${prediction['current']:.2f}")
            print(f"  预测：${prediction['target']:.2f} ({prediction['direction']})")
            print(f"  置信度：{prediction['confidence']:.1f}%")
            print(f"  技术分析：{prediction['analysis']}")
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
