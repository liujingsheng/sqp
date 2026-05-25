#!/usr/bin/env python3
"""
SQP 统一调度入口 v3.0
用法:
  python3 run.py predict 301308.SZ        # LLM辩论实时预测
  python3 run.py backtest                 # 规则模式20只回测
  python3 run.py debate 600489.SH         # 单股完整辩论(含研报)
  python3 run.py debate-backtest 688981.SH # LLM辩论回测单股
  python3 run.py news 301308.SZ           # 抓取最新新闻
  python3 run.py status                   # 系统状态
"""
import sys, os, time, json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def cmd_predict(symbol):
    """LLM辩论实时预测"""
    from debate_predictor import debate_predict
    from data_loader import DataLoader
    
    print(f'🦐 SQP 多Agent辩论预测: {symbol}')
    loader = DataLoader(cache_dir='data')
    df = loader.load_price_data(symbol, days=500)
    
    t0 = time.time()
    result = debate_predict(symbol, df, verbose=True)
    elapsed = time.time() - t0
    
    print(f'\n⏱ 总耗时: {elapsed:.0f}s')
    print(f'📊 信号: {result["signal"]} (conf={result["confidence"]:.2f})')
    print(f'🎯 目标价: {result.get("target_price", 0):.2f}')
    print(f'🛑 止损: {result.get("stop_loss", 0):.2f}')
    
    return result

def cmd_backtest():
    """规则模式批量回测"""
    print('🦐 SQP 规则回测 (7 Agent)')
    import subprocess
    subprocess.run([sys.executable, 'backtest_multi_agent.py'], cwd=Path(__file__).parent)

def cmd_debate(symbol):
    """单股完整辩论"""
    import subprocess
    subprocess.run([sys.executable, 'src/debate_predictor.py', symbol], cwd=Path(__file__).parent)

def cmd_debate_backtest(symbol):
    """LLM辩论回测"""
    import subprocess
    subprocess.run([sys.executable, 'backtest_llm_debate.py', symbol], cwd=Path(__file__).parent)

def cmd_news(symbol):
    """抓取最新新闻"""
    from news_aggregator import NewsAggregator
    code = symbol.replace('.SH','').replace('.SZ','')
    agg = NewsAggregator()
    result = agg.fetch_all(symbol, code)
    print(agg.to_prompt_text(result))
    # 保存
    cache_file = agg.cache_dir / f'{code}_{datetime.now().strftime("%Y%m%d_%H%M")}.json'
    with open(cache_file, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    print(f'\n📁 已缓存: {cache_file}')

def cmd_status():
    """系统状态"""
    print('🦐 SQP v3.0 系统状态')
    models_dir = Path(__file__).parent / 'models'
    seq_models = list(models_dir.glob('*_sequence.pth'))
    trans_models = list(models_dir.glob('transformer_pytorch_*.pth'))
    print(f'  时序模型: {len(seq_models)}个')
    print(f'  Transformer模型: {len(trans_models)}个')
    print(f'  新闻源: 东方财富+新浪+CCTV+财新+Tavily')
    print(f'  Agent: 7子Agent(短线/中线/长线/因子/情绪/Transformer/基本面)+主管+经理+辩论主席+记录员')
    print(f'  LLM: DeepSeek Flash(辩论)+Pro(主席)+Flash(情绪/基本面)')
    
    # 最新回测结果
    bt_files = sorted([f for f in Path(__file__).parent.glob('backtest_multi_agent_*.json')], reverse=True)
    if bt_files:
        with open(bt_files[0]) as f:
            data = json.load(f)
        avg = sum(d['ret'] for d in data) / len(data)
        wins = sum(1 for d in data if d['ret'] > 0)
        print(f'  最新回测: {bt_files[0].stem}')
        print(f'  平均收益: {avg*100:+.2f}%  正收益: {wins}/{len(data)}')

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    
    cmd = sys.argv[1]
    symbol = sys.argv[2] if len(sys.argv) > 2 else '301308.SZ'
    
    commands = {
        'predict': lambda: cmd_predict(symbol),
        'backtest': cmd_backtest,
        'debate': lambda: cmd_debate(symbol),
        'debate-backtest': lambda: cmd_debate_backtest(symbol),
        'news': lambda: cmd_news(symbol),
        'status': cmd_status,
    }
    
    if cmd in commands:
        commands[cmd]()
    else:
        print(f'未知命令: {cmd}')
        print(f'可用: {list(commands.keys())}')

if __name__ == '__main__':
    main()
