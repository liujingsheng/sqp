#!/usr/bin/env python3
"""
SQP 14Agent 辩论日志 + 研发日志 生成器
每次辩论/研发自动保存，持久化到 memory/ 目录
"""
import sys, os, json, time
from pathlib import Path
from datetime import datetime
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).parent / 'src'))


class DebateLogger:
    """辩论过程记录器 — 保存到 memory/debate_log_*.json"""
    
    def __init__(self, workspace_dir: str = None):
        if workspace_dir is None:
            workspace_dir = str(Path(__file__).parent.parent.parent)
        self.log_dir = Path(workspace_dir) / 'memory'
        self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def log_debate(self, symbol: str, agent_data: dict, 
                   round1_agents: dict, round2_agents: dict,
                   final_result: dict, duration: float,
                   all_opinions: list = None) -> str:
        """记录完整辩论过程"""
        current = agent_data.get('current_price', 0)
        
        entry = {
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'price': current,
            'duration_seconds': round(duration, 1),
            
            # 四塔基础数据
            'four_tower_data': {
                'price_summary': agent_data.get('price_summary', {}),
                'sequence': agent_data.get('sequence', {}),
                'factor': agent_data.get('factor', {}),
                'transformer': agent_data.get('transformer', {}),
                'news': agent_data.get('news', [])[:5],
            },
            
            # 第一轮: 每个Agent的独立研报
            'round1_analysis': {
                name: {
                    'signal': op.get('signal', '?'),
                    'confidence': round(op.get('confidence', 0), 3),
                    'reasoning': op.get('reasoning', ''),
                    'key_factors': op.get('key_factors', []),
                    'risks': op.get('risks', []),
                }
                for name, op in round1_agents.items()
            },
            
            # 第二轮: 辩论后的修正
            'round2_debate': {
                name: {
                    'signal': op.get('signal', '?'),
                    'confidence': round(op.get('confidence', 0), 3),
                    'reasoning': op.get('reasoning', ''),
                    'changed': op.get('changed', False),
                }
                for name, op in round2_agents.items()
            },
            
            # 立场变更记录
            'mind_changes': [
                {
                    'agent': name,
                    'from': round1_agents[name].get('signal', '?'),
                    'to': op.get('signal', '?'),
                }
                for name, op in round2_agents.items()
                if name in round1_agents and round1_agents[name].get('signal') != op.get('signal')
            ],
            
            # 主席裁决
            'chairman_verdict': {
                'signal': final_result.get('signal', '?'),
                'confidence': round(final_result.get('confidence', 0), 3),
                'target_price': final_result.get('target_price', 0),
                'stop_loss': final_result.get('stop_loss', 0),
                'reasoning': final_result.get('reasoning', ''),
                'debate_summary': final_result.get('debate_process', ''),
            },
            
            # 最终投票
            'final_votes': final_result.get('agent_final_votes', {}),
            
            # 投票统计
            'vote_summary': dict(Counter(final_result.get('agent_final_votes', {}).values())),
            
            # 主席公正性检查
            'fairness_check': self._check_fairness(round2_agents, final_result),
        }
        
        # 保存
        filename = f"debate_log_{symbol.replace('.','_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        filepath = self.log_dir / filename
        with open(filepath, 'w') as f:
            json.dump(entry, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"📋 辩论日志: {filepath}")
        return str(filepath)
    
    def _check_fairness(self, round2_agents: dict, final_result: dict) -> dict:
        """检查主席裁决是否公正 — 与agent投票一致性比对"""
        votes = Counter(op.get('signal', '?') for op in round2_agents.values())
        majority = votes.most_common(1)[0] if votes else ('?', 0)
        chairman = final_result.get('signal', '?')
        
        total = sum(votes.values())
        majority_pct = majority[1] / max(total, 1)
        
        return {
            'majority_vote': majority[0],
            'majority_count': f"{majority[1]}/{total}",
            'chairman_verdict': chairman,
            'is_aligned_with_majority': chairman == majority[0],
            'majority_percentage': round(majority_pct, 2),
            'note': '主席与多数Agent一致' if chairman == majority[0] else 
                    f'主席({chairman})与多数({majority[0]})不同 — 需检查理由是否充分'
        }


class RDDatalogger:
    """研发过程记录器 — 保存到 memory/rd_log_*.json"""
    
    def __init__(self, workspace_dir: str = None):
        if workspace_dir is None:
            workspace_dir = str(Path(__file__).parent.parent.parent)
        self.log_dir = Path(workspace_dir) / 'memory'
        self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def log_rd_session(self, backtest_file: str, rd_reports: list,
                       suggestions: dict, changes_made: list = None) -> str:
        """记录完整研发会话"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'backtest_file': backtest_file,
            
            # 研发团队5人报告
            'rd_team_reports': [
                {
                    'symbol': r.get('symbol', ''),
                    'return': round(r.get('ret', 0) * 100, 2),
                    'rd_manager_signal': r.get('rd_signal', '?'),
                    'rd_manager_confidence': r.get('rd_confidence', 0),
                    'suggestions': r.get('suggestions', []),
                    'risks': r.get('risks', []),
                }
                for r in rd_reports
            ],
            
            # 汇总优化建议
            'optimization_suggestions': [
                {'suggestion': s, 'frequency': cnt}
                for s, cnt in suggestions.items()
            ],
            
            # 实际执行的代码变更
            'changes_made': changes_made or [],
            
            # 改进效果（如有后续回测）
            'improvement_effect': None,
        }
        
        filename = f"rd_log_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        filepath = self.log_dir / filename
        with open(filepath, 'w') as f:
            json.dump(entry, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"🔬 研发日志: {filepath}")
        return str(filepath)
    
    def update_effect(self, filepath: str, before_avg: float, after_avg: float,
                      before_wins: int, after_wins: int):
        """更新改进效果"""
        with open(filepath) as f:
            entry = json.load(f)
        
        entry['improvement_effect'] = {
            'before_avg_return': round(before_avg, 2),
            'after_avg_return': round(after_avg, 2),
            'before_win_count': before_wins,
            'after_win_count': after_wins,
            'delta': round(after_avg - before_avg, 2),
        }
        
        with open(filepath, 'w') as f:
            json.dump(entry, f, indent=2, ensure_ascii=False, default=str)


# ============================================================
# CLI
# ============================================================

if __name__ == '__main__':
    # 生成12个示例文件展示
    print("SQP 日志系统就绪")
    print("  辩论日志: memory/debate_log_{symbol}_{timestamp}.json")
    print("  研发日志: memory/rd_log_{timestamp}.json")
    print("\n自动调用: run.py predict/debate 时会自动记录")
