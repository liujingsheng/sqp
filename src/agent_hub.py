#!/usr/bin/env python3
"""
SQP Agent Hub - 基于OpenClaw subagent的14Agent公共频道

原理:
  主session(分析主管) 通过 sessions_spawn 创建14个subagent
  每个subagent加载自己的agent.md角色，完成分析后返回
  主session收集所有结果，模拟"公共频道"讨论
  第二轮辩论: 主session把他人意见发给每个subagent，让他们回应
  
通信模式:
  Round 1: 主session -> sessions_spawn × 14 (并行) -> 各返回独立分析
  Round 2: 主session -> sessions_send × 14 (串行，每人看到其他人的分析) -> 辩论回应
  Final:   主session -> Hy3 (Tencent TokenHub) (综合所有) -> 最终裁决
"""
import sys, os, json, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

class AgentHub:
    """
    14Agent公共频道Hub
    
    通过sessions_spawn调用OpenClaw subagent，模拟多Agent辩论
    """
    
    def __init__(self, workspace: str = None):
        if workspace is None:
            workspace = str(Path(__file__).parent)
        self.workspace = workspace
        self.agents = self._load_agents()
    
    def _load_agents(self) -> dict:
        """加载所有Agent定义"""
        agents = {}
        # 分析团队
        analysis_roles = [
            ('短线时序员', 'short_term'),
            ('中线时序员', 'mid_term'),
            ('长线时序员', 'long_term'),
            ('因子分析员', 'factor'),
            ('Transformer分析员', 'transformer'),
            ('情绪分析员', 'sentiment'),
            ('基本面分析员', 'fundamental'),
        ]
        # 研发团队
        dev_roles = [
            ('回测分析员', 'backtest_analyst'),
            ('模型改进员', 'model_improver'),
            ('预测改进员', 'prediction_improver'),
            ('模型程序员', 'model_coder'),
            ('预测程序员', 'prediction_coder'),
        ]
        
        agents_dir = Path(self.workspace) / 'agents'
        for name, role in analysis_roles:
            md = agents_dir / 'analysis_team' / f'{role}.md'
            if md.exists():
                agents[name] = {'role': role, 'system_prompt': md.read_text(), 'team': 'analysis'}
        
        for name, role in dev_roles:
            md = agents_dir / 'dev_team' / f'{role}.md'
            if md.exists():
                agents[name] = {'role': role, 'system_prompt': md.read_text(), 'team': 'dev'}
        
        return agents
    
    def build_debate_prompt(self, symbol: str, agent_data: dict) -> str:
        """构建给每个Agent的辩论任务prompt"""
        current = agent_data.get('current_price', 0)
        ps = agent_data.get('price_summary', {})
        seq = agent_data.get('sequence', {})
        fac = agent_data.get('factor', {})
        trans = agent_data.get('transformer', {})
        news = agent_data.get('news', [])
        
        news_text = '\n'.join(f'  - {h}' for h in news[:8]) if news else '  无新闻数据'
        
        return f"""你是{symbol}的{{agent_name}}，请按照你的角色定义进行分析。

当前价格: {current:.2f}
价格数据: 1日{ps.get('ret_1d',0):+.2%} 5日{ps.get('ret_5d',0):+.2%} 20日{ps.get('ret_20d',0):+.2%} 60日{ps.get('ret_60d',0):+.2%}
均线: MA5={ps.get('ma5',0):.2f} MA20={ps.get('ma20',0):.2f} MA60={ps.get('ma60',0):.2f}
RSI={fac.get('rsi',50):.0f} 波动率={fac.get('volatility',0):.1%} 量比={fac.get('vol_ratio',1):.1f}x
时序塔: {seq.get('signal','?')}(prob={seq.get('prob_up',0):.3f})
Transformer: {trans.get('direction','?')}(prob={trans.get('prob_up',0):.2f})
新闻: {news_text if news_text else '无'}

请按你的agent.md角色定义，输出200字研报+信号+置信度。返回JSON:{{"signal":"BUY/HOLD/SELL","confidence":0.xx,"reasoning":"200字研报","key_factors":[],"risks":[]}}"""

    def get_agent_info(self) -> str:
        """返回所有Agent信息"""
        lines = []
        lines.append("## SQP 14Agent Hub")
        lines.append("")
        lines.append("### 分析团队 (7人)")
        for name, info in self.agents.items():
            if info['team'] == 'analysis':
                lines.append(f"- **{name}** — `{info['role']}` ({len(info['system_prompt'])}字角色定义)")
        lines.append("")
        lines.append("### 研发团队 (5人)")
        for name, info in self.agents.items():
            if info['team'] == 'dev':
                lines.append(f"- **{name}** — `{info['role']}` ({len(info['system_prompt'])}字角色定义)")
        lines.append("")
        lines.append("### 通信模式")
        lines.append("```")
        lines.append("Round 1: Hub -> sessions_spawn × 7 (分析团队并行)")
        lines.append("Round 2: Hub -> sessions_send (每agent看到他人分析，辩论回应)")
        lines.append("Final:  Hub -> Hy3 (Tencent TokenHub) (主席裁决)")
        lines.append("```")
        return '\n'.join(lines)


if __name__ == '__main__':
    hub = AgentHub()
    print(hub.get_agent_info())
    print(f"\n✅ Hub就绪: {len(hub.agents)}个Agent已加载")
    print("💡 使用 sessions_spawn 创建subagent")
    print("💡 使用 sessions_send 进行agent间通信")
