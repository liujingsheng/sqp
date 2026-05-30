#!/usr/bin/env python3
"""
多Agent股票预测系统 - 6+2 Agent架构

架构:
    股票量化分析经理 (QuantManager)        ← 最终决策: 价格预测 + 买卖信号 + 目标价
        └── 股票分析主管 (StockDirector)    ← 综合所有agent意见, 给出推荐
                ├── 时序分析组长 (SequenceLead)  ← 调度3个时序agent, 综合时间维度
                │       ├── 短线时序员 (ShortTermSeq, 3个月)
                │       ├── 中线时序员 (MidTermSeq, 半年)
                │       └── 长线时序员 (LongTermSeq, 1年)
                ├── 因子分析员 (FactorAnalyst)
                ├── 情绪分析员 (SentimentAnalyst)
                └── Transformer分析员 (TransformerAnalyst)

每个Agent独立分析自己负责的领域, 给出:
  - signal: BUY / HOLD / SELL
  - confidence: 0-1
  - reasoning: 分析理由
  - target_price (可选): 目标价位
"""

import sys, os, json, warnings, logging
warnings.filterwarnings('ignore')
logging.disable(logging.CRITICAL)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple

BASE_DIR = Path(__file__).parent.parent


@dataclass
class AgentOpinion:
    """单个Agent的分析意见"""
    agent_name: str
    role: str               # short_term / mid_term / long_term / factor / sentiment / transformer
    signal: str             # BUY / HOLD / SELL
    confidence: float       # 0-1
    target_price: float = 0.0
    reasoning: str = ""
    key_factors: List[str] = field(default_factory=list)
    risk_flags: List[str] = field(default_factory=list)


@dataclass
class AgentGroupReport:
    """Agent组报告"""
    group_name: str
    opinions: List[AgentOpinion]
    consensus_signal: str
    consensus_confidence: float
    summary: str


@dataclass
class DirectorReport:
    """股票分析主管综合报告"""
    symbol: str
    opinions: List[AgentOpinion]
    franchise_director: 'StockDirector'
    final_signal: str
    final_confidence: float
    target_price_range: Tuple[float, float]
    buy_confidence: float
    sell_confidence: float
    hold_confidence: float
    reasoning: str
    risk_level: str          # low / medium / high
    key_support: float
    key_resistance: float


@dataclass
class QuantManagerDecision:
    """量化分析经理最终决策"""
    symbol: str
    signal: str              # BUY / HOLD / SELL
    confidence: float
    target_price: float
    stop_loss: float
    position_pct: float      # 建议仓位比例
    reasoning: str
    risk_warnings: List[str]
    agent_votes: Dict[str, str]  # agent_name → signal


# ============================================================
# 辅助函数
# ============================================================

def _safe_mean(arr) -> float:
    """安全均值"""
    arr = [x for x in arr if x is not None and not np.isnan(x)]
    return float(np.mean(arr)) if arr else 0.0


def _load_price_for_agent(symbol: str, days: int):
    """为agent加载指定天数的价格数据"""
    from data_loader import DataLoader
    loader = DataLoader(cache_dir='data')
    df = loader.load_price_data(symbol, days=days + 60)
    if df is None or len(df) < 60:
        return None
    return df.tail(days + 60).reset_index(drop=True)


# ============================================================
# Agent 1-3: 时序分析员
# ============================================================

class SequenceAnalyst:
    """时序分析员基类"""
    
    def __init__(self, period_name: str, days_lookback: int, role: str):
        self.period_name = period_name    # "短线(3月)" / "中线(半年)" / "长线(1年)"
        self.days_lookback = days_lookback
        self.role = role                  # short_term / mid_term / long_term
    
    def analyze(self, symbol: str, sequence_tower, price_df: pd.DataFrame,
                news_list: list = None, verbose: bool = False) -> AgentOpinion:
        """分析时序数据"""
        try:
            # 截取对应时间窗口
            n = len(price_df)
            window_start = max(0, n - self.days_lookback)
            window_df = price_df.iloc[window_start:].copy()
            
            # 计算窗口内的指标
            close = window_df['close'].values
            ret_total = (close[-1] - close[0]) / close[0] if len(close) > 1 else 0
            
            # 短期趋势判断 (最近20天)
            short_n = min(20, len(close))
            close_short = close[-short_n:]
            ret_short = (close_short[-1] - close_short[0]) / close_short[0]
            
            # 波动率
            returns = np.diff(close) / close[:-1]
            volatility = np.std(returns) * np.sqrt(252)
            
            # 均线位置
            ma20 = np.mean(close[-20:]) if len(close) >= 20 else close[-1]
            ma60 = np.mean(close[-60:]) if len(close) >= 60 else close[-1]
            price_vs_ma20 = (close[-1] - ma20) / ma20
            price_vs_ma60 = (close[-1] - ma60) / ma60
            
            # 从时序塔获取模型预测
            model_signal = 'HOLD'
            model_conf = 0.5
            model_logit = 0.0
            
            if sequence_tower is not None:
                try:
                    logit = sequence_tower.forward(price_df)
                    if isinstance(logit, (np.ndarray, list)):
                        logit = float(logit[-1]) if len(logit) > 0 else 0.0
                    model_logit = float(logit)
                    model_conf = 1.0 / (1.0 + np.exp(-abs(model_logit)))
                    model_conf = min(model_conf, 0.95)
                    if model_logit > 0.15:
                        model_signal = 'BUY'
                    elif model_logit < -0.15:
                        model_signal = 'SELL'
                    else:
                        model_signal = 'HOLD'
                except Exception:
                    pass
            
            # 综合判断
            reasoning_parts = []
            key_factors = []
            risk_flags = []
            
            if ret_total > 0.03:
                reasoning_parts.append(f"{self.period_name}上涨{ret_total:+.1%}")
                key_factors.append(f"趋势向好 ({ret_total:+.1%})")
            elif ret_total < -0.03:
                reasoning_parts.append(f"{self.period_name}下跌{ret_total:+.1%}")
                risk_flags.append(f"趋势偏弱 ({ret_total:+.1%})")
            else:
                reasoning_parts.append(f"{self.period_name}震荡 ({ret_total:+.1%})")
            
            if ret_short > 0.02:
                reasoning_parts.append(f"近20日上涨{ret_short:+.1%}")
                key_factors.append(f"短期动能强劲 ({ret_short:+.1%})")
            elif ret_short < -0.02:
                reasoning_parts.append(f"近20日下跌{ret_short:+.1%}")
                risk_flags.append(f"短期回调 ({ret_short:+.1%})")
            
            # 均线判断
            if price_vs_ma20 > 0.01:
                reasoning_parts.append(f"站上MA20 ({price_vs_ma20:+.1%})")
                key_factors.append("站上MA20")
            elif price_vs_ma20 < -0.01:
                reasoning_parts.append(f"低于MA20 ({price_vs_ma20:+.1%})")
                risk_flags.append("跌破MA20")
            
            if price_vs_ma60 > 0.02:
                key_factors.append("站上MA60中期向好")
            elif price_vs_ma60 < -0.02:
                risk_flags.append("跌破MA60中期偏弱")
            
            # 合并模型信号
            reasoning_parts.append(f"[模型] {model_signal}(conf={model_conf:.2f})")
            
            # 最终信号 - V2: 放宽时序判断，增加模型信号权重
            model_buy_score = 0.6 if model_signal == 'BUY' else (0.3 if model_signal == 'HOLD' else 0.0)
            model_sell_score = 0.6 if model_signal == 'SELL' else (0.3 if model_signal == 'HOLD' else 0.0)
            trend_score = ret_short * 3 + ret_total * 2
            
            if trend_score > 0.04 or model_buy_score > 0.5:
                signal = 'BUY'
                conf = min(0.50 + abs(trend_score) * 1.5 + model_buy_score * 0.3, 0.85)
            elif trend_score < -0.04 or model_sell_score > 0.5:
                signal = 'SELL'
                conf = min(0.50 + abs(trend_score) * 1.5 + model_sell_score * 0.3, 0.85)
            else:
                signal = 'HOLD'
                conf = 0.50 + abs(trend_score) * 1.0
            
            # 目标价估算
            if signal == 'BUY':
                target_price = close[-1] * (1 + max(abs(ret_short), 0.03))
            elif signal == 'SELL':
                target_price = close[-1] * (1 - max(abs(ret_short), 0.03))
            else:
                target_price = close[-1]
            
            return AgentOpinion(
                agent_name=f"时序分析员-{self.period_name}",
                role=self.role,
                signal=signal,
                confidence=conf,
                target_price=target_price,
                reasoning="; ".join(reasoning_parts),
                key_factors=key_factors,
                risk_flags=risk_flags
            )
        except Exception as e:
            return AgentOpinion(
                agent_name=f"时序分析员-{self.period_name}",
                role=self.role,
                signal='HOLD',
                confidence=0.5,
                reasoning=f"分析异常: {e}"
            )


class SequenceLead:
    """时序分析组长 - 调度3个时序agent并综合"""
    
    def __init__(self):
        self.agents = {
            'short': SequenceAnalyst("短线(3月)", days_lookback=63, role='short_term'),
            'mid': SequenceAnalyst("中线(半年)", days_lookback=126, role='mid_term'),
            'long': SequenceAnalyst("长线(1年)", days_lookback=252, role='long_term'),
        }
    
    def analyze(self, symbol: str, sequence_tower, price_df: pd.DataFrame,
                news_list: list = None, verbose: bool = False) -> AgentGroupReport:
        opinions = []
        for key in ['short', 'mid', 'long']:
            op = self.agents[key].analyze(symbol, sequence_tower, price_df, news_list, verbose)
            opinions.append(op)
        
        # 综合3个时序agent
        buys = sum(1 for o in opinions if o.signal == 'BUY')
        sells = sum(1 for o in opinions if o.signal == 'SELL')
        
        if buys >= 2:
            consensus = 'BUY'
        elif sells >= 2:
            consensus = 'SELL'
        else:
            # 看近期偏向
            if opinions[0].signal == 'BUY':
                consensus = 'BUY'
            elif opinions[0].signal == 'SELL':
                consensus = 'SELL'
            else:
                consensus = 'HOLD'
        
        confs = [o.confidence for o in opinions]
        consensus_conf = _safe_mean(confs)
        
        summary = f"时序分析: {opinions[0].agent_name}({opinions[0].signal}) "
        summary += f"{opinions[1].agent_name}({opinions[1].signal}) "
        summary += f"{opinions[2].agent_name}({opinions[2].signal}) "
        summary += f"→ 综合{consensus}(conf={consensus_conf:.2f})"
        
        return AgentGroupReport(
            group_name="时序分析组",
            opinions=opinions,
            consensus_signal=consensus,
            consensus_confidence=consensus_conf,
            summary=summary
        )


# ============================================================
# Agent 4: 因子分析员
# ============================================================

class FactorAnalyst:
    """因子分析员Agent - 分析量价因子"""
    
    def analyze(self, symbol: str, factor_tower, price_df: pd.DataFrame,
                news_list: list = None, verbose: bool = False) -> AgentOpinion:
        try:
            close = price_df['close'].values.astype(np.float64)
            vol_col = price_df['volume'].values.astype(np.float64) if 'volume' in price_df.columns else np.ones(len(close))
            n = len(close)
            if n < 10:
                return AgentOpinion(agent_name="因子分析员", role='factor', signal='HOLD', confidence=0.5, reasoning="数据不足")
            
            # 获取因子塔信号(V5.5: 使用完整predict()获取ML+规则融合信号)
            factor_signal = 'HOLD'
            factor_conf = 0.5
            ml_score = 0.5
            fused_signal_val = 0.0  # predict()返回的融合信号(-1~1)
            if factor_tower is not None:
                try:
                    # V5.5: 调用完整predict()获取ML+规则融合信号
                    fused_signal_val, _, fused_conf = factor_tower.predict(price_df.iloc[-60:].copy())
                    # 同时获取原始ML分数
                    ml_result = factor_tower._ml_predict(price_df.iloc[-60:].copy())
                    if ml_result is not None and isinstance(ml_result, dict):
                        ml_score = ml_result.get('factor_value', 0.5)
                        factor_signal = ml_result.get('factor_signal', 'HOLD')
                        factor_conf = ml_result.get('ml_confidence', 0.5)
                except Exception:
                    pass
            
            # 计算关键因子
            key_factors = []
            risk_flags = []
            
            # RSI
            delta = np.diff(close[-20:])
            gain = delta[delta > 0].sum() if len(delta[delta > 0]) > 0 else 0
            loss = -delta[delta < 0].sum() if len(delta[delta < 0]) > 0 else 1e-10
            rs = gain / loss if loss > 0 else 100
            rsi = 100 - (100 / (1 + rs))
            
            if rsi > 70:
                risk_flags.append(f"RSI超买 ({rsi:.0f})")
            elif rsi < 30:
                key_factors.append(f"RSI超卖 ({rsi:.0f})")
            
            # 成交量比
            vol_ratio = np.mean(vol_col[-5:]) / np.mean(vol_col[-20:]) if np.mean(vol_col[-20:]) > 0 else 1
            if vol_ratio > 1.5:
                key_factors.append(f"放量 ({vol_ratio:.1f}x)")
            elif vol_ratio < 0.5:
                risk_flags.append(f"缩量 ({vol_ratio:.1f}x)")
            
            # 波动率
            close_recent = close[-21:]
            rets = np.diff(close_recent) / close_recent[:-1]
            vol = np.std(rets) * np.sqrt(252) if len(rets) > 0 else 0
            if vol > 0.4:
                risk_flags.append(f"高波动 ({vol:.1%})")
            
            # 涨跌比
            ret5 = (close[-1] - close[-6]) / close[-6] if n >= 6 else 0
            
            reasoning_parts = [
                f"RSI={rsi:.0f}",
                f"量比={vol_ratio:.1f}x",
                f"波动率={vol:.1%}"
            ]
            if factor_signal != 'HOLD':
                reasoning_parts.append(f"[因子塔] {factor_signal}(conf={factor_conf:.2f})")
            
            # 改进A: ML信号优先路由（ML模型存在时跳过规则降级）— V5.5强化
            ml_available = (factor_tower is not None and
                           hasattr(factor_tower, 'model') and
                           factor_tower.model is not None)

            if ml_available:
                # V5.5: 降低阈值,增强区分度
                if ml_score > 0.53:
                    signal = 'BUY'
                    conf = max(factor_conf, 0.50 + (ml_score - 0.5) * 1.0)
                    key_factors.append(f"[ML因子] 上涨概率{ml_score:.2f} > 0.53")
                elif ml_score < 0.47:
                    signal = 'SELL'
                    conf = max(factor_conf, 0.50 + (0.5 - ml_score) * 1.0)
                    risk_flags.append(f"[ML因子] 上涨概率{ml_score:.2f} < 0.47")
                else:
                    # V5.5: 中性区间也看融合信号方向
                    if fused_signal_val > 0.05:
                        signal = 'BUY'
                        conf = 0.50 + abs(fused_signal_val) * 0.5
                        key_factors.append(f"[ML融合] 偏多(fused={fused_signal_val:+.3f})")
                    elif fused_signal_val < -0.05:
                        signal = 'SELL'
                        conf = 0.50 + abs(fused_signal_val) * 0.5
                        risk_flags.append(f"[ML融合] 偏空(fused={fused_signal_val:+.3f})")
                    else:
                        signal = 'HOLD'
                        conf = 0.52
                reasoning_parts.append(f"[ML={ml_score:.2f},fused={fused_signal_val:+.3f}]")
            else:
                if factor_signal != 'HOLD' and factor_conf > 0.55:
                    signal = factor_signal
                    conf = factor_conf
                elif rsi < 30:
                    signal = 'BUY'
                    conf = 0.58
                    key_factors.append(f"RSI超卖({rsi:.0f})买入信号")
                elif rsi > 75:
                    signal = 'SELL'
                    conf = 0.60
                    risk_flags.append(f"RSI超买({rsi:.0f})卖出信号")
                elif vol_ratio > 1.5 and ret5 > 0.01:
                    signal = 'BUY'
                    conf = 0.55
                    key_factors.append(f"放量上涨({vol_ratio:.1f}x)")
                elif vol_ratio > 1.5 and ret5 < -0.01:
                    signal = 'SELL'
                    conf = 0.55
                    risk_flags.append(f"放量下跌({vol_ratio:.1f}x)")
                elif abs(ret5) < 0.01 and rsi > 45 and rsi < 55:
                    signal = 'HOLD'
                    conf = 0.52
                else:
                    # 看近期方向+RSI
                    if ret5 > 0.005:
                        signal = 'BUY'
                        conf = 0.50 + min(abs(ret5) * 5 + (50 - min(rsi, 50)) * 0.002, 0.25)
                    elif ret5 < -0.005:
                        signal = 'SELL'
                        conf = 0.50 + min(abs(ret5) * 5 + (max(rsi, 50) - 50) * 0.002, 0.25)
                    elif rsi > 55:
                        signal = 'BUY'
                        conf = 0.52
                    elif rsi < 45:
                        signal = 'SELL'
                        conf = 0.52
                    else:
                        signal = 'HOLD'
                        conf = 0.50
            
            target = close[-1] * (1.05 if signal == 'BUY' else (0.95 if signal == 'SELL' else 1.0))
            
            return AgentOpinion(
                agent_name="因子分析员",
                role='factor',
                signal=signal,
                confidence=conf,
                target_price=target,
                reasoning="; ".join(reasoning_parts),
                key_factors=key_factors,
                risk_flags=risk_flags
            )
        except Exception as e:
            return AgentOpinion(
                agent_name="因子分析员",
                role='factor',
                signal='HOLD',
                confidence=0.5,
                reasoning=f"分析异常: {e}"
            )


# ============================================================
# Agent 5: LLM情绪分析员
# ============================================================

class SentimentAnalyst:
    """情绪分析员Agent - 独立调LLM分析新闻/市场/政策/国际行情"""
    
    def analyze(self, symbol: str, sentiment_tower, price_df: pd.DataFrame,
                news_list: list = None, verbose: bool = False, use_llm: bool = True) -> AgentOpinion:
        try:
            close = price_df['close'].values
            current = float(close[-1])
            ret5 = (close[-1] - close[-6]) / close[-6] if len(close) >= 6 else 0
            ret20 = (close[-1] - close[-21]) / close[-21] if len(close) >= 21 else 0
            
            # 回测模式: 快速规则判断，不调LLM不抓新闻
            if not use_llm:
                if ret5 > 0.03:
                    sig, conf = 'BUY', 0.55
                elif ret5 < -0.03:
                    sig, conf = 'SELL', 0.55
                else:
                    sig, conf = 'HOLD', 0.50
                return AgentOpinion(
                    agent_name="情绪分析员", role='sentiment',
                    signal=sig, confidence=conf,
                    reasoning=f"[回测模式] 近5日{ret5:+.1%} 近20日{ret20:+.1%}"
                )
            # === 实时预测模式: 获取新闻 + 调LLM分析 ===
            key_factors = []
            risk_flags = []
            ret60 = (close[-1] - close[-61]) / close[-61] if len(close) >= 61 else 0
            news_text = "无新闻数据"
            if news_list and len(news_list) > 0:
                news_text = "\n".join(f"  - {n if isinstance(n,str) else n.get('title','')[:100]}" for n in news_list[:15])
            else:
                try:
                    from news_aggregator import NewsAggregator
                    code = symbol.replace('.SH','').replace('.SZ','')
                    agg = NewsAggregator()
                    news_result = agg.fetch_all(symbol, code)
                    news_text = agg.to_prompt_text(news_result, max_items=20)
                except Exception:
                    pass
            
            prompt = f"""你是A股情绪分析专家，请分析以下股票的市场情绪并给出判断。

股票: {symbol}
当前价格: {current:.2f}
近期表现: 5日{ret5:+.2%} 20日{ret20:+.2%} 60日{ret60:+.2%}

新闻数据:
{news_text}

请从以下维度分析:
1. 公司公告: 定增/激励/减持/回购等对公司的影响
2. 行业动态: 存储/芯片/AI等行业的政策、需求变化
3. 市场氛围: 大盘情绪、资金流向、板块轮动
4. 风险提示: 需要注意的潜在风险

返回JSON(只返回JSON):
{{
  "signal": "BUY/HOLD/SELL",
  "confidence": 0.xx,
  "reasoning": "综合情绪分析(150字以内)",
  "key_factors": ["利好1", "利好2"],
  "risks": ["风险1", "风险2"],
  "sentiment_score": -1到1(利空到利好)
}}"""
            
            import urllib.request, json as _json
            with open('/Users/liujingsheng/.openclaw/agents/main/agent/models.json') as f:
                config = _json.load(f)
            tencent = config['providers']['tencent-tokenhub']
            api_url = tencent['baseUrl'] + '/chat/completions'
            api_key = tencent['apiKey']
            
            data = _json.dumps({
                "model": "hy3-preview",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 800
            }).encode()
            req = urllib.request.Request(api_url, data=data,
                headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'})
            resp = urllib.request.urlopen(req, timeout=30)
            result = _json.loads(resp.read())
            content = result['choices'][0]['message']['content']
            
            # 解析
            import re
            parsed = {}
            match = re.search(r'\{[^{}]*\}', content)
            if match:
                try:
                    parsed = _json.loads(match.group())
                except:
                    pass
            
            signal = parsed.get('signal', 'HOLD').upper()
            if signal not in ('BUY', 'HOLD', 'SELL'):
                signal = 'HOLD'
            confidence = float(parsed.get('confidence', 0.5))
            reasoning = parsed.get('reasoning', content[:150])
            key_factors = parsed.get('key_factors', [])[:3]
            risk_flags = parsed.get('risks', [])[:3]
            
            return AgentOpinion(
                agent_name="情绪分析员",
                role='sentiment',
                signal=signal,
                confidence=confidence,
                reasoning=f"[LLM情绪] {reasoning[:200]}",
                key_factors=key_factors,
                risk_flags=risk_flags
            )
        except Exception as e:
            # LLM失败降级到价格推断
            if ret5 > 0.03:
                sig, conf = 'BUY', 0.52
            elif ret5 < -0.03:
                sig, conf = 'SELL', 0.52
            else:
                sig, conf = 'HOLD', 0.50
            return AgentOpinion(
                agent_name="情绪分析员",
                role='sentiment',
                signal=sig,
                confidence=conf,
                reasoning=f"[降级] LLM不可用,基于价格推断: 5日{ret5:+.1%}"
            )


# ============================================================
# Agent 6: Transformer分析员
# ============================================================

class TransformerAnalyst:
    """Transformer分析员Agent - 分析Transformer塔输出"""
    
    def analyze(self, symbol: str, transformer_tower, price_df: pd.DataFrame,
                news_list: list = None, verbose: bool = False) -> AgentOpinion:
        try:
            close = price_df['close'].values
            n = len(close)
            
            trans_signal = 'HOLD'
            trans_conf = 0.5
            key_factors = []
            risk_flags = []
            reasoning_parts = []
            
            # 从Transformer塔获取预测
            if transformer_tower is not None and transformer_tower.is_trained:
                try:
                    signal_val, prob, _ = transformer_tower.predict(price_df)
                    trans_conf = float(prob)
                    
                    if signal_val > 0 and trans_conf > 0.52:
                        trans_signal = 'BUY'
                    elif signal_val < 0 and trans_conf > 0.52:
                        trans_signal = 'SELL'
                    else:
                        trans_signal = 'HOLD'
                    
                    reasoning_parts.append(f"[Transformer] prob_up={trans_conf:.3f} → {trans_signal}")
                except Exception:
                    pass
            
            # 补充技术分析 + 偏差校正
            ret20 = (close[-1] - close[-21]) / close[-21] if n >= 21 else 0
            ma20 = np.mean(close[-20:]) if n >= 20 else close[-1]
            price_above_ma20 = close[-1] > ma20
            
            # 偏差校正: 仅当价格>MA20且20日趋势仍强时才校正SELL
            if trans_signal == 'SELL' and price_above_ma20 and ret20 > 0.03:
                trans_conf *= 0.85  # 0.75→0.85,更保守的校正
                risk_flags.append("Trans看空但价格>MA20(偏差校正)")
                if trans_conf < 0.45:  # 校正后太弱→HOLD
                    trans_signal = 'HOLD'
                    trans_conf = 0.50
            elif trans_signal == 'BUY' and not price_above_ma20:
                trans_conf *= 0.80  # 价格在MA20下方,BUY信号轻微降权
                key_factors.append("Trans看多但价格<MA20(弱势反转)")
            
            if trans_signal != 'HOLD' and abs(ret20) > 0.03:
                if trans_signal == 'BUY' and ret20 > 0:
                    trans_conf = min(trans_conf + 0.05, 0.90)
                    key_factors.append("Transformer与趋势共振看多")
                elif trans_signal == 'SELL' and ret20 < 0:
                    trans_conf = min(trans_conf + 0.05, 0.90)
                    risk_flags.append("Transformer与趋势共振看空")
            
            target = close[-1] * (1.05 if trans_signal == 'BUY' else (0.95 if trans_signal == 'SELL' else 1.0))
            
            return AgentOpinion(
                agent_name="Transformer分析员",
                role='transformer',
                signal=trans_signal,
                confidence=trans_conf,
                target_price=target,
                reasoning="; ".join(reasoning_parts) if reasoning_parts else "无Transformer数据",
                key_factors=key_factors,
                risk_flags=risk_flags
            )
        except Exception as e:
            return AgentOpinion(
                agent_name="Transformer分析员",
                role='transformer',
                signal='HOLD',
                confidence=0.5,
                reasoning=f"分析异常: {e}"
            )


# ============================================================
# Agent 7: 基本面分析员
# ============================================================

class FundamentalAnalyst:
    """基本面分析员Agent - 用Tavily+LLM分析PE/PB/ROE/营收等"""
    
    def analyze(self, symbol: str, price_df: pd.DataFrame,
                use_llm: bool = True) -> AgentOpinion:
        try:
            close = price_df['close'].values
            current = float(close[-1])
            ret20 = (close[-1] - close[-21]) / close[-21] if len(close) >= 21 else 0
            ret60 = (close[-1] - close[-61]) / close[-61] if len(close) >= 61 else 0
            
            if not use_llm:
                # 回测快速路径: 用趋势推断
                if ret20 > 0.10 and ret60 > 0:
                    sig, conf = 'BUY', 0.55
                elif ret20 < -0.10:
                    sig, conf = 'SELL', 0.55
                else:
                    sig, conf = 'HOLD', 0.50
                return AgentOpinion(
                    agent_name="基本面分析员", role='fundamental',
                    signal=sig, confidence=conf,
                    reasoning=f"[回测模式] 20日{ret20:+.1%} 60日{ret60:+.1%}"
                )
            
            # LLM模式: Tavily搜索+LLM分析
            import yaml, json as _json, urllib.request, re
            from pathlib import Path as _Path
            
            # 1. Tavily搜基本面
            funda_text = ""
            try:
                config_path = _Path.home() / '.openclaw' / 'config.yaml'
                with open(config_path) as f:
                    config = yaml.safe_load(f)
                tavily_cfg = config['skills']['entries']['tavily']
                if tavily_cfg.get('enabled') and tavily_cfg.get('apiKey'):
                    data = _json.dumps({
                        'query': f'{symbol} PE PB ROE 营收 净利润 基本面 财务数据 估值 2025 2026',
                        'search_depth': 'advanced', 'topic': 'general',
                        'max_results': 5, 'include_answer': True,
                    }).encode()
                    req = urllib.request.Request('https://api.tavily.com/search', data=data,
                        headers={'Authorization': f'Bearer {tavily_cfg["apiKey"]}', 'Content-Type': 'application/json'})
                    resp = urllib.request.urlopen(req, timeout=15)
                    tv_result = _json.loads(resp.read())
                    funda_text = tv_result.get('answer', '')[:500] + '\n'
                    for item in tv_result.get('results', [])[:3]:
                        funda_text += f"  - {item.get('title','')[:100]}: {item.get('content','')[:200]}\n"
            except Exception:
                pass
            
            if not funda_text:
                return AgentOpinion(
                    agent_name="基本面分析员", role='fundamental',
                    signal='HOLD', confidence=0.50,
                    reasoning="暂无基本面数据"
                )
            
            # 2. LLM分析
            prompt = f"""你是A股基本面分析专家，基于以下财务信息分析{symbol}的投资价值。

当前价格: {current:.2f}

基本面信息:
{funda_text}

请从以下维度分析:
1. 估值水平: PE/PB是否合理
2. 成长性: 营收/利润增速趋势
3. 盈利能力: ROE/毛利率
4. 行业地位: 市占率/竞争力

返回JSON(只返回JSON):
{{
  "signal": "BUY/HOLD/SELL",
  "confidence": 0.xx,
  "reasoning": "基本面分析结论(150字内)",
  "key_factors": ["利好1", "利好2"],
  "risks": ["风险1", "风险2"]
}}"""
            
            with open('/Users/liujingsheng/.openclaw/agents/main/agent/models.json') as f:
                config = _json.load(f)
            tencent = config['providers']['tencent-tokenhub']
            api_url = tencent['baseUrl'] + '/chat/completions'

            llm_data = _json.dumps({
                "model": "hy3-preview",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2, "max_tokens": 600
            }).encode()
            req = urllib.request.Request(api_url, data=llm_data,
                headers={'Authorization': f'Bearer {tencent["apiKey"]}', 'Content-Type': 'application/json'})
            resp = urllib.request.urlopen(req, timeout=30)
            result = _json.loads(resp.read())
            content = result['choices'][0]['message']['content']

            parsed = {}
            match = re.search(r'\{[^{}]*\}', content)
            if match:
                try: parsed = _json.loads(match.group())
                except: pass

            signal = parsed.get('signal', 'HOLD').upper()
            if signal not in ('BUY', 'HOLD', 'SELL'): signal = 'HOLD'
            confidence = float(parsed.get('confidence', 0.5))
            reasoning = parsed.get('reasoning', content[:150])
            
            return AgentOpinion(
                agent_name="基本面分析员",
                role='fundamental',
                signal=signal,
                confidence=confidence,
                reasoning=f"[基本面LLM] {reasoning[:200]}",
                key_factors=parsed.get('key_factors', [])[:3],
                risk_flags=parsed.get('risks', [])[:3]
            )
        except Exception as e:
            return AgentOpinion(
                agent_name="基本面分析员", role='fundamental',
                signal='HOLD', confidence=0.5,
                reasoning=f"[降级] {str(e)[:60]}"
            )


# ============================================================
# Agent 8: 回测分析员
# ============================================================

class BacktestAnalyst:
    """回测分析员(LLM) - 分析历史回测数据，诊断策略弱点"""
    
    def analyze(self, symbol: str, backtest_results: list = None, verbose: bool = False,
                use_llm: bool = True) -> AgentOpinion:
        if not backtest_results:
            # 无回测数据时无法判断，让StockDirector传price_df进来
            return AgentOpinion(
                agent_name="回测分析员", role='backtest',
                signal='HOLD', confidence=0.40,
                reasoning="无回测数据(需改造数据链路)"
            )
        
        stock_bt = [r for r in backtest_results if r.get('s','') == symbol]
        if not stock_bt:
            return AgentOpinion(
                agent_name="回测分析员", role='backtest',
                signal='HOLD', confidence=0.40,
                reasoning=f"{symbol}不在回测池中"
            )
        
        bt = stock_bt[0]
        ret = bt.get('ret', 0)
        trades = bt.get('trades', 0)
        sigs = bt.get('signals', {})
        total_sigs = sum(sigs.values()) if sigs else 0
        buy_pct = sigs.get('BUY', 0) / max(total_sigs, 1)
        sell_pct = sigs.get('SELL', 0) / max(total_sigs, 1)
        
        if not use_llm:
            # 规则模式：根据回测收益和信号分布综合判断
            # 收益好+BUY率高→继续看多；收益差+SELL率高→继续看空
            if ret > 0.02 or (buy_pct > 0.5 and ret > -0.01):
                sig, conf = 'BUY', min(0.50 + abs(ret) * 3 + buy_pct * 0.2, 0.78)
            elif ret < -0.02 or (sell_pct > 0.5 and ret < 0.01):
                sig, conf = 'SELL', min(0.50 + abs(ret) * 3 + sell_pct * 0.2, 0.78)
            else:
                sig, conf = 'HOLD', 0.50 + abs(ret) * 2
            return AgentOpinion(
                agent_name="回测分析员", role='backtest',
                signal=sig, confidence=conf,
                reasoning=f"回测收益{ret:+.1%}, 交易{trades}次, B{buy_pct:.0%}/S{sell_pct:.0%} → {sig}"
            )
        
        # LLM分析
        prompt = f"""你是量化回测分析专家，分析{symbol}的180天回测结果。

回测数据: 收益{ret*100:+.1f}% 交易{trades}次 BUY率{buy_pct:.0%} SELL率{sell_pct:.0%} 信号分布: {json.dumps(sigs)}

请诊断:
1. 策略在这只股票上的表现如何？
2. 信号分布是否合理？(BUY/SELL/HOLD比例)
3. 是否存在过度交易或交易不足？
4. 改进建议

返回JSON: {{"signal":"BUY/HOLD/SELL","confidence":0.xx,"reasoning":"诊断结论(100字)","key_factors":[],"risks":[]}}"""
        return self._call_llm_agent("回测分析员", "backtest", prompt)
    
    @staticmethod
    def _call_llm_agent(name: str, role: str, prompt: str) -> AgentOpinion:
        return QuantRDDirector._call_llm_agent(name, role, prompt)


# ============================================================
# Agent 9: 模型改进员
# ============================================================

class ModelImprover:
    """模型改进员(LLM) - 诊断模型信号分布问题，建议参数调整"""
    
    def analyze(self, symbol: str, sequence_tower, transformer_tower,
                price_df: pd.DataFrame, verbose: bool = False,
                use_llm: bool = True) -> AgentOpinion:
        close = price_df['close'].values
        current = float(close[-1])
        ret20 = (close[-1] - close[-21]) / close[-21] if len(close) >= 21 else 0
        
        seq_info = "未知"
        if sequence_tower is not None:
            try:
                preds, conf = sequence_tower.predict(price_df)
                pred_price = float(np.mean(preds)) if hasattr(preds, '__len__') else float(preds)
                ret_exp = (pred_price - current) / current
                seq_info = f"Seq预测{ret_exp:+.1%}(conf={conf:.2f})"
            except: pass
        
        trans_info = "未知"
        if transformer_tower is not None:
            try:
                sv, prob, _ = transformer_tower.predict(price_df)
                trans_info = f"Trans prob={prob:.2f} direction={'bull' if sv>0 else 'bear'}"
            except: pass
        
        prompt = f"""你是量化模型改进专家，诊断{symbol}的模型表现。

当前价{current:.2f} 20日收益{ret20:+.2%}
时序塔: {seq_info}
Transformer: {trans_info}

请诊断:
1. 模型信号与实际走势是否一致?
2. 时序塔和Transformer谁的信号更可靠?
3. 是否需要重新训练? 建议什么参数(epochs/lr)?

返回JSON: {{"signal":"BUY/HOLD/SELL","confidence":0.xx,"reasoning":"诊断结论(100字)","key_factors":[],"risks":[]}}"""
        if not use_llm:
            # 规则模式：综合Seq+Trans方向+价格趋势
            seq_signal = 'HOLD'
            if seq_info != "未知" and '预测' in seq_info:
                try:
                    ret_exp_str = seq_info.split('预测')[1].split('(')[0]
                    ret_exp_val = float(ret_exp_str.rstrip('%')) / 100
                    if ret_exp_val > 0.01: seq_signal = 'BUY'
                    elif ret_exp_val < -0.01: seq_signal = 'SELL'
                except: pass
            trans_signal = 'HOLD'
            if 'bull' in trans_info: trans_signal = 'BUY'
            elif 'bear' in trans_info: trans_signal = 'SELL'
            # 价格趋势
            price_signal = 'HOLD'
            if ret20 > 0.03: price_signal = 'BUY'
            elif ret20 < -0.03: price_signal = 'SELL'
            # 三取二
            from collections import Counter
            vote = Counter([seq_signal, trans_signal, price_signal])
            sig = vote.most_common(1)[0][0]
            conf = 0.45 + vote[sig] * 0.10
            return AgentOpinion(
                agent_name="模型改进员", role='model_improver',
                signal=sig, confidence=conf,
                reasoning=f"Seq:{seq_signal} Trans:{trans_signal} Trend:{price_signal} → {sig}"
            )
        return self._call_llm_agent("模型改进员", "model_improver", prompt)
    
    @staticmethod
    def _call_llm_agent(name: str, role: str, prompt: str) -> AgentOpinion:
        return QuantRDDirector._call_llm_agent(name, role, prompt)


# ============================================================
# Agent 10: 预测改进员
# ============================================================

class PredictionImprover:
    """预测改进员(LLM) - 对比历史预测与实际走势，修正预测偏差"""
    
    def analyze(self, symbol: str, price_df: pd.DataFrame,
                verbose: bool = False, use_llm: bool = True) -> AgentOpinion:
        close = price_df['close'].values
        current = float(close[-1])
        n = len(close)
        ret5 = (close[-1]-close[-6])/close[-6] if n>=6 else 0
        ret20 = (close[-1]-close[-21])/close[-21] if n>=21 else 0
        ret60 = (close[-1]-close[-61])/close[-61] if n>=61 else 0
        
        # 计算近期预测准确率
        acc_info = ""
        if n >= 40:
            correct = sum(1 for i in range(n-35,n-5,5) if (close[i]>close[i-5] if i>=5 else True)==(close[min(i+5,n-1)]>close[i]))
            total = max((n-35)//5, 1)
            acc = correct / total
            acc_info = f"近期方向准确率{acc:.0%}({correct}/{total})"
        
        prompt = f"""你是预测精度改进专家，分析{symbol}的预测表现。

当前价{current:.2f} 5日{ret5:+.2%} 20日{ret20:+.2%} 60日{ret60:+.2%}
{acc_info}

请诊断:
1. 近期预测是否存在系统性偏差?
2. 是过度乐观还是过度悲观?
3. 如何修正预测偏差?(置信度校准/阈值调整/信号过滤)

返回JSON: {{"signal":"BUY/HOLD/SELL","confidence":0.xx,"reasoning":"诊断结论(100字)","key_factors":[],"risks":[]}}"""
        if not use_llm:
            # 规则模式：多时间框架趋势+均线位置综合判断
            ma20 = float(np.mean(close[-20:])) if n >= 20 else current
            above_ma20 = current > ma20
            # 信号逻辑: 中期主导+短期确认+长期定锚
            trend_score = ret20 * 4 + ret60 * 3 + ret5 * 2
            if trend_score > 0.03:
                sig, conf = 'BUY', min(0.50 + trend_score * 2, 0.75)
            elif trend_score < -0.03:
                sig, conf = 'SELL', min(0.50 + abs(trend_score) * 2, 0.75)
            elif above_ma20 and ret5 > 0:
                sig, conf = 'BUY', 0.48
            elif not above_ma20 and ret5 < 0:
                sig, conf = 'SELL', 0.48
            else:
                sig, conf = 'HOLD', 0.50
            return AgentOpinion(
                agent_name="预测改进员", role='prediction_improver',
                signal=sig, confidence=conf,
                reasoning=f"5日{ret5:+.2%} 20日{ret20:+.2%} 60日{ret60:+.2%} MA20:{'上' if above_ma20 else '下'} → {sig}"
            )
        return self._call_llm_agent("预测改进员", "prediction_improver", prompt)
    
    @staticmethod
    def _call_llm_agent(name: str, role: str, prompt: str) -> AgentOpinion:
        return QuantRDDirector._call_llm_agent(name, role, prompt)


# ============================================================
# Agent 11: 量化研发经理
# ============================================================

class QuantRDDirector:
    """量化研发经理(LLM) - 综合研发团队意见，给出策略优化建议"""
    
    def analyze(self, symbol: str, backtest_opinion: AgentOpinion,
                model_opinion: AgentOpinion, prediction_opinion: AgentOpinion,
                verbose: bool = False, use_llm: bool = True) -> AgentOpinion:
        
        if not use_llm:
            # 规则：取三个子Agent的投票多数
            votes = [backtest_opinion.signal, model_opinion.signal, prediction_opinion.signal]
            from collections import Counter
            c = Counter(votes)
            sig = c.most_common(1)[0][0]
            # 置信度：全票一致>2:1>分散
            agreement = c[sig] / len(votes)  # 0.33~1.0
            conf = 0.45 + agreement * 0.30
            return AgentOpinion(
                agent_name="量化研发经理", role='rd_director',
                signal=sig, confidence=conf,
                reasoning=f"回测:{backtest_opinion.signal}({backtest_opinion.confidence:.2f}) + 模型:{model_opinion.signal}({model_opinion.confidence:.2f}) + 预测:{prediction_opinion.signal}({prediction_opinion.confidence:.2f}) → {sig}"
            )
        
        prompt = f"""你是量化研发经理，研发团队对{symbol}的分析如下:

回测分析员: {backtest_opinion.signal}({backtest_opinion.confidence:.2f}) - {backtest_opinion.reasoning}
模型改进员: {model_opinion.signal}({model_opinion.confidence:.2f}) - {model_opinion.reasoning}
预测改进员: {prediction_opinion.signal}({prediction_opinion.confidence:.2f}) - {prediction_opinion.reasoning}

请综合判断:
1. 该股票策略是否需要调整?
2. 最终买卖建议?
3. 给出1-3条可执行的优化建议

返回JSON: {{"signal":"BUY/HOLD/SELL","confidence":0.xx,"reasoning":"综合结论(100字)","key_factors":["建议1","建议2"],"risks":["风险1"]}}"""
        return self._call_llm_agent("量化研发经理", "rd_director", prompt)
    
    @staticmethod
    def _call_llm_agent(name: str, role: str, prompt: str) -> AgentOpinion:
        """通用LLM Agent调用，加载专属agent.md作为system prompt"""
        try:
            import urllib.request, json as _json, re
            from pathlib import Path as _Path
            
            # 加载agent专属system prompt — 自动识别目录
            dev_roles = ['backtest_analyst','model_improver','prediction_improver','rd_director','model_coder','prediction_coder']
            analysis_roles = ['short_term','mid_term','long_term','factor','sentiment','transformer','fundamental']
            
            if role in dev_roles:
                agent_md_path = _Path(__file__).parent.parent / 'agents' / 'dev_team' / f'{role}.md'
            elif role in analysis_roles:
                agent_md_path = _Path(__file__).parent.parent / 'agents' / 'analysis_team' / f'{role}.md'
            else:
                agent_md_path = _Path(__file__).parent.parent / 'agents' / f'{role}.md'
            
            system_prompt = ""
            if agent_md_path.exists():
                system_prompt = agent_md_path.read_text()
            
            with open('/Users/liujingsheng/.openclaw/agents/main/agent/models.json') as f:
                config = _json.load(f)
            tencent = config['providers']['tencent-tokenhub']
            api_url = tencent['baseUrl'] + '/chat/completions'

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            data = _json.dumps({
                "model": "hy3-preview",
                "messages": messages,
                "temperature": 0.2, "max_tokens": 800
            }).encode()
            req = urllib.request.Request(api_url, data=data,
                headers={'Authorization': f'Bearer {tencent["apiKey"]}', 'Content-Type': 'application/json'})
            resp = urllib.request.urlopen(req, timeout=30)
            result = _json.loads(resp.read())
            content = result['choices'][0]['message']['content']
            
            parsed = {}
            match = re.search(r'\{[^{}]*\}', content)
            if match:
                try: parsed = _json.loads(match.group())
                except: pass
            
            signal = parsed.get('signal', 'HOLD').upper()
            if signal not in ('BUY', 'HOLD', 'SELL'): signal = 'HOLD'
            
            # 提取新字段
            reasoning = parsed.get('reasoning') or parsed.get('diagnosis') or parsed.get('final_diagnosis', content[:100])
            key_factors = (parsed.get('suggestions') or parsed.get('action_items') or [])[:3]
            risk_flags = parsed.get('risks', [])[:3]
            
            return AgentOpinion(
                agent_name=name, role=role,
                signal=signal,
                confidence=float(parsed.get('confidence', 0.5)),
                reasoning=f"[LLM] {reasoning}",
                key_factors=key_factors,
                risk_flags=risk_flags
            )
        except Exception as e:
            return AgentOpinion(
                agent_name=name, role=role,
                signal='HOLD', confidence=0.5,
                reasoning=f"[降级] {str(e)[:60]}"
            )


# ============================================================
# 股票分析主管 Agent
# ============================================================

class StockDirector:
    """股票分析主管 - 综合所有agent意见，给出推荐"""
    
    def __init__(self):
        self.sequence_lead = SequenceLead()
        self.factor_analyst = FactorAnalyst()
        self.sentiment_analyst = SentimentAnalyst()
        self.transformer_analyst = TransformerAnalyst()
        self.fundamental_analyst = FundamentalAnalyst()
        self.backtest_analyst = BacktestAnalyst()
        self.model_improver = ModelImprover()
        self.prediction_improver = PredictionImprover()
        self.rd_director = QuantRDDirector()
        
        # Agent权重 - V5.5: 因子权重从0.12提升到0.18(ML增强)
        self.agent_weights = {
            'short_term': 0.15,
            'mid_term': 0.12,
            'long_term': 0.06,
            'factor': 0.18,       # V5.5: 0.12→0.18 ML增强
            'sentiment': 0.06,
            'transformer': 0.12,
            'fundamental': 0.08,  # V5.5: 0.10→0.08
            'backtest': 0.04,
            'model_improver': 0.04,
            'prediction_improver': 0.04,
            'rd_director': 0.04,
        }
    
    def analyze(self, symbol: str, sequence_tower, factor_tower,
                sentiment_tower, transformer_tower,
                price_df: pd.DataFrame, news_list: list = None,
                verbose: bool = False, use_llm: bool = True) -> DirectorReport:
        
        all_opinions = []
        
        # 1. 时序分析组 (3个agent)
        seq_report = self.sequence_lead.analyze(
            symbol, sequence_tower, price_df, news_list, verbose
        )
        all_opinions.extend(seq_report.opinions)
        
        # 2. 因子分析员
        factor_op = self.factor_analyst.analyze(
            symbol, factor_tower, price_df, news_list, verbose
        )
        all_opinions.append(factor_op)
        
        # 3. 情绪分析员
        sent_op = self.sentiment_analyst.analyze(
            symbol, sentiment_tower, price_df, news_list, verbose, use_llm=use_llm
        )
        all_opinions.append(sent_op)
        
        # 4. Transformer分析员
        trans_op = self.transformer_analyst.analyze(
            symbol, transformer_tower, price_df, news_list, verbose
        )
        all_opinions.append(trans_op)
        
        # 5. 基本面分析员
        funda_op = self.fundamental_analyst.analyze(symbol, price_df, use_llm=use_llm)
        all_opinions.append(funda_op)
        
        # 6. 研发团队 (回测+模型+预测+经理)
        # 回测分析员需要历史回测结果
        backtest_results = getattr(self, '_backtest_results', None)
        bt_op = self.backtest_analyst.analyze(symbol, backtest_results, verbose, use_llm=use_llm)
        all_opinions.append(bt_op)
        
        model_op = self.model_improver.analyze(symbol, sequence_tower, transformer_tower, price_df, verbose, use_llm=use_llm)
        all_opinions.append(model_op)
        
        pred_op = self.prediction_improver.analyze(symbol, price_df, verbose, use_llm=use_llm)
        all_opinions.append(pred_op)
        
        rd_op = self.rd_director.analyze(symbol, bt_op, model_op, pred_op, verbose, use_llm=use_llm)
        all_opinions.append(rd_op)
        
        # === 综合决策 (LLM or 规则) ===
        current = float(price_df['close'].iloc[-1])
        
        if use_llm:
            signal, confidence, target_low, target_high, reasoning, buy_score, sell_score, hold_score = \
                self._llm_decide(symbol, current, all_opinions, price_df)
        else:
            signal, confidence, target_low, target_high, reasoning, buy_score, sell_score, hold_score = \
                self._rule_decide(current, all_opinions, price_df)
        
        # 关键支撑/阻力
        close_arr = price_df['close'].values
        ma20 = np.mean(close_arr[-20:]) if len(close_arr) >= 20 else current
        ma60 = np.mean(close_arr[-60:]) if len(close_arr) >= 60 else current
        key_support = min(ma20, ma60)
        key_resistance = max(ma20, ma60)
        
        # 风险评估
        all_risks = []
        for op in all_opinions:
            all_risks.extend(op.risk_flags)
        
        if len(all_risks) >= 4:
            risk_level = 'high'
        elif len(all_risks) >= 2:
            risk_level = 'medium'
        else:
            risk_level = 'low'
        
        # 汇总理由（LLM模式用LLM返回的reasoning，规则模式用下面）
        if not use_llm:
            reasons = []
            for op in all_opinions:
                reasons.append(f"[{op.agent_name}] {op.signal}(conf={op.confidence:.2f})")
            reasoning = "\n".join(reasons) + f"\n\n综合: BUY={buy_score:.2f} SELL={sell_score:.2f} HOLD={hold_score:.2f}"
        
        return DirectorReport(
            symbol=symbol,
            opinions=all_opinions,
            franchise_director=self,
            final_signal=signal,
            final_confidence=confidence,
            target_price_range=(target_low, target_high),
            buy_confidence=buy_score,
            sell_confidence=sell_score,
            hold_confidence=hold_score,
            reasoning=reasoning,
            risk_level=risk_level,
            key_support=key_support,
            key_resistance=key_resistance
        )
    
    def _rule_decide(self, current: float, all_opinions: list, price_df: pd.DataFrame):
        """规则综合判断 — raw加权分比较,避免归一化扭曲"""
        buy_score = 0.0
        sell_score = 0.0
        hold_score = 0.0
        
        for op in all_opinions:
            w = self.agent_weights.get(op.role, 0.10)
            score = op.confidence * w
            if op.signal == 'BUY':
                buy_score += score
            elif op.signal == 'SELL':
                sell_score += score
            else:
                hold_score += score
        
        # 不归一化,直接比较raw分 + 最小信号强度门槛
        max_raw = max(buy_score, sell_score, hold_score)
        if max_raw < 0.15:  # 信号太弱→HOLD (P3: 0.12→0.15)
            signal = 'HOLD'
            confidence = 0.45
        elif buy_score > sell_score and buy_score > hold_score:
            signal = 'BUY'
            confidence = min(buy_score * 2.5, 0.85)
        elif sell_score > buy_score and sell_score >= hold_score:
            signal = 'SELL'
            confidence = min(sell_score * 2.5, 0.85)
        else:
            signal = 'HOLD'
            confidence = 0.50
        
        buys = [o.target_price for o in all_opinions if o.signal == 'BUY' and o.target_price > 0]
        sells = [o.target_price for o in all_opinions if o.signal == 'SELL' and o.target_price > 0]
        
        if signal == 'BUY':
            target_low = current * 1.03
            target_high = max(buys) if buys else current * 1.08
        elif signal == 'SELL':
            target_low = min(sells) if sells else current * 0.92
            target_high = current * 0.97
        else:
            target_low = current * 0.97
            target_high = current * 1.03
        
        return signal, confidence, target_low, target_high, "", buy_score, sell_score, hold_score
    
    def _llm_decide(self, symbol: str, current: float, all_opinions: list, price_df: pd.DataFrame):
        """分析主管(Hy3 / Tencent TokenHub) — 加载analysis_director.md，综合11Agent意见"""
        try:
            # 加载分析主管专属system prompt
            from pathlib import Path as _Path
            sys_prompt = ""
            director_md = _Path(__file__).parent.parent / 'agents' / 'analysis_director.md'
            if director_md.exists():
                sys_prompt = director_md.read_text()
            
            agent_text = ""
            for i, op in enumerate(all_opinions):
                agent_text += f"""
{i+1}. {op.agent_name}
   信号: {op.signal}
   置信度: {op.confidence:.2f}
   理由: {op.reasoning}
   利好: {', '.join(op.key_factors) if op.key_factors else '无'}
   风险: {', '.join(op.risk_flags) if op.risk_flags else '无'}
"""
            
            close = price_df['close'].values
            ret5 = (close[-1] - close[-6]) / close[-6] if len(close) >= 6 else 0
            ret20 = (close[-1] - close[-21]) / close[-21] if len(close) >= 21 else 0
            ma20 = float(np.mean(close[-20:])) if len(close) >= 20 else current
            
            prompt = f"""请综合以下11位Agent的意见，对{symbol}做出最终判断。

当前价格: {current:.2f}
20日均线: {ma20:.2f}
近5日收益: {ret5:+.2%}
近20日收益: {ret20:+.2%}

所有Agent意见:
{agent_text}

请按你的角色定义输出JSON。"""
            
            import urllib.request, re as _re
            with open('/Users/liujingsheng/.openclaw/agents/main/agent/models.json') as f:
                config2 = json.load(f)
            tencent = config2['providers']['tencent-tokenhub']
            api_url = tencent['baseUrl'] + '/chat/completions'
            api_key = tencent['apiKey']
            
            messages = []
            if sys_prompt:
                messages.append({"role": "system", "content": sys_prompt})
            messages.append({"role": "user", "content": prompt})
            
            data = json.dumps({
                "model": "hy3-preview",
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": 800
            }).encode()
            
            req = urllib.request.Request(api_url, data=data,
                headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'})
            resp = urllib.request.urlopen(req, timeout=60)
            result = json.loads(resp.read())
            content = result['choices'][0]['message']['content']
            
            # 用通用JSON提取(支持嵌套)
            from debate_predictor import _extract_json
            parsed = _extract_json(content)
            if parsed:
                signal = parsed.get('signal', 'HOLD').upper()
                if signal not in ('BUY', 'HOLD', 'SELL'):
                    signal = 'HOLD'
                confidence = float(parsed.get('confidence', 0.5))
                target_low = float(parsed.get('target_low', current * 0.97))
                target_high = float(parsed.get('target_high', current * 1.03))
                reasoning = parsed.get('reasoning', f'LLM综合: {signal}')
                buy_score = float(parsed.get('buy_prob', 0.33))
                sell_score = float(parsed.get('sell_prob', 0.33))
                hold_score = float(parsed.get('hold_prob', 0.34))
                return signal, confidence, target_low, target_high, f"[LLM主管] {reasoning}", buy_score, sell_score, hold_score
        except Exception:
            pass
        return self._rule_decide(current, all_opinions, price_df)


# ============================================================
# 股票量化分析经理 Agent - 最终决策
# ============================================================

class QuantManager:
    """量化分析经理 - 最终决策: 价格预测 + 买卖信号 + 仓位"""
    
    def __init__(self, capital: float = 100000, risk_tolerance: float = 0.5):
        self.capital = capital
        self.risk_tolerance = risk_tolerance  # 0-1, 越高越激进
        self.director = StockDirector()
    
    def decide(self, symbol: str, sequence_tower, factor_tower,
               sentiment_tower, transformer_tower,
               price_df: pd.DataFrame, news_list: list = None,
               verbose: bool = False) -> QuantManagerDecision:
        
        # 获取主管综合报告
        report = self.director.analyze(
            symbol, sequence_tower, factor_tower,
            sentiment_tower, transformer_tower,
            price_df, news_list, verbose
        )
        
        current_price = float(price_df['close'].iloc[-1])
        signal = report.final_signal
        confidence = report.final_confidence
        
        # 经理决策: 在主管基础上做最终调整
        # 1. 风险调整
        if report.risk_level == 'high':
            confidence *= 0.80
            if signal == 'BUY':
                # 高风险下只有HOLD
                if confidence < 0.45:
                    signal = 'HOLD'
        elif report.risk_level == 'medium':
            confidence *= 0.90
        
        # 2. 目标价计算
        target_low, target_high = report.target_price_range
        if signal == 'BUY':
            target_price = target_high * 0.90 + target_low * 0.10
        elif signal == 'SELL':
            target_price = target_high * 0.10 + target_low * 0.90
        else:
            target_price = current_price
        
        # 3. 止损位
        if signal == 'BUY':
            stop_loss = report.key_support * 0.95
        elif signal == 'SELL':
            stop_loss = report.key_resistance * 1.05
        else:
            stop_loss = current_price * 0.92
        
        # 4. 仓位比例 (基于置信度+风险)
        base_position = 0.30 if confidence > 0.65 else 0.15
        
        if report.risk_level == 'high':
            position_pct = base_position * 0.5 * self.risk_tolerance
        elif report.risk_level == 'medium':
            position_pct = base_position * 0.8 * self.risk_tolerance
        else:
            position_pct = base_position * self.risk_tolerance
        
        if signal == 'HOLD':
            position_pct = 0.0
        elif signal == 'SELL':
            position_pct = -position_pct  # 做空建议
        
        # 5. Agent投票记录
        agent_votes = {}
        for op in report.opinions:
            agent_votes[op.agent_name] = op.signal
        
        # 6. 汇总理由
        reasoning = (
            f"【{symbol} 量化分析经理决策】\n"
            f"股票分析主管推荐: {report.final_signal}(conf={report.final_confidence:.2f})\n"
            f"目标区间: {target_low:.2f}~{target_high:.2f}\n"
            f"风险等级: {report.risk_level}\n"
            f"---\n"
            f"{report.reasoning}"
        )
        
        return QuantManagerDecision(
            symbol=symbol,
            signal=signal,
            confidence=confidence,
            target_price=target_price,
            stop_loss=stop_loss,
            position_pct=position_pct,
            reasoning=reasoning,
            risk_warnings=[r for op in report.opinions for r in op.risk_flags],
            agent_votes=agent_votes
        )


# ============================================================
# 便捷预测函数
# ============================================================

def multi_agent_predict(symbol: str, price_df: pd.DataFrame = None,
                        news_list: list = None, verbose: bool = False) -> dict:
    """
    多Agent预测入口
    
    返回:
        dict with: signal, confidence, target_price, stop_loss, 
                   position_pct, reasoning, agent_votes
    """
    from data_loader import DataLoader
    from sequence_tower import SequenceTower
    from factor_tower import FactorTower
    from llm_sentiment_tower import LLMSentimentTower
    from transformer_tower_pytorch import TransformerTowerPyTorch
    
    # 加载数据
    if price_df is None:
        loader = DataLoader(cache_dir='data')
        price_df = loader.load_price_data(symbol, days=360)
        if price_df is None or len(price_df) < 60:
            return {'signal': 'HOLD', 'confidence': 0.0, 'reasoning': '数据不足'}
    
    # 加载各塔
    MODEL_DIR = BASE_DIR / 'models'
    code = symbol.replace('.SH', '').replace('.SZ', '')
    
    seq = SequenceTower(sequence_length=60, forecast_horizon=1, feature_size=48)
    seq.load(str(MODEL_DIR / f'{code}_sequence.pth'))
    
    factor = FactorTower(code=code)
    
    sentiment = LLMSentimentTower()
    
    trans_path = MODEL_DIR / f'transformer_pytorch_{code}.pth'
    if trans_path.exists():
        trans = TransformerTowerPyTorch(
            d_model=64, num_heads=4, num_layers=3,
            d_ff=256, dropout=0.1,
            sequence_length=60, forecast_horizon=5, feature_size=48
        )
        trans.load_model(str(trans_path))
    else:
        trans = None
    
    # 执行多Agent决策
    manager = QuantManager()
    decision = manager.decide(
        symbol, seq, factor, sentiment, trans,
        price_df, news_list, verbose
    )
    
    return {
        'symbol': symbol,
        'signal': decision.signal,
        'confidence': decision.confidence,
        'target_price': decision.target_price,
        'stop_loss': decision.stop_loss,
        'position_pct': decision.position_pct,
        'reasoning': decision.reasoning,
        'agent_votes': decision.agent_votes,
        'risk_warnings': decision.risk_warnings
    }