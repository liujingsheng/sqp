"""Phase 3-8: Add missing features to Web UI"""
with open('web/index.html') as f:
    h = f.read()

# Add nav links for risk, strategy, fundamental pages
nav_links_to_add = [
    ('<a onclick="showPage(\'health\')">监控</a>',
     '<a onclick="showPage(\'risk\')">风控</a><a onclick="showPage(\'strategy\')">策略</a><a onclick="showPage(\'fundamental\')">基本面</a><a onclick="showPage(\'health\')">监控</a>'),
]

for old_nav, new_nav in nav_links_to_add:
    h = h.replace(old_nav, new_nav)

# === Risk page HTML ===
risk_html = '''<div id="page-risk" class="page">
  <div class="cards" id="risk-cards"></div>
  <div class="search-box">
    <input id="risk-code" placeholder="股票代码" value="301308.SZ" style="flex:1">
    <input id="risk-qty" type="number" placeholder="数量" value="100" style="max-width:120px">
    <button class="btn-primary" onclick="checkTrade()">检查</button>
  </div>
  <div id="risk-result"></div>
</div>
'''

# === Strategy page HTML ===
strategy_html = '''<div id="page-strategy" class="page">
  <div class="search-box">
    <input id="strat-code" placeholder="股票代码" value="600519.SH">
    <button class="btn-primary" onclick="loadStrategy()">分析</button>
  </div>
  <div id="strat-templates"></div>
  <div id="strat-result"></div>
  <div id="strat-ab" style="margin-top:16px"></div>
</div>
'''

# === Fundamental page HTML ===
fund_html = '''<div id="page-fundamental" class="page">
  <div class="search-box">
    <input id="fund-code" placeholder="股票代码" value="600519.SH">
    <button class="btn-primary" onclick="loadFundamental()">分析</button>
  </div>
  <div id="fund-result"></div>
</div>
'''

# Insert pages before health page
health_marker = '<div id="page-health" class="page">'
h = h.replace(health_marker, risk_html + strategy_html + fund_html + health_marker)

# === JS functions for new pages ===
js_block = """
async function checkTrade() {
  const code = document.getElementById("risk-code").value.trim().toUpperCase();
  const qty = document.getElementById("risk-qty").value || 100;
  const d = document.getElementById("risk-result");
  d.innerHTML = '<div class="loading">检查中...</div>';
  try {
    const r = await fetch(API + "/api/risk/check-trade?stock_code=" + code + "&quantity=" + qty);
    const j = await r.json();
    const e = j.allowed ? '🟢 允许' : '🔴 拒绝';
    d.innerHTML = '<div class="result-box"><h3>' + e + '</h3><p>' + j.reason + '</p>' +
      (j.adjustments && j.adjustments.quantity ? '<p>建议: ' + j.adjustments.quantity + '股</p>' : '') + '</div>';
  } catch(e) { d.innerHTML = '<div class="result-box">❌ ' + e.message + '</div>'; }
}

async function loadStrategy() {
  const code = document.getElementById("strat-code").value.trim().toUpperCase();
  const d1 = document.getElementById("strat-result");
  const d2 = document.getElementById("strat-ab");
  d1.innerHTML = '<div class="loading">分析中...</div>';
  d2.innerHTML = '';
  try {
    const templates = await fetch(API + "/api/strategies/templates").then(r => r.json());
    document.getElementById("strat-templates").innerHTML = '<div class="badge-row">' +
      Object.entries(templates).map(([k,v]) => '<span class="badge">' + k + (v.params&&v.params.description?' : '+v.params.description:'') + '</span>').join('') + '</div>';

    const vote = await fetch(API + "/api/strategies/ensemble/" + code).then(r => r.json());
    if (vote.final_signal) {
      const e = vote.final_signal == 'BUY' ? '🟢' : vote.final_signal == 'SELL' ? '🔴' : '⚪';
      d1.innerHTML = '<div class="result-box"><h3>' + e + ' ' + vote.final_signal + '</h3>' +
        '<p>置信度: ' + (vote.confidence*100).toFixed(0) + '% | 一致性: ' + (vote.agreement*100).toFixed(0) + '%</p>' +
        '<table><tr><th>策略</th><th>信号</th><th>置信度</th></tr>' +
        Object.entries(vote.strategies||{}).map(([k,v]) => '<tr><td>' + k + '</td><td>' + v.signal + '</td><td>' + (v.confidence*100).toFixed(0) + '%</td></tr>').join('') +
        '</table></div>';
    }

    const ab = await fetch(API + "/api/backtest/ab?symbol=" + code).then(r => r.json());
    if (ab.strategy_a) {
      d2.innerHTML = '<div class="chart-box"><h3>A/B回测</h3><table><tr><th>策略</th><th>收益</th><th>回撤</th><th>交易</th></tr>' +
        '<tr><td>A: ' + ab.strategy_a.name + '</td><td class="' + (ab.strategy_a.return>0?'up':'down') + '">' + (ab.strategy_a.return>0?'+':'') + ab.strategy_a.return + '%</td><td>' + ab.strategy_a.max_drawdown + '%</td><td>' + ab.strategy_a.trades + '</td></tr>' +
        '<tr><td>B: ' + ab.strategy_b.name + '</td><td class="' + (ab.strategy_b.return>0?'up':'down') + '">' + (ab.strategy_b.return>0?'+':'') + ab.strategy_b.return + '%</td><td>' + ab.strategy_b.max_drawdown + '%</td><td>' + ab.strategy_b.trades + '</td></tr>' +
        '</table><p><b>胜者: 策略' + ab.winner + '</b></p></div>';
    }
  } catch(e) { d1.innerHTML = '<div class="result-box">❌ ' + e.message + '</div>'; }
}

async function loadFundamental() {
  const code = document.getElementById("fund-code").value.trim().toUpperCase();
  const d = document.getElementById("fund-result");
  d.innerHTML = '<div class="loading">分析中...</div>';
  try {
    const j = await fetch(API + "/api/enhance/" + code).then(r => r.json());
    d.innerHTML = '<div class="result-box"><h3>' + code + ' 基本面</h3><div class="factors">' +
      '<div class="factor-item"><div class="label">评分</div><div class="score">' + (j.financial_score||'-') + '</div></div>' +
      '<div class="factor-item"><div class="label">情绪</div><div class="score">' + (j.news_sentiment||'-') + '</div></div>' +
      '<div class="factor-item"><div class="label">得分</div><div class="score">' + (j.news_score?(j.news_score*100).toFixed(0)+'%':'-') + '</div></div>' +
      '<div class="factor-item"><div class="label">调整</div><div class="score">' + (j.confidence_adjustment>0?'+':'') + (j.confidence_adjustment*100).toFixed(1) + '%</div></div>' +
      '</div></div>';
  } catch(e) { d.innerHTML = '<div class="result-box">❌ ' + e.message + '</div>'; }
}
"""

# Insert JS after the existing functions
h = h.replace('async function loadHealth()', js_block + '\n\nasync function loadHealth()')

# Add auto-load in showPage
h = h.replace("if (name === 'health') loadHealth();", "if (name === 'health') loadHealth();\n  if (name === 'risk') checkTrade();\n  if (name === 'strategy') loadStrategy();\n  if (name === 'fundamental') loadFundamental();")

with open('web/index.html', 'w') as f:
    f.write(h)
print('Web UI updated with risk/strategy/fundamental pages ✅')
