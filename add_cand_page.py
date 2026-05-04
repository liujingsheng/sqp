"""Add candidate page to web UI"""
with open('web/index.html') as f:
    h = f.read()

# Nav link
h = h.replace('<a onclick="showPage(\'risk\')">风控</a>',
              '<a onclick="showPage(\'risk\')">风控</a><a onclick="showPage(\'candidates\')">候选</a>')

# Page HTML
cand_page = '''<div id="page-candidates" class="page">
  <div class="badge-row">
    <span class="badge">基于四塔融合+策略投票</span>
    <span class="badge">按BUY信号+置信度排序</span>
  </div>
  <div id="cand-result"><div class="loading">扫描股票池中...</div></div>
</div>
'''
h = h.replace('<div id="page-risk" class="page">', cand_page + '<div id="page-risk" class="page">')

# JS
cand_js = """
async function loadCandidates() {
  const d = document.getElementById('cand-result');
  d.innerHTML = '<div class="loading">扫描股票池中...</div>';
  try {
    const resp = await fetch(API + '/api/candidates?limit=20');
    const data = await resp.json();
    const stocks = data.candidates || [];
    if (stocks.length === 0) {
      d.innerHTML = '<div class="result-box">暂无候选股票</div>';
      return;
    }
    d.innerHTML = '<table><tr><th>代码</th><th>名称</th><th>行业</th><th>价格</th><th>信号</th><th>置信度</th></tr>' +
      stocks.map(s => {
        const emoji = s.signal === 'BUY' ? '🟢' : s.signal === 'SELL' ? '🔴' : '⚪';
        return '<tr><td>' + s.code + '</td><td><b>' + s.name + '</b></td><td>' + (s.sector||'') + '</td><td>' + (s.price ? '¥' + s.price.toFixed(2) : '-') + '</td><td>' + emoji + ' ' + s.signal + '</td><td>' + s.confidence + '%</td></tr>';
      }).join('') +
      '</table>';
  } catch(e) {
    d.innerHTML = '<div class="result-box">' + e.message + '</div>';
  }
}
"""

h = h.replace('async function checkTrade()', cand_js + '\n\nasync function checkTrade()')
h = h.replace("if (name === 'risk') checkTrade();", "if (name === 'risk') checkTrade();\n  if (name === 'candidates') loadCandidates();")

with open('web/index.html', 'w') as f:
    f.write(h)
print('Candidate page added')
