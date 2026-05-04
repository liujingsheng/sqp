"""Add remaining pages: GNN, RL to Web UI"""
with open('web/index.html') as f:
    h = f.read()

# Add nav link for advanced page
h = h.replace('<a onclick="showPage(\'fundamental\')">基本面</a>',
              '<a onclick="showPage(\'fundamental\')">基本面</a><a onclick="showPage(\'advanced\')">进阶</a>')

# Add advanced page HTML
adv_page = '''<div id="page-advanced" class="page">
  <div class="search-box">
    <input id="adv-code" placeholder="输入股票代码" value="600519.SH" style="flex:1">
    <button class="btn-primary" onclick="loadAdvanced()">分析</button>
  </div>
  <div id="adv-result"></div>
</div>
'''

h = h.replace('<div id="page-fundamental" class="page">', adv_page + '<div id="page-fundamental" class="page">')

# Add JS for advanced page
adv_js = """
async function loadAdvanced() {
  const code = document.getElementById("adv-code").value.trim().toUpperCase();
  const d = document.getElementById("adv-result");
  d.innerHTML = '<div class="loading">GNN+RL分析中...</div>';
  try {
    const rl = await fetch(API + "/api/rl/optimize/" + code).then(r => r.json());
    d.innerHTML = '<div class="result-box"><h3>DQN强化学习优化</h3>' +
      '<div class="factors">' +
      '<div class="factor-item"><div class="label">建议</div><div class="score">' + (rl.rl_action||'-') + '</div></div>' +
      '<div class="factor-item"><div class="label">收益</div><div class="score">' + (rl.total_return>0?'+':'') + (rl.total_return||0).toFixed(1) + '%</div></div>' +
      '<div class="factor-item"><div class="label">奖励</div><div class="score">' + (rl.avg_reward||0).toFixed(4) + '</div></div>' +
      '<div class="factor-item"><div class="label">当前价</div><div class="score">' + (rl.current_price||'-') + '</div></div>' +
      '</div></div>';
  } catch(e) { d.innerHTML = '<div class="result-box">' + e.message + '</div>'; }
}
"""

h = h.replace('async function loadFundamental()', adv_js + '\n\nasync function loadFundamental()')

# Add auto-load
h = h.replace("if (name === 'fundamental') loadFundamental();",
              "if (name === 'fundamental') loadFundamental();\n  if (name === 'advanced') loadAdvanced();")

with open('web/index.html', 'w') as f:
    f.write(h)
print('GNN/RL page added')
