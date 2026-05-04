"""Phase 8: Update web panel with mobile responsiveness and health page"""
with open('web/index.html') as f:
    html = f.read()

# Mobile responsive CSS
mobile_css = """
@media (max-width: 768px) {
  .nav { flex-wrap:wrap; height:auto; padding:8px 12px; }
  .nav h1 { font-size:15px; margin-right:12px; }
  .nav a { font-size:12px; padding:6px 10px; line-height:32px; }
  .container { padding:12px; }
  .cards { grid-template-columns:repeat(2,1fr); gap:8px; }
  .card { padding:12px; }
  .card .value { font-size:18px; }
  .factors { grid-template-columns:repeat(2,1fr); }
  .chart { height:250px; }
  .search-box { flex-direction:column; }
  .result-header { flex-direction:column; align-items:flex-start; gap:8px; }
  table { font-size:12px; }
  th, td { padding:6px; }
}
"""

html = html.replace('</style>', mobile_css + '</style>')

# Add health nav link
nav_links = '<a onclick="showPage(\'history\')">历史</a>'
health_nav = '<a onclick="showPage(\'history\')">历史</a><a onclick="showPage(\'health\')">监控</a>'
html = html.replace(nav_links, health_nav)

# Add health page
health_page_marker = '<div id="page-history" class="page">'
health_page = '''
<div id="page-health" class="page">
  <div class="cards" id="health-cards"></div>
  <div class="chart-box"><h3>📊 系统日志</h3><div id="health-logs" style="font-size:12px;max-height:300px;overflow-y:auto;background:#f5f5f5;padding:12px;border-radius:8px;font-family:monospace;white-space:pre-wrap;"></div></div>
</div>

'''
html = html.replace(health_page_marker, health_page + health_page_marker)

# Add health JS function
health_js = '''
async function loadHealth() {
  try {
    const [status, logs] = await Promise.all([
      fetch(API + '/api/status').then(r => r.json()),
      fetch(API + '/api/logs?tail=30').then(r => r.json())
    ]);
    document.getElementById('health-cards').innerHTML = `
      <div class="card"><div class="label">🟢 状态</div><div class="value">${status.status}</div><div class="sub">v${status.version}</div></div>
      <div class="card"><div class="label">🧠 模型</div><div class="value">${status.models_trained}</div><div class="sub">${status.stocks_in_pool}只股</div></div>
      <div class="card"><div class="label">📊 预测</div><div class="value">${status.total_predictions}</div><div class="sub">${status.total_trades}次交易</div></div>
      <div class="card"><div class="label">💵 账户</div><div class="value">¥${(status.account_balance||0).toLocaleString()}</div></div>
    `;
    document.getElementById('health-logs').textContent = (logs.logs||[]).join('\\n') || '暂无日志';
  } catch(e) { console.error(e); }
}
'''

# Insert health function before the init call
html = html.replace('loadDashboard();', 'loadDashboard();\n  if (document.getElementById("page-health").classList.contains("active")) loadHealth();')
html = html.replace('// ====== 初始化加载 ======', health_js + '\n// ====== 初始化加载 ======')

with open('web/index.html', 'w') as f:
    f.write(html)
print('✅ Web面板更新: 移动端适配 + 监控页面')
