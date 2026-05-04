"""Fix unclosed autocomplete divs"""
with open('web/index.html') as f:
    h = f.read()

fixes = [
    ('<div class="autocomplete"><input id="risk-code" placeholder="股票代码或名称" value="301308.SZ" style="flex:1">\n    <button',
     '<div class="autocomplete"><input id="risk-code" placeholder="股票代码或名称" value="301308.SZ" style="flex:1"></div>\n    <button'),
    ('<div class="autocomplete"><input id="strat-code" placeholder="股票代码或名称" value="600519.SH">\n    <button',
     '<div class="autocomplete"><input id="strat-code" placeholder="股票代码或名称" value="600519.SH"></div>\n    <button'),
    ('<div class="autocomplete"><input id="adv-code" placeholder="股票代码或名称" value="600519.SH" style="flex:1">\n    <button',
     '<div class="autocomplete"><input id="adv-code" placeholder="股票代码或名称" value="600519.SH" style="flex:1"></div>\n    <button'),
    ('<div class="autocomplete"><input id="fund-code" placeholder="股票代码或名称" value="600519.SH">\n    <button',
     '<div class="autocomplete"><input id="fund-code" placeholder="股票代码或名称" value="600519.SH"></div>\n    <button'),
]

# Handle history-input separately (has single quotes in onkeydown)
old_hist = '<div class="autocomplete"><input id="history-input" placeholder="股票代码或名称" onkeydown="if(event.key===\'Enter\') loadHistory()">\n    <button'
new_hist = '<div class="autocomplete"><input id="history-input" placeholder="股票代码或名称" onkeydown="if(event.key===\'Enter\') loadHistory()"></div>\n    <button'

h = h.replace(old_hist, new_hist)

for old, new in fixes:
    h = h.replace(old, new)

with open('web/index.html', 'w') as f:
    f.write(h)
print('All autocomplete divs fixed')
