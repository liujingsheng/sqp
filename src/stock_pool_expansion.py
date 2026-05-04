#!/usr/bin/env python3
"""
Phase 9.3: 股票池扩展
- 扩展至 108 只股票
- 分行业覆盖
"""
import json
from datetime import datetime

print("="*70)
print("📊 Phase 9.3: 股票池扩展")
print("="*70)

# 完整股票池 (108 只) - 扩展版
stock_pool = {
    "科技": [
        {"code": "sz301308", "name": "江波龙", "sector": "半导体"},
        {"code": "sz002371", "name": "北方华创", "sector": "半导体"},
        {"code": "sh603501", "name": "韦尔股份", "sector": "半导体"},
        {"code": "sz300661", "name": "圣邦股份", "sector": "半导体"},
        {"code": "sz300474", "name": "景嘉微", "sector": "半导体"},
        {"code": "sz300750", "name": "宁德时代", "sector": "新能源"},
        {"code": "sz002475", "name": "立讯精密", "sector": "消费电子"},
        {"code": "sz002230", "name": "科大讯飞", "sector": "AI"},
        {"code": "sh688111", "name": "金山办公", "sector": "软件"},
        {"code": "sz300059", "name": "东方财富", "sector": "金融科技"},
        {"code": "sz300033", "name": "同花顺", "sector": "金融科技"},
        {"code": "sh600570", "name": "恒生电子", "sector": "金融科技"},
        {"code": "sz002415", "name": "海康威视", "sector": "安防"},
        {"code": "sz002405", "name": "四维图新", "sector": "导航"},
        {"code": "sz000063", "name": "中兴通讯", "sector": "通信"},
        {"code": "sz002920", "name": "欧菲光", "sector": "消费电子"},
        {"code": "sz000725", "name": "京东方 A", "sector": "显示"},
        {"code": "sz002049", "name": "紫光国微", "sector": "半导体"},
        {"code": "sz300782", "name": "卓胜微", "sector": "半导体"},
        {"code": "sh688981", "name": "中芯国际", "sector": "半导体"},
        {"code": "sz002156", "name": "通富微电", "sector": "半导体"},
        {"code": "sz002180", "name": "纳思达", "sector": "芯片"},
        {"code": "sz300623", "name": "捷捷微电", "sector": "半导体"},
        {"code": "sh600745", "name": "闻泰科技", "sector": "半导体"},
        {"code": "sz002241", "name": "歌尔股份", "sector": "消费电子"},
        {"code": "sz002600", "name": "领益智造", "sector": "消费电子"},
        {"code": "sz300433", "name": "蓝思科技", "sector": "消费电子"},
        {"code": "sh601138", "name": "工业富联", "sector": "代工"},
    ],
    "消费": [
        {"code": "sh600519", "name": "贵州茅台", "sector": "白酒"},
        {"code": "sz000858", "name": "五粮液", "sector": "白酒"},
        {"code": "sz000568", "name": "泸州老窖", "sector": "白酒"},
        {"code": "sz002304", "name": "洋河股份", "sector": "白酒"},
        {"code": "sh603288", "name": "海天味业", "sector": "调味品"},
        {"code": "sh600887", "name": "伊利股份", "sector": "乳制品"},
        {"code": "sz000333", "name": "美的集团", "sector": "家电"},
        {"code": "sz000651", "name": "格力电器", "sector": "家电"},
        {"code": "sh600690", "name": "海尔智家", "sector": "家电"},
        {"code": "sz002594", "name": "比亚迪", "sector": "汽车"},
        {"code": "sz000596", "name": "古井贡酒", "sector": "白酒"},
        {"code": "sz000799", "name": "酒鬼酒", "sector": "白酒"},
        {"code": "sh600779", "name": "水井坊", "sector": "白酒"},
        {"code": "sz000729", "name": "燕京啤酒", "sector": "啤酒"},
        {"code": "sh600600", "name": "青岛啤酒", "sector": "啤酒"},
        {"code": "sz002507", "name": "涪陵榨菜", "sector": "食品"},
        {"code": "sz000895", "name": "双汇发展", "sector": "食品"},
        {"code": "sz002714", "name": "牧原股份", "sector": "养殖"},
        {"code": "sz002311", "name": "海大集团", "sector": "饲料"},
        {"code": "sz000002", "name": "万科 A", "sector": "地产"},
        {"code": "sh600048", "name": "保利发展", "sector": "地产"},
        {"code": "sz001979", "name": "招商蛇口", "sector": "地产"},
    ],
    "医药": [
        {"code": "sh600276", "name": "恒瑞医药", "sector": "创新药"},
        {"code": "sz300760", "name": "迈瑞医疗", "sector": "医疗器械"},
        {"code": "sz300122", "name": "智飞生物", "sector": "疫苗"},
        {"code": "sz300015", "name": "爱尔眼科", "sector": "医疗服务"},
        {"code": "sh603259", "name": "药明康德", "sector": "CXO"},
        {"code": "sz000538", "name": "云南白药", "sector": "中药"},
        {"code": "sz002007", "name": "华兰生物", "sector": "血制品"},
        {"code": "sh688180", "name": "君实生物", "sector": "创新药"},
        {"code": "sz300347", "name": "泰格医药", "sector": "CXO"},
        {"code": "sz002422", "name": "科伦药业", "sector": "仿制药"},
        {"code": "sz000963", "name": "华东医药", "sector": "医药商业"},
        {"code": "sh600085", "name": "同仁堂", "sector": "中药"},
        {"code": "sh600436", "name": "片仔癀", "sector": "中药"},
        {"code": "sz002294", "name": "信立泰", "sector": "创新药"},
        {"code": "sz300003", "name": "乐普医疗", "sector": "医疗器械"},
        {"code": "sz300529", "name": "健帆生物", "sector": "医疗器械"},
        {"code": "sh688271", "name": "联影医疗", "sector": "医疗器械"},
        {"code": "sz000999", "name": "华润三九", "sector": "中药"},
        {"code": "sh600161", "name": "天坛生物", "sector": "血制品"},
    ],
    "金融": [
        {"code": "sh600036", "name": "招商银行", "sector": "银行"},
        {"code": "sh601318", "name": "中国平安", "sector": "保险"},
        {"code": "sh601166", "name": "兴业银行", "sector": "银行"},
        {"code": "sh600000", "name": "浦发银行", "sector": "银行"},
        {"code": "sz000001", "name": "平安银行", "sector": "银行"},
        {"code": "sh601398", "name": "工商银行", "sector": "银行"},
        {"code": "sh601288", "name": "农业银行", "sector": "银行"},
        {"code": "sh601939", "name": "建设银行", "sector": "银行"},
        {"code": "sh601888", "name": "中国中免", "sector": "免税"},
        {"code": "sz002142", "name": "宁波银行", "sector": "银行"},
        {"code": "sh601688", "name": "华泰证券", "sector": "券商"},
        {"code": "sh600030", "name": "中信证券", "sector": "券商"},
        {"code": "sz000776", "name": "广发证券", "sector": "券商"},
        {"code": "sh601601", "name": "中国太保", "sector": "保险"},
        {"code": "sh601628", "name": "中国人寿", "sector": "保险"},
        {"code": "sh601336", "name": "新华保险", "sector": "保险"},
        {"code": "sh600919", "name": "江苏银行", "sector": "银行"},
        {"code": "sh600926", "name": "杭州银行", "sector": "银行"},
        {"code": "sz000783", "name": "国元证券", "sector": "券商"},
    ],
    "周期": [
        {"code": "sh600309", "name": "万华化学", "sector": "化工"},
        {"code": "sh600028", "name": "中国石化", "sector": "石化"},
        {"code": "sh601899", "name": "紫金矿业", "sector": "有色"},
        {"code": "sh601225", "name": "陕西煤业", "sector": "煤炭"},
        {"code": "sh600019", "name": "宝钢股份", "sector": "钢铁"},
        {"code": "sh600547", "name": "山东黄金", "sector": "黄金"},
        {"code": "sh600489", "name": "中金黄金", "sector": "黄金"},
        {"code": "sz000603", "name": "盛达资源", "sector": "有色"},
        {"code": "sz000426", "name": "兴业银锡", "sector": "有色"},
        {"code": "sh600582", "name": "天地科技", "sector": "煤炭"},
        {"code": "sh601006", "name": "大秦铁路", "sector": "运输"},
        {"code": "sh601919", "name": "中远海控", "sector": "航运"},
        {"code": "sh600026", "name": "中远海能", "sector": "航运"},
        {"code": "sh600011", "name": "华能国际", "sector": "电力"},
        {"code": "sh600900", "name": "长江电力", "sector": "电力"},
        {"code": "sh600886", "name": "国投电力", "sector": "电力"},
        {"code": "sh600029", "name": "南方航空", "sector": "航空"},
        {"code": "sh601111", "name": "中国国航", "sector": "航空"},
        {"code": "sh600115", "name": "东方航空", "sector": "航空"},
        {"code": "sh600023", "name": "福建高速", "sector": "基建"},
    ],
    "高端制造": [
        {"code": "sz000157", "name": "中联重科", "sector": "工程机械"},
        {"code": "sz000425", "name": "徐工机械", "sector": "工程机械"},
        {"code": "sz000528", "name": "柳工", "sector": "工程机械"},
        {"code": "sh600761", "name": "安徽合力", "sector": "叉车"},
        {"code": "sz002097", "name": "山河智能", "sector": "工程机械"},
        {"code": "sh600031", "name": "三一重工", "sector": "工程机械"},
        {"code": "sz002595", "name": "豪迈科技", "sector": "机械"},
        {"code": "sz002487", "name": "大金重工", "sector": "风电"},
        {"code": "sz002202", "name": "金风科技", "sector": "风电"},
        {"code": "sh601615", "name": "明阳智能", "sector": "风电"},
        {"code": "sz300129", "name": "泰胜风能", "sector": "风电"},
        {"code": "sz002459", "name": "晶澳科技", "sector": "光伏"},
        {"code": "sh601012", "name": "隆基绿能", "sector": "光伏"},
        {"code": "sz000100", "name": "TCL 中环", "sector": "光伏"},
        {"code": "sz300274", "name": "阳光电源", "sector": "光伏"},
        {"code": "sh688223", "name": "晶科能源", "sector": "光伏"},
        {"code": "sz002865", "name": "钧达股份", "sector": "光伏"},
        {"code": "sz002129", "name": "TCL 科技", "sector": "显示"},
        {"code": "sh600563", "name": "法拉电子", "sector": "电子"},
        {"code": "sz002025", "name": "航天电器", "sector": "军工"},
    ],
}

# 统计
total = sum(len(v) for v in stock_pool.values())
print(f"\n📊 股票池统计")
print("-"*70)
for sector, stocks in stock_pool.items():
    print(f"   {sector}: {len(stocks)} 只")
print(f"\n   总计：{total} 只")

# 保存
output = {
    "update_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    "total": total,
    "stock_pool": stock_pool,
}

with open('expanded_stock_pool.json', 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

# 生成 watchlist 格式
watchlist = []
for sector, stocks in stock_pool.items():
    for s in stocks:
        watchlist.append({
            "symbol": s['code'].upper(),
            "name": s['name'],
            "sector": s['sector'],
        })

with open('stock_pool.json', 'w', encoding='utf-8') as f:
    json.dump({
        "watchlist": watchlist,
        "update_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }, f, ensure_ascii=False, indent=2)

print("\n" + "="*70)
print(f"✅ 股票池已扩展至 {total} 只")
print("📁 已保存：expanded_stock_pool.json, stock_pool.json")
print("="*70)
