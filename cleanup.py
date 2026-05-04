#!/usr/bin/env python3
"""
stock-quant-predict 项目清理脚本
备份位置: /tmp/stock-quant-backup.tar.gz
恢复: cd ~/.openclaw/workspace/skills/stock-quant-predict && tar xzf /tmp/stock-quant-backup.tar.gz
"""

import os, shutil, json
from pathlib import Path

BASE = Path(__file__).parent
ARCHIVE = BASE / 'archive' / 'docs'
LOG = BASE / 'archive' / 'cleanup_record.json'
DRY_RUN = False  # 改为 True 预览不做实际删除

cleanup_log = {
    'archived': [],
    'deleted': [],
    'skipped': [],
    'error': [],
}

def log_move(src, dst, category='archived'):
    cleanup_log[category].append(str(src.relative_to(BASE)))
    if not DRY_RUN:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"  📦 {src.name} → archive/")

def log_delete(path, category='deleted'):
    cleanup_log[category].append(str(path.relative_to(BASE)))
    if not DRY_RUN:
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        print(f"  🗑️  {path.name}")

def log_skip(path, reason):
    cleanup_log['skipped'].append(f"{path.relative_to(BASE)} ({reason})")

# ============================================================
# 1. 归档旧文档 - 移到 archive/docs/
# ============================================================
print("="*50)
print("📦 1. 归档旧文档 → archive/docs/")
print("="*50)

doc_files = [
    'ACCURACY_BOOST_PLAN.md', 'ACCURACY_OPTIMIZATION_LOG.md', 'ACCURACY_PLAN.md',
    'ARCHITECTURE_AND_ROADMAP.md', 'AUTOMATION_README.md', 'COMPLETION_REPORT.md',
    'CRONTAB_INSTALL.md', 'DEVELOPMENT_PLAN.md', 'IMPLEMENT_NEWS.md',
    'INTEGRATION_REPORT.md', 'NEWS_INTEGRATION_GUIDE.md', 'OPTIMIZATION_LOG.md',
    'OPTIMIZATION_LOG_2026-03-31.md', 'OPTIMIZATION_PLAN.md', 'OPTIMIZATION_SUMMARY.md',
    'OPTIMIZE_PLAN.md',
    'PHASE10_FINAL_REPORT.md', 'PHASE11_FINAL_REPORT.md', 'PHASE12_FINAL_REPORT.md',
    'PHASE1_2_REPORT.md', 'PHASE2_REPORT.md', 'PHASE3_REPORT.md', 'PHASE4_REPORT.md',
    'PHASE4_SUMMARY.md', 'PHASE7_OPTIMIZATION_REPORT.md', 'PHASE8_BACKTEST_REPORT.md',
    'PHASE8_OPTIMIZATION_PLAN.md', 'PHASE8_PROGRESS.md', 'PHASE8_SERIES_SUMMARY.md',
    'PHASE9_FINAL_REPORT.md', 'PHASE9_PLAN.md',
    'PROGRESS.md', 'PROGRESS_REPORT.md', 'PROGRESS_REPORT_0325.md',
    'QUICK_REFERENCE.md', 'README.md', 'README_RECOMMENDATION.md', 'README_SCHEDULE.md',
    'REBALANCE_PROGRESS.md', 'REPORT_2026-03-25.md', 'STATUS.md', 'SYSTEM_SUMMARY.md',
    'TEST_REPORT.md', 'TRADING_GUIDE.md', 'UPDATE_SUMMARY.md', 'next_phase_plan.md',
    '50k_持仓确认单.md', '实盘模拟配置指南.md', '新闻实现方案.md',
    'accuracy_boost_log.md', 'daily_optimization_report.md',
    'morning_prediction_report.md', 'closing_prediction_report.md',
    '301308_SZ_prediction_report.md', 'OPTIMIZATION_LOG.md',
]

for fname in doc_files:
    f = BASE / fname
    if f.exists():
        log_move(f, ARCHIVE / fname)

# ============================================================
# 2. 删除日志文件 (可自动生成)
# ============================================================
print("\n" + "="*50)
print("🗑️  2. 删除日志文件")
print("="*50)

log_files = [
    'closing_prediction.log', 'morning_prediction.log', 'optimization_auto.log',
    'report_sender.log', 'select_replacement.log', 'select_replacement_2.log',
    'select_replacement_final.log', 'select_stock_pool.log',
    'cron_closing.log', 'cron_closing_error.log', 'cron_morning.log',
    'cron_intraday.log', 'cron_optimize.log', 'cron_position_report.log',
    'cron_trade.log', 'cron_rebalance.log', 'cron_report.log',
    'launchd_optimize.log', 'launchd_report.log', 'v10_execution.log',
    'diagnosis_result.txt', 'latest_report.txt',
    'crontab.txt', 'crontab_production.txt', 'crontab.example',
    'closing_prediction_report.pdf', 'morning_prediction_report.pdf',
    'closing_prediction_report_with_charts.pdf', '301308_SZ_prediction_report.pdf',
    'stocks_example.txt', 'stocks_mytbank.txt', 'backtest_v2_result.txt',
    'docs', 'data/candidate_pool.json', 'data/scan_results.json',
    'data/watchlist.md', 'data/trading_report.md', 'data/trading_state.json',
    'data/stock_pool.json',  # 重复的股票池
    'data/sentiment_history.json', 'data/tech_candidates.json',
    'live_tracking_report.json', 'realtime_market.json', 'realtime_prices.json',
    'realtime_simulation.json',
]

for fname in log_files:
    f = BASE / fname
    if f.exists():
        log_delete(f)
    elif fname.endswith('/') or (BASE / fname).is_dir():
        p = BASE / fname
        if p.is_dir():
            log_delete(p)

# ============================================================
# 3. 删旧测试/演示脚本 (已被archive收录)
# ============================================================
print("\n" + "="*50)
print("🗑️  3. 删除旧测试/演示脚本")
print("="*50)

del_scripts = [
    'test_all.py', 'test_comprehensive.py', 'test_extended_pool.py',
    'test_forecast_horizon.py', 'test_integration.py', 'test_jiangbolong.py',
    'test_new_features.py', 'test_new_sources.py', 'test_news.py',
    'test_news_integration.py', 'test_optimization.py', 'test_pipeline.py',
    'test_quick.py', 'test_rebalance.py', 'test_recommendation.py',
    'test_sentiment.py', 'test_sentiment_simple.py', 'test_simple.py',
    'test_transformer.py', 'test_v3.py', 'test_watchlist.py', 'test_wechat.py',
    'backtest.py', 'backtest_and_select.py', 'backtest_jiangbolong.py',
    'closing_prediction.py', 'closing_prediction_quick.py',
    'morning_prediction.py', 'daily_prediction.py', 'daily_reminder.py',
    'daily_report.py', 'daily_report_sender.py', 'daily_review.py',
    'weekly_prediction.py', 'debug_prediction.py', 'create_build_plan.py',
    'analyze_prediction.py', 'auto_build.py', 'auto_optimizer.py',
    'accuracy_boost.py', 'accuracy_boost_v7.py', 'demo_phase2.py',
    'demo_phase3.py',
    'intraday_rebalance.py', 'md2pdf.py', 'md2pdf_with_charts.py',
    'news_collector.py', 'optimize_weights.py', 'phase10_enhancement.py',
    'phase11_production.py', 'phase12_optimizer.py', 'phase9_backtest.py',
    'position_report.py', 'predict_15days.py', 'predict_and_trade.py',
    'predict_market.py', 'predict_tech_top5.py', 'quick_top5.py',
    'realtime_predict.py', 'rebalance_50k.py', 'rebalance_portfolio.py',
    'review_report.py', 'scheduler.py', 'select_stock_pool.py',
    'select_tech_top5.py', 'simulated_trading.py', 'tech_stock_recommend.py',
    'train_stock_pool.py', 'view_recommendations.py', 'a_share_tech_recommend.py',
    'daily_predict_wechat.py', 'setup_daily_prediction.sh',
    'setup_launchd.sh', 'run_backtest.sh', 'run_morning.sh',
    'run_closing.sh', 'run_review.sh', 'manage_schedule.sh',
    'run_train_jiangbolong.sh', 'setup_automation.sh', 'cron_example.sh',
    '江波龙_实时预测.py',
]

for sname in del_scripts:
    f = BASE / sname
    if f.exists():
        log_delete(f)

# ============================================================
# 4. 删旧数据目录/临时目录
# ============================================================
print("\n" + "="*50)
print("🗑️  4. 删除临时数据目录")
print("="*50)

del_dirs = [
    'cache',         # 老的新闻缓存（已在 data/ 下有）
    'data_new',      # old data cache
    'data_tencent',  # old tencent data
    'news_data',     # old news
    'predictions',   # old prediction outputs
    'scripts',       # old scripts
    'tests',         # old tests
    'tools',         # old tools
    'portfolio',     # duplicated portfolio data
    'data/models',   # model data in data dir
    'data/cross_market',
    'data/industry',
    'data/news_cache',
    'data/north_bound',
]

for dname in del_dirs:
    p = BASE / dname
    if p.is_dir():
        log_delete(p)

# ============================================================
# 5. 删重复的旧配置文件
# ============================================================
print("\n" + "="*50)
print("🗑️  5. 删除旧配置/结果文件")
print("="*50)

conf_files = [
    'data_sources_config.json', 'data_sources_v11.json',
    'feature_config_v11.json', 'hyperparam_config.json',
    'industry_params.json', 'model_config_v9.json',
    'news_sources_config.yaml', 'production_config.json',
    'risk_management_config.json',
    'expanded_factors.json', 'expanded_stock_pool.json',
    'optimized_factors.json',
    'recommended_stocks.yaml',
    'a_share_tech_recommend.json', 'action_recommendation.json',
    'realtime_simulation.json',
    'watchlist.yaml', 'watchlist.json',
    'retrain_schedule.json',
    'simulated_account.json', 'sentiment_analysis.json',
    'system_health.json',
    'backtest_enhanced_results.json', 'backtest_phase8_1_results.json',
    'backtest_phase8_2_results.json', 'backtest_phase8_results.json',
    'backtest_results.json',
    'phase10_backtest_results.json', 'phase10_report.json',
    'phase10_results.json', 'phase11_results.json', 'phase12_result.json',
    'phase9_results.json',
    'ts_prediction_results.json',
    'daily_close_report.json', 'daily_review_report.json',
    'optimization_result.json', 'optimization_results.json',
    'optimization_v30.json', 'optimization_v31.json',
    'optimization_v32.json', 'optimization_v33.json',
    'prediction_v26.json', 'v31_prediction.json', 'v32_prediction.json',
    'v33_monthly_prediction.json',
    'v4_deep_results.json', 'v5_ensemble_results.json',
    'v6_deep_results.json', 'v7_advanced_results.json',
    'v8_stacking_results.json',
    'v9_optimization_results.json', 'v9_optimization_results_enhanced.json',
    'v9_optimized_results.json',
    'v10_optimization_results.json', 'v10_results.json',
    'v11_optimization_results.json', 'v12_optimization_results.json',
    'v12_results.json', 'v13_quick_results.json',
    'v15_xgb_lgb_results.json', 'v16_results.json', 'v17_results.json',
    'v18_results.json', 'v19_results.json', 'v20_regression_results.json',
    'model_fusion_results.json', 'signal_based_results.json',
    'smart_prediction_results.json',
    'recommended_stocks.json', 'jbl_30d_prediction.json',
    'jbl_prediction.json', 'jiangbolong_30d_prediction.json',
    'lyk_model_info.json', 'jbl_model_info.json',
    'stock_report_v26.json',
    'tech_candidates.json', 'tech_recommendations.json',
    'tech_stock_candidates.json', 'tech_stock_pool.json',
    'jbl_model.pkl', 'lyk_model.pkl',
    'final_model_v26.pkl', 'final_model_v27.pkl', 'final_model_v28.pkl',
    'final_model_v29.pkl', 'final_model_v30.pkl', 'final_model_v31.pkl',
    'model_v32_lgb_5d.pkl', 'model_v32_lgb_combo.pkl', 'model_v32_rf.pkl',
    'model_v33_lgb.pkl', 'model_v33_rf.pkl', 'model_v33_trend.pkl',
    'scaler_v26.pkl', 'scaler_v27.pkl', 'scaler_v28.pkl',
    'scaler_v29.pkl', 'scaler_v30.pkl', 'scaler_v31.pkl',
    'scaler_v32.pkl', 'scaler_v33.pkl',
    'features_v32.txt', 'features_v33.txt',
    'final_features_v26.txt', 'final_features_v27.txt',
    'final_features_v28.txt', 'final_features_v29.txt',
    'final_features_v30.txt', 'final_features_v31.txt',
    'FINAL_RECOMMENDATION.json', 'FINAL_RECOMMENDATION_V10.json',
    'FINAL_RECOMMENDATION_V8.json',
    'OPTIMIZED_FINAL_RECOMMENDATION.json', 'OPTIMIZED_RECOMMENDATION.json',
    'src/accuracy_tracking.json', 'src/industry_params.json',
    'src/PHASE10_FINAL_REPORT.md', 'src/phase10_results.json',
    'src/realtime_simulation.json',
]

for cname in conf_files:
    f = BASE / cname
    if f.exists():
        log_delete(f)

# ============================================================
# 6. 清除 .plist 和旧 UI
# ============================================================
print("\n" + "="*50)
print("🗑️  6. 清除旧 plist 和 UI")
print("="*50)

old_plist = [
    'ai.stock-predictor-closing.plist', 'ai.stock-predictor-morning.plist',
    'ai.stock-predictor-review.plist', 'ai.stock-quant-optimizer.plist',
    'ai.stock-quant-reporter.plist',
]

for pname in old_plist:
    f = BASE / pname
    if f.exists():
        log_delete(f)

# 清理 reports/ 但保留最近7天的（最近日期）
import datetime
cutoff = datetime.datetime.now() - datetime.timedelta(days=7)
reports_dir = BASE / 'reports'
if reports_dir.is_dir():
    for f in reports_dir.glob('*'):
        if f.is_file():
            # 日期格式: morning_20260430.md
            try:
                parts = f.stem.split('_')
                date_str = parts[-1] if len(parts) >= 2 else ''
                if date_str and len(date_str) == 8:
                    dt = datetime.datetime.strptime(date_str, '%Y%m%d')
                    if dt < cutoff:
                        log_delete(f)
            except:
                pass
    # 保留 daily/ 目录
    for d in reports_dir.glob('daily'):
        pass

# 保留 output/ 中的优化对比报告，删除旧的
output_dir = BASE / 'output'
if output_dir.is_dir():
    for f in output_dir.glob('*'):
        if f.suffix in ['.txt', '.err', '.log']:
            log_delete(f)
        elif f.suffix in ['.md', '.json'] and 'COMPARISON' not in f.name:
            # 只保留 OPTIMIZATION_COMPARISON_REPORT.md
            pass

print("\n" + "="*50)
print("🎯 清理完成！")
print("="*50)
print(f"已归档: {len(cleanup_log['archived'])} 个文件")
print(f"已删除: {len(cleanup_log['deleted'])} 个文件")
print(f"跳过: {len(cleanup_log['skipped'])} 个")

# 保存日志
with open(LOG, 'w') as f:
    json.dump(cleanup_log, f, ensure_ascii=False, indent=2)
print(f"\n清理记录: {LOG}")
print(f"恢复命令: cd ~/.openclaw/workspace/skills/stock-quant-predict && tar xzf /tmp/stock-quant-backup.tar.gz")
