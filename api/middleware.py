"""
API 中间件：限流、缓存、日志
"""
from fastapi import Request, Response
from fastapi.responses import JSONResponse
import time
import json
from collections import defaultdict

# 请求限流配置
RATE_LIMIT = {
    'requests_per_minute': 60,
    'requests_per_hour': 1000
}

# 请求记录
request_log = defaultdict(list)

async def rate_limit_middleware(request: Request, call_next):
    """限流中间件"""
    client_ip = request.client.host
    current_time = time.time()
    
    # 清理过期记录
    request_log[client_ip] = [
        t for t in request_log[client_ip] 
        if current_time - t < 3600  # 保留 1 小时
    ]
    
    # 检查限流
    minute_requests = sum(1 for t in request_log[client_ip] if current_time - t < 60)
    if minute_requests >= RATE_LIMIT['requests_per_minute']:
        return JSONResponse(
            status_code=429,
            content={"detail": "请求过于频繁，请稍后再试"}
        )
    
    # 记录请求
    request_log[client_ip].append(current_time)
    
    # 继续处理
    response = await call_next(request)
    return response

# 响应缓存
response_cache = {}
CACHE_TTL = 300  # 5 分钟

async def cache_middleware(request: Request, call_next):
    """缓存中间件"""
    # 只缓存 GET 请求
    if request.method != 'GET':
        return await call_next(request)
    
    cache_key = f"{request.url.path}:{json.dumps(dict(request.query_params), sort_keys=True)}"
    
    # 检查缓存
    if cache_key in response_cache:
        cached_at, cached_response = response_cache[cache_key]
        if time.time() - cached_at < CACHE_TTL:
            return cached_response
    
    # 执行请求
    response = await call_next(request)
    
    # 保存缓存（只缓存成功响应）
    if response.status_code == 200:
        response_cache[cache_key] = (time.time(), response)
    
    return response

async def log_middleware(request: Request, call_next):
    """日志中间件"""
    start_time = time.time()
    
    response = await call_next(request)
    
    process_time = time.time() - start_time
    response.headers['X-Process-Time'] = str(process_time)
    
    print(f"[API] {request.method} {request.url.path} - {response.status_code} - {process_time:.3f}s")
    
    return response
