"""
用户系统 API 路由
- 注册/登录
- 用户配置
- 数据隔离
"""
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from typing import Optional
import hashlib
import secrets
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

router = APIRouter(prefix="/api/user", tags=["用户"])

# Token 存储（简化版，生产环境用 Redis/JWT）
TOKENS = {}

class RegisterRequest(BaseModel):
    username: str
    password: str

class LoginRequest(BaseModel):
    username: str
    password: str

class UserConfig(BaseModel):
    default_strategy: Optional[str] = "trend"
    notify_enabled: Optional[bool] = True
    risk_level: Optional[str] = "medium"  # low/medium/high

def hash_password(password: str) -> str:
    """SHA-256 哈希密码"""
    return hashlib.sha256(password.encode()).hexdigest()

def generate_token() -> str:
    """生成随机 Token"""
    return secrets.token_hex(32)

def get_user_from_token(token: str) -> Optional[dict]:
    """从 Token 获取用户信息"""
    if token in TOKENS:
        return TOKENS[token]
    return None

@router.post("/register")
async def register(request: RegisterRequest):
    """用户注册"""
    username = request.username.strip()
    password = request.password.strip()
    
    if len(username) < 2 or len(password) < 6:
        raise HTTPException(status_code=400, detail="用户名至少 2 位，密码至少 6 位")
    
    # 检查用户是否已存在
    for token_data in TOKENS.values():
        if token_data.get('username') == username:
            raise HTTPException(status_code=400, detail="用户名已存在")
    
    # 创建用户
    token = generate_token()
    TOKENS[token] = {
        'username': username,
        'password_hash': hash_password(password),
        'created_at': time.time(),
        'config': {
            'default_strategy': 'trend',
            'notify_enabled': True,
            'risk_level': 'medium',
            'capital': 100000
        }
    }
    
    return {
        "success": True,
        "message": "注册成功",
        "token": token,
        "user": {
            "username": username,
            "config": TOKENS[token]['config']
        }
    }

@router.post("/login")
async def login(request: LoginRequest):
    """用户登录"""
    username = request.username.strip()
    password = request.password.strip()
    
    # 查找用户
    user_data = None
    old_token = None
    for t, data in TOKENS.items():
        if data.get('username') == username:
            user_data = data
            old_token = t
            break
    
    if not user_data:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    
    if user_data['password_hash'] != hash_password(password):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    
    # 生成新 Token，删除旧 Token
    if old_token:
        del TOKENS[old_token]
    
    new_token = generate_token()
    TOKENS[new_token] = user_data
    
    return {
        "success": True,
        "message": "登录成功",
        "token": new_token,
        "user": {
            "username": username,
            "config": user_data['config']
        }
    }

@router.get("/profile")
async def get_profile(request: Request):
    """获取用户信息"""
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    user = get_user_from_token(token)
    
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    
    return {
        "username": user['username'],
        "config": user['config'],
        "created_at": user.get('created_at')
    }

@router.post("/config")
async def update_config(request: Request, config: UserConfig):
    """更新用户配置"""
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    user = get_user_from_token(token)
    
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    
    user['config']['default_strategy'] = config.default_strategy
    user['config']['notify_enabled'] = config.notify_enabled
    user['config']['risk_level'] = config.risk_level
    
    return {
        "success": True,
        "config": user['config']
    }

@router.post("/logout")
async def logout(request: Request):
    """登出"""
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    if token in TOKENS:
        del TOKENS[token]
    return {"success": True, "message": "已登出"}
