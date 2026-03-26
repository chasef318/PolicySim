"""
PolicySim API 服务入口
"""
import os
import sys
from pathlib import Path

# 将项目根目录添加到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from app.api.routes import router
from app.core.environment_ext import (
    get_snapshot,
    get_network_data,
    get_metrics,
    get_agent_detail,
    get_config,
)

# 创建 FastAPI 应用
app = FastAPI(
    title="PolicySim API",
    description="Multi-Agent Social Network Simulation API",
    version="0.1.0",
)

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router, prefix="/api", tags=["simulation"])


@app.get("/")
async def root():
    """根路径"""
    return {
        "name": "PolicySim API",
        "version": "0.1.0",
        "description": "Multi-Agent Social Network Simulation API",
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy"}


def main():
    """启动服务"""
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")

    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()