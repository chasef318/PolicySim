"""
API 路由定义
"""
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from typing import List, Dict, Any, Optional
import json
import asyncio

from app.models.simulation import (
    StartSimulationRequest,
    SimulationStatus,
    SimulationSnapshot,
    NetworkData,
    MetricsData,
    AgentInfo,
    AgentDetail,
    MessageInfo,
)
from app.core.manager import simulation_manager

router = APIRouter()


# ============ WebSocket 管理 ============
class ConnectionManager:
    """WebSocket 连接管理器"""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        """广播消息到所有连接"""
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass


ws_manager = ConnectionManager()


@router.websocket("/ws/simulation")
async def websocket_simulation(websocket: WebSocket):
    """WebSocket 端点 - 实时推送模拟状态"""
    await ws_manager.connect(websocket)

    # 订阅模拟状态更新
    async def on_update(snapshot: dict):
        await ws_manager.broadcast({
            "type": "snapshot",
            "data": snapshot,
        })

    simulation_manager.subscribe(on_update)

    try:
        # 发送初始状态
        await websocket.send_json({
            "type": "status",
            "data": simulation_manager.get_status(),
        })

        while True:
            # 等待客户端消息
            data = await websocket.receive_text()
            message = json.loads(data)

            if message.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        pass
    finally:
        simulation_manager.unsubscribe(on_update)
        ws_manager.disconnect(websocket)


# ============ 模拟控制接口 ============
@router.post("/simulation/start")
async def start_simulation(request: StartSimulationRequest):
    """启动模拟"""
    try:
        await simulation_manager.start(
            dataset=request.dataset,
            num_agents=request.num_agents,
            rec_method=request.rec_method,
            model_name=request.model_name,
            setting=request.setting,
            max_turns=request.max_turns,
            speed=request.speed,
        )
        return {"status": "started", "config": simulation_manager.config}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/simulation/stop")
async def stop_simulation():
    """停止模拟"""
    try:
        await simulation_manager.stop()
        return {"status": "stopped"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/simulation/pause")
async def pause_simulation():
    """暂停模拟"""
    await simulation_manager.pause()
    return {"status": "paused"}


@router.post("/simulation/resume")
async def resume_simulation():
    """恢复模拟"""
    await simulation_manager.resume()
    return {"status": "resumed"}


# ============ 状态查询接口 ============
@router.get("/simulation/status")
async def get_status():
    """获取模拟状态"""
    return simulation_manager.get_status()


@router.get("/simulation/snapshot")
async def get_snapshot():
    """获取模拟快照"""
    return simulation_manager.get_snapshot()


@router.get("/simulation/config")
async def get_config():
    """获取模拟配置"""
    return simulation_manager.config


@router.get("/simulation/network")
async def get_network():
    """获取网络数据"""
    return simulation_manager.get_network()


@router.get("/simulation/metrics")
async def get_metrics():
    """获取指标数据"""
    return simulation_manager.get_metrics()


# ============ Agent 接口 ============
@router.get("/simulation/agents")
async def get_agents():
    """获取所有 Agent 列表"""
    return simulation_manager.get_agents()


@router.get("/simulation/agents/{agent_id}")
async def get_agent(agent_id: str):
    """获取单个 Agent 详情"""
    agent = simulation_manager.get_agent(agent_id)
    if agent is None:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent


# ============ 消息接口 ============
@router.get("/simulation/messages")
async def get_messages(limit: int = 100, offset: int = 0):
    """获取消息列表"""
    return simulation_manager.get_messages(limit=limit, offset=offset)
