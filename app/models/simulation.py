"""
API 数据模型定义
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


# ============ Agent 相关模型 ============
class AgentInfo(BaseModel):
    """Agent 基本信息"""
    id: str
    stance: float
    mis: float
    init_mis: float
    profile: Dict[str, Any] = {}


class AgentDetail(AgentInfo):
    """Agent 详细信息"""
    stance_list: List[float] = []
    relation: Dict[str, List[str]] = {}
    profile_tweets: Dict[str, Any] = {}
    generated_profile: str = ""
    messages: List[Dict[str, Any]] = []


# ============ 消息相关模型 ============
class MessageInfo(BaseModel):
    """消息信息"""
    id: str
    content: str
    sender: str
    type: str
    timestamp: str = ""
    parent_id: Optional[str] = None


# ============ 网络图相关模型 ============
class NetworkNode(BaseModel):
    """网络节点"""
    id: str
    stance: float = 0.0
    mis: float = 0.0
    init_mis: float = 0.0


class NetworkEdge(BaseModel):
    """网络边"""
    source: str
    target: str


class NetworkData(BaseModel):
    """网络图数据"""
    nodes: List[NetworkNode]
    edges: List[NetworkEdge]
    positions: Dict[str, Dict[str, float]] = {}


# ============ 指标相关模型 ============
class MetricsData(BaseModel):
    """指标数据"""
    turns: List[int] = []
    stance_mean: List[float] = []
    stance_std: List[float] = []
    poison: List[float] = []
    mis_count: List[int] = []
    cross_ratio: List[float] = []


# ============ 模拟状态模型 ============
class SimulationConfig(BaseModel):
    """模拟配置"""
    dataset: str = "twitter20"
    num_agents: int = 50
    rec_method: str = "our"
    setting: str = "stance"
    max_turns: int = 10
    trigger_news: Dict[str, str] = {}


class SimulationStatus(BaseModel):
    """模拟状态"""
    running: bool = False
    current_turn: int = 0
    max_turns: int = 10
    agent_count: int = 0
    message_count: int = 0
    setting: str = "stance"
    rec_method: str = "our"
    trigger_news: Dict[str, str] = {}


class SimulationSnapshot(BaseModel):
    """模拟快照"""
    running: bool
    current_turn: int
    max_turns: int
    agent_count: int
    message_count: int
    setting: str
    rec_method: str
    trigger_news: Dict[str, str]
    agents: List[AgentInfo]
    messages: List[MessageInfo]


# ============ 启动请求模型 ============
class StartSimulationRequest(BaseModel):
    """启动模拟请求"""
    dataset: str = "twitter20"
    num_agents: int = 50
    rec_method: str = "our"
    model_name: str = "glm-4-flash"
    setting: str = "stance"
    max_turns: int = 10
    speed: float = 1.0  # 模拟速度


class StopSimulationRequest(BaseModel):
    """停止模拟请求"""
    reason: str = "user_request"
