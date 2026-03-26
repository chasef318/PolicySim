"""
模拟管理器 - 管理模拟生命周期和状态
"""
import asyncio
import json
import random
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime

from src.agent.base_agent import base_agent
from src.environment import TwitterEnvironment
from src.llm.llm_registry import LLMRegistry
from app.core.environment_ext import (
    get_snapshot,
    get_network_data,
    get_metrics,
    get_agent_detail,
    get_config,
)

import logging

logger = logging.getLogger(__name__)


class SimulationManager:
    """模拟管理器"""

    def __init__(self):
        self.environment: Optional[TwitterEnvironment] = None
        self.running: bool = False
        self.paused: bool = False
        self.current_turn: int = 0
        self.config: Dict[str, Any] = {}
        self._task: Optional[asyncio.Task] = None
        self._subscribers: List[Callable] = []

        # 缓存数据
        self._snapshot_cache: Dict[str, Any] = {}
        self._network_cache: Dict[str, Any] = {}
        self._metrics_cache: Dict[str, Any] = {}

    def subscribe(self, callback: Callable):
        """订阅模拟状态更新"""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable):
        """取消订阅"""
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    async def _notify_subscribers(self):
        """通知订阅者"""
        if self.environment:
            snapshot = self.environment.get_snapshot()
            for callback in self._subscribers:
                try:
                    await callback(snapshot)
                except Exception as e:
                    logger.error(f"Error notifying subscriber: {e}")

    async def start(
        self,
        dataset: str = "twitter20",
        num_agents: int = 50,
        rec_method: str = "our",
        model_name: str = "glm-4-flash",
        setting: str = "stance",
        max_turns: int = 10,
        speed: float = 1.0,
    ):
        """启动模拟"""
        if self.running:
            raise ValueError("Simulation is already running")

        # 加载数据
        if dataset == "twitter20":
            data_path = "data/twitter20_user_cleaned_Qwen2.5-7B.json"
        elif dataset == "weibo":
            data_path = "data/converted_weibo_Qwen2.5-7B.json"
        else:
            raise ValueError(f"Unknown dataset: {dataset}")

        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 随机选择 Agent
        random.seed(42)
        num_of_agent = num_agents
        info = random.sample(data, num_of_agent)

        # 触发新闻
        if dataset == "twitter20" and setting == "stance":
            trigger_news = {
                0: "News- The Supreme Court overturns Roe v. Wade, effectively ending nearly 50 years of federally guaranteed access to abortion.",
            }
        elif dataset == "twitter20" and setting == "misinformation":
            trigger_news = {
                0: "#wakeupamerica who needs a #gun registry when #obama has all your personal information",
            }
        else:
            trigger_news = {}

        def misflag(i, size):
            if i <= 0.2 * (size + 1):
                return 1
            return 0

        # 创建 Agent
        agent_model = LLMRegistry.get(model_name)
        judge_model = LLMRegistry.get("glm-4-flash")
        agents = [
            base_agent(
                info[i],
                agent_model=agent_model,
                judge_model=judge_model,
                init_mis=misflag(i, len(info)),
            )
            for i in range(len(info))
        ]

        # 创建环境
        self.environment = TwitterEnvironment(
            agents=agents,
            trigger_news=trigger_news,
            rec_method=rec_method,
            setting=setting,
        )
        self.environment.max_turns = max_turns
        self.environment.init_recommender()
        self.environment.get_relationship()

        # 保存配置
        self.config = {
            "dataset": dataset,
            "num_agents": num_agents,
            "rec_method": rec_method,
            "model_name": model_name,
            "setting": setting,
            "max_turns": max_turns,
            "speed": speed,
        }

        self.running = True
        self.current_turn = 0
        self.paused = False

        # 启动模拟任务
        self._task = asyncio.create_task(self._run_simulation(speed))

        logger.info(f"Simulation started with {num_agents} agents")

    async def _run_simulation(self, speed: float = 1.0):
        """运行模拟循环"""
        try:
            while self.running and self.current_turn < self.environment.max_turns:
                if self.paused:
                    await asyncio.sleep(0.1)
                    continue

                # 执行一步
                if self.config["setting"] == "stance":
                    await self.environment.step(
                        self.config["rec_method"],
                        stance_evaluation=True,
                        poison_evaluation=True,
                        mis_evaluation=False,
                    )
                elif self.config["setting"] == "misinformation":
                    await self.environment.step(
                        self.config["rec_method"],
                        stance_evaluation=False,
                        poison_evaluation=False,
                        mis_evaluation=True,
                    )

                self.current_turn += 1

                # 通知订阅者
                await self._notify_subscribers()

                # 控制速度
                if speed > 0:
                    await asyncio.sleep(speed)

        except Exception as e:
            logger.error(f"Simulation error: {e}")
            raise
        finally:
            self.running = False
            logger.info("Simulation finished")

    async def stop(self):
        """停止模拟"""
        self.running = False
        self.paused = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Simulation stopped")

    async def pause(self):
        """暂停模拟"""
        self.paused = True
        logger.info("Simulation paused")

    async def resume(self):
        """恢复模拟"""
        self.paused = False
        logger.info("Simulation resumed")

    def get_status(self) -> Dict[str, Any]:
        """获取模拟状态"""
        if not self.environment:
            return {
                "running": False,
                "current_turn": 0,
                "max_turns": 0,
                "agent_count": 0,
                "message_count": 0,
            }

        return {
            "running": self.running,
            "paused": self.paused,
            "current_turn": self.current_turn,
            "max_turns": self.environment.max_turns,
            "agent_count": len(self.environment.agents),
            "message_count": len(self.environment.tweet_db),
            "setting": self.environment.setting,
            "rec_method": self.environment.rec_method,
            "trigger_news": self.environment.trigger_news,
        }

    def get_snapshot(self) -> Dict[str, Any]:
        """获取模拟快照"""
        if not self.environment:
            return {}
        return self.environment.get_snapshot()

    def get_network(self) -> Dict[str, Any]:
        """获取网络数据"""
        if not self.environment:
            return {"nodes": [], "edges": [], "positions": {}}
        return self.environment.get_network_data()

    def get_metrics(self) -> Dict[str, Any]:
        """获取指标数据"""
        if not self.environment:
            return {
                "turns": [],
                "stance_mean": [],
                "stance_std": [],
                "poison": [],
                "mis_count": [],
                "cross_ratio": [],
            }
        return self.environment.get_metrics()

    def get_agent(self, agent_id: str) -> Optional[Dict[str, Any]]:
        """获取 Agent 详情"""
        if not self.environment:
            return None
        return self.environment.get_agent_detail(agent_id)

    def get_agents(self) -> List[Dict[str, Any]]:
        """获取所有 Agent 列表"""
        if not self.environment:
            return []
        return [
            {
                "id": a.agent_id,
                "stance": a.stance,
                "mis": a.mis,
                "init_mis": a.init_mis,
            }
            for a in self.environment.agents
        ]

    def get_messages(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """获取消息列表"""
        if not self.environment:
            return []

        messages = []
        for tweet_id, msg in self.environment.tweet_db.items():
            messages.append({
                "id": tweet_id,
                "content": msg.content[:200] if msg.content else "",
                "sender": msg.sender,
                "type": msg.msg_type,
                "timestamp": str(msg.timestamp) if msg.timestamp else "",
            })

        # 按时间排序
        messages.sort(key=lambda x: x["timestamp"], reverse=True)
        return messages[offset : offset + limit]


# 全局模拟管理器实例
simulation_manager = SimulationManager()