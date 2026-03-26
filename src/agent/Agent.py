from abc import ABC, abstractmethod
from typing import Dict, Optional
from src.memory import BaseMemory


class Agent(ABC):
    """
    Base agent class for social network simulation.
    Each agent maintains independent history including profile and memory.
    """

    def __init__(self, info: Dict, agent_model: Optional[str] = None, judge_model: Optional[str] = None):
        self.agent_id: str = info.get("ID")
        self.profile: Dict = info.get("profile")
        self.relation: Dict = info.get("neighbor") if info.get("neighbor") else {}
        self.profile_tweets: Dict = info.get("tweet") if info.get("tweet") else {}
        self.model = agent_model
        self.judge_model = judge_model
        self.memory: BaseMemory = None
