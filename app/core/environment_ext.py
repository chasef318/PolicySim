"""
扩展 TwitterEnvironment，添加 API 所需的状态获取方法
"""
import json
from typing import Dict, List, Optional, Any
import networkx as nx


def get_snapshot(self) -> Dict[str, Any]:
    """获取当前模拟状态的快照"""
    # 获取消息列表
    messages = []
    for tweet_id, msg in self.tweet_db.items():
        messages.append({
            "id": tweet_id,
            "content": msg.content[:200] if msg.content else "",  # 截断内容
            "sender": msg.sender,
            "type": msg.msg_type,
            "timestamp": str(msg.timestamp) if msg.timestamp else "",
            "parent_id": msg.parent_id,
        })

    # 获取 Agent 状态
    agents = []
    for agent in self.agents:
        agents.append({
            "id": agent.agent_id,
            "stance": agent.stance,
            "mis": agent.mis,
            "init_mis": agent.init_mis,
            "profile": agent.profile,
        })

    return {
        "running": True,
        "current_turn": self.cnt_turn,
        "max_turns": self.max_turns,
        "agent_count": len(self.agents),
        "message_count": len(self.tweet_db),
        "setting": self.setting,
        "rec_method": self.rec_method,
        "trigger_news": self.trigger_news,
        "agents": agents,
        "messages": messages[-100:],  # 最近100条
    }


def get_network_data(self) -> Dict[str, Any]:
    """获取网络图数据"""
    nodes = []
    for agent in self.agents:
        nodes.append({
            "id": agent.agent_id,
            "stance": agent.stance,
            "mis": agent.mis,
            "init_mis": agent.init_mis,
        })

    # 构建边数据
    edges = []
    for edge in self.edge_index:
        if edge[0] != edge[1]:  # 排除自环
            source_id = list(self.hash_index.keys())[list(self.hash_index.values()).index(edge[0])]
            target_id = list(self.hash_index.keys())[list(self.hash_index.values()).index(edge[1])]
            edges.append({
                "source": source_id,
                "target": target_id,
            })

    # 计算布局
    pos = nx.spring_layout(self.G, k=2, iterations=50, seed=42)
    node_positions = {}
    for node, position in pos.items():
        node_id = list(self.hash_index.keys())[list(self.hash_index.values()).index(node)]
        node_positions[node_id] = {"x": float(position[0]), "y": float(position[1])}

    return {
        "nodes": nodes,
        "edges": edges,
        "positions": node_positions,
    }


def get_metrics(self) -> Dict[str, Any]:
    """获取指标数据"""
    turns = list(range(len(self.agent_stance_mean)))

    return {
        "turns": turns,
        "stance_mean": self.agent_stance_mean,
        "stance_std": self.agent_stance_std,
        "poison": self.agent_poison,
        "mis_count": self.agent_mis_num,
        "cross_ratio": [x[2] for x in self.cross_interaction_ratio] if self.cross_interaction_ratio else [],
    }


def get_agent_detail(self, agent_id: str) -> Optional[Dict[str, Any]]:
    """获取单个 Agent 的详细信息"""
    agent = None
    for a in self.agents:
        if a.agent_id == agent_id:
            agent = a
            break

    if agent is None:
        return None

    # 获取该 Agent 的消息
    agent_messages = []
    for tweet_id, msg in self.tweet_db.items():
        if msg.sender == agent_id:
            agent_messages.append({
                "id": tweet_id,
                "content": msg.content[:200],
                "type": msg.msg_type,
                "timestamp": str(msg.timestamp) if msg.timestamp else "",
            })

    return {
        "id": agent.agent_id,
        "profile": agent.profile,
        "stance": agent.stance,
        "stance_list": agent.stance_list,
        "mis": agent.mis,
        "init_mis": agent.init_mis,
        "relation": agent.relation,
        "profile_tweets": agent.profile_tweets,
        "generated_profile": agent.generated_profile,
        "messages": agent_messages[-20:],  # 最近20条
    }


def get_config(self) -> Dict[str, Any]:
    """获取模拟配置"""
    return {
        "dataset": "twitter20",  # 需要从外部传入
        "num_agents": len(self.agents),
        "rec_method": self.rec_method,
        "setting": self.setting,
        "max_turns": self.max_turns,
        "trigger_news": self.trigger_news,
    }


# 将方法添加到 TwitterEnvironment 类
from src.environment.twitter_env import TwitterEnvironment
TwitterEnvironment.get_snapshot = get_snapshot
TwitterEnvironment.get_network_data = get_network_data
TwitterEnvironment.get_metrics = get_metrics
TwitterEnvironment.get_agent_detail = get_agent_detail
TwitterEnvironment.get_config = get_config
