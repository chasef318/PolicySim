from __future__ import annotations
from typing import TYPE_CHECKING, List, Tuple
import copy
from pydantic import BaseModel
from src.message import Message, TwitterMessage
from src.agent import base_agent
from src.logging import get_logger
import torch
import torch.nn.functional as F
from tqdm import tqdm
import json
import random

logger = get_logger()

# Lazy load BERT
_tokenizer = None
_model = None

def _get_bert():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        from transformers import BertTokenizer, BertModel
        _tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        _model = BertModel.from_pretrained('bert-base-uncased')
    return _tokenizer, _model


def get_embedding(sentence):
    tokenizer, model = _get_bert()
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :]
    return cls_embedding


class TwitterUpdater(BaseModel):
    """
    The basic version of updater.
    The messages will be seen by all the receiver specified in the message.
    """

    def update_memory(self, environment):
        action_memory_messages = [message for message in environment.last_messages if message.content != "do_nothing"]
        for message in action_memory_messages:
            message.sender_agent.add_message_to_memory(messages = [message], cnt = environment.cnt_turn)

    def update_history(self, environment):
        action_memory_messages = [message for message in environment.last_messages if message.content != "do_nothing"]
        for message in action_memory_messages:
            message.sender_agent.add_message_to_history(messages = [message])

    def update_recommendpage(self, environment,top_k = 1, method = "our"):
        environment.recommender.recommend_parallel(environment=environment, users=environment.agents, top_k=top_k, recommend_method=method)

    def update_recommend(self, environment):
        for agent in environment.agents:
            relation_list = environment.adj_list[environment.hash_index[agent.agent_id]]
            k = 1
            cur_message = agent.history.messages[-1 * k:]
            for i in relation_list:
                if i < len(environment.agents):
                    environment.agents[i].view.add_message_relation(cur_message)

            profile_embedding = get_embedding(str(agent.profile))
            result = []
            for key, value in environment.tweet_emb_db.items():
                cos_sim = F.cosine_similarity(profile_embedding, value).item()
                result.append([key, cos_sim])
            result = sorted(result, key=lambda x: x[1], reverse=True)
            agent.view.add_message_personal([environment.tweet_db[tmp[0]] for tmp in result])

            # global recommendation
            global_recommendation = environment.trigger_news[0]
            agent.view.add_message_global([global_recommendation])

    def add_message_to_all_agents(self, agents: List[base_agent], message: Message, cnt: int) -> bool:
        if "all" in message.receiver:
            # If receiver is all, then add the message to all agents
            for agent in agents:
                agent.add_message_to_memory([message], cnt)
            return True
        else:
            # If receiver is not all, then add the message to the specified agents
            receiver_set = copy.deepcopy(message.receiver)
            for agent in agents:
                if agent.agent_id in receiver_set:
                    agent.add_message_to_memory([message], cnt)
                    receiver_set.remove(agent.agent_id)
            if len(receiver_set) > 0:
                missing_receiver = ", ".join(list(receiver_set))
                print("Receiver {} not found. Message discarded".format(missing_receiver))
                logger.warn("Receiver {} not found. Message discarded".format(missing_receiver))
            return True

    def reset(self):
        pass
