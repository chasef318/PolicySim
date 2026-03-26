from __future__ import annotations
from typing import TYPE_CHECKING, List, Optional
from src.environment.rules.describer import TwitterDescriber
from src.environment.rules.order import TwitterOrder
from src.environment.rules.selector import TwitterSelector
from src.environment.rules.updater import TwitterUpdater
from src.logging import logger
from src.message import Message, TwitterMessage
import uuid
from collections import defaultdict
import torch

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


class TwitterRule():
    """
    Rule for the environment. It controls the speaking order of the agents
    and maintain the set of visible agents for each agent.
    """

    def __init__(self):
        self.order = TwitterOrder()
        self.selector = TwitterSelector()  # select infomation
        self.updater = TwitterUpdater()
        self.describer = TwitterDescriber()  # trigger news

    # def update_tweet_page(self, environment, *args, **kwargs) -> None:
    #     """
    #     For each message, add it to the tweet page of the agent who is able to see that message
    #     only reserve post and retweet to be illustrated in the main page
    #     """
    #     self.updater.update_tweet_page(environment, *args, **kwargs)

    def update_memory(self, environment, *args, **kwargs) -> None:
        """For each message, add it to the memory of the agent who is able to see that message"""
        self.updater.update_memory(environment, *args, **kwargs)
        logger.info('Agent Memory Updated.')

    def update_history(self, environment, *args, **kwargs) -> None:
        """For each message, add it to the history of its user"""
        self.updater.update_history(environment, *args, **kwargs)
        logger.info('Agent History Updated.')

    def update_recommend(self, environment, *args, **kwargs) -> None:
        """For each message, add it to the history of its user"""
        self.updater.update_recommend(environment, *args, **kwargs)
        
    def update_recommendpage(self, environment, *args, **kwargs) -> None:
        self.updater.update_recommendpage(environment, *args, **kwargs)
        logger.info('Agent Recommend Page Updated')

    # def update_tweet_db(self, environment, *args, **kwargs):
    #     messages = environment.last_messages
    #     for m in messages:
    #         inputs = tokenizer(m.content, return_tensors="pt", truncation=True, padding=True)
    #         with torch.no_grad():
    #             outputs = model(**inputs)
    #         cls_embedding = outputs.last_hidden_state[:, 0, :]
    #         try:
    #             if isinstance(m, TwitterMessage) and m.msg_type == 'post':
    #                 environment.tweet_db[m.tweet_id] = m
    #                 environment.tweet_emb_db[m.tweet_id] = cls_embedding
    #             # update num_rt of original tweet
    #             elif isinstance(m, TwitterMessage) and m.msg_type == 'retweet':
    #                 environment.tweet_db[m.tweet_id] = m
    #                 environment.tweet_emb_db[m.tweet_id] = cls_embedding
    #                 idx = m.parent_id
    #                 if idx in environment.tweet_db:
    #                     environment.tweet_db[idx].num_rt += 1
    #             # update num_cmt of original tweet
    #             elif isinstance(m, TwitterMessage) and m.msg_type == 'reply':
    #                 environment.tweet_db[m.tweet_id] = m
    #                 environment.tweet_emb_db[m.tweet_id] = cls_embedding
    #                 idx = m.parent_id
    #                 environment.tweet_db[idx].num_cmt += 1
    #             # update num_like of original tweet
    #             elif isinstance(m, TwitterMessage) and m.msg_type == 'like':
    #                 idx = m.parent_id
    #                 environment.tweet_db[idx].num_like += 1
    #         except Exception as e:
    #             logger.error(f"Message {m} failed updated to tweet_db with error {e}")
    def count_tweet_types(self,tweet_db):
        """
        统计tweet_db中各种消息类型的数量
        
        参数:
            tweet_db: 存储TwitterMessage对象的字典（键为tweet_id）
        
        返回:
            dict: 包含各类型计数的字典，格式如 {'post': 100, 'retweet': 50, ...}
        """
        # 初始化计数器，支持所有可能的消息类型
        type_counts = defaultdict(int)
        for message in tweet_db.values():
            # 确保处理的是TwitterMessage对象
            if hasattr(message, 'msg_type'):
                # 计数对应类型
                type_counts[message.msg_type] += 1
        return dict(sorted(type_counts.items()))

    def update_tweet_db(self, environment, *args, **kwargs):
        messages = environment.last_messages
        for m in messages:
            try:
                if isinstance(m, TwitterMessage) and m.msg_type == 'post':
                    environment.tweet_db[m.tweet_id] = m
                elif isinstance(m, TwitterMessage) and m.msg_type == 'retweet':
                    environment.tweet_db[m.tweet_id] = m
                    idx = m.parent_id
                    if idx in environment.tweet_db:
                        environment.tweet_db[idx].num_rt += 1
                elif isinstance(m, TwitterMessage) and m.msg_type == 'reply':
                    environment.tweet_db[m.tweet_id] = m
                    idx = m.parent_id
                    environment.tweet_db[idx].num_cmt += 1
                elif isinstance(m, TwitterMessage) and m.msg_type == 'like':
                    idx = m.parent_id
                    environment.tweet_db[idx].num_like += 1
                elif isinstance(m, TwitterMessage) and m.msg_type == 'dislike':
                    idx = m.parent_id
                    environment.tweet_db[idx].num_dislike += 1
            except Exception as e:
                logger.error(f"Message {m} failed updated to tweet_db with error {e}")
        logger.info('Twitter db Updated')

    def update_tweet_db_for_news(self, environment, author, content):
        id = str(uuid.uuid4())
        m = TwitterMessage(
            content=content,
            sender=author,
            receiver=set({"all"}),
            msg_type='post',
            tweet_id=id,
            parent_id=None,
            num_rt=0,
            num_cmt=0,
            num_like=0,
        )
        environment.tweet_db[id] = m
        return [m]

    # def update_tweet_page_for_news(self, environment, msg_lst) -> None:
    #     """For each message, add it to the tweet page of the agent who is able to see that message"""
    #     self.updater.update_tweet_page_for_news(environment, msg_lst)

    def get_next_agent_idx(self, environment, *args, **kwargs) -> List[int]:
        """Return the index of the next agent to speak"""
        return self.order.get_next_agent_idx(environment, *args, **kwargs)

    def select_message(self, environment, messages: List[Message], *args, **kwargs) -> List[Message]:
        """Select a set of valid messages from all the generated messages"""
        return self.selector.select_message(environment, messages, *args, **kwargs)

    def get_env_description(self, environment, *args, **kwargs) -> List[str]:
        """Return the description of the environment for each agent"""
        return self.describer.get_env_description(environment, *args, **kwargs)

    def reset(self) -> None:
        self.order.reset()
        self.selector.reset()
        self.updater.reset()
        self.describer.reset()
