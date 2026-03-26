from typing import List, Union

import torch
from pydantic import Field
from src.message import Message, TwitterMessage
from .base import BaseMemory
from tqdm import tqdm


class TwitterMemory(BaseMemory):
    """
    Store the TwitterMessage received by certain agent
    Attributes:
        messages (List[Message]) : used to store messages, message.content is the key of embeddings.
    Methods:
        add_message : Additionally, add the embedding to embeddings
    """

    # messages: List[TwitterMessage] = Field(default=[])
    # embed_list: List = Field(default=[])
    short_term_content: List[Message] = Field(default=[])
    short_term_embed: List = Field(default=[])
    short_term_time: List = Field(default=[])
    long_term_memory: List[Message] = Field(default=[])


    def add_message(self, messages: List[Message]) -> None:
        for message in messages:
            self.short_term_content.append(message)

    def to_string(self, add_sender_prefix: bool = False) -> str:
        messages = self.short_term_content
        if len(messages) > 30:
            messages = messages[-30:]
        return "\n".join([message.to_string() for message in messages])

    def reset(self) -> None:
        self.short_term_memory = []
