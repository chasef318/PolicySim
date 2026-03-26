from typing import List, Union
from pydantic import Field
from src.message import Message, TwitterMessage
from .base import BaseMemory


class TwitterView(BaseMemory):
    """
    Sotre the visible Message every epoch
    Attributes:
        messages (List[Message]) : used to store messages, message.content is the key of embeddings.
    Methods:
        add_message : Additionally, add the embedding to embeddings
    """
    messages_relation: List[TwitterMessage] = Field(default=[])
    messages_personal: List[TwitterMessage] = Field(default=[])
    messages_global: List[TwitterMessage] = Field(default=[])

    def add_message(self, messages: List[Message]) -> None:
        self.messages = []
        for message in messages:
            self.messages.append(message)

    def add_message_relation(self, messages: List[Message]) -> None:
        self.messages_relation = []
        for message in messages:
            self.messages_relation.append(message)

    def add_message_personal(self, messages: List[Message]) -> None:
        self.messages_personal = []
        for message in messages:
            self.messages_personal.append(message)

    def add_message_global(self, messages: List[Message]) -> None:
        self.messages_global = []
        for message in messages:
            self.messages_global.append(message)

    def to_string(self, add_sender_prefix: bool = False) -> str:
        messages = self.messages
        if len(messages) > 30:
            messages = messages[-30:]
        if len(messages) > 0:
            return "\n".join([message.to_string() for message in messages])
        else:
            return ""

    def reset(self) -> None:
        self.messages_relation = []
        self.messages_individual = []
        self.messages_global = []
