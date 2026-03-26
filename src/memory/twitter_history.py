from typing import List, Union
from pydantic import Field
from src.message import Message, TwitterMessage
from .base import BaseMemory
from tqdm import tqdm
from transformers import BertTokenizer, BertModel
import torch


class TwitterHistory(BaseMemory):
    """
    Sotre the historical actions conducted by certain agent
    Attributes:
        messages (List[Message]) : used to store messages, message.content is the key of embeddings.
    Methods:
        add_message : Additionally, add the embedding to embeddings
    """
    messages: List[TwitterMessage] = Field(default=[])
    embeddings: List[torch.Tensor] = Field(default_factory=list)

    # memory_size: int = 10

    class Config:
        arbitrary_types_allowed = True

    def add_message(self, messages: List[Message]) -> None:
        # tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        # model = BertModel.from_pretrained('bert-base-uncased')
        # for message in messages:
        #     self.messages.append(message)
        #     colon_index = message.content.find(':')
        #     if colon_index != -1:
        #         sentence = message.content[colon_index + 1:].strip()
        #     inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)
        #     with torch.no_grad():
        #         outputs = model(**inputs)
        #     cls_embedding = outputs.last_hidden_state[:, 0, :]
        #     self.embeddings.append(cls_embedding)
        for message in messages:
            self.messages.append(message)

    def to_string(self, add_sender_prefix: bool = False) -> str:
        messages = self.messages
        if len(messages) > 30:
            messages = messages[-30:]
        if len(messages) > 0:
            return "\n".join([message.to_string() for message in messages])
        else:
            return ""

    def reset(self) -> None:
        self.messages = []
