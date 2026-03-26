from typing import List, Union
from pydantic import Field
from src.message import Message, TwitterMessage
from .base import BaseMemory
from tqdm import tqdm

class TwitterPage(BaseMemory):
    """
    messages: list of TwitterMessage
    tweet_num: illustrate most recent tweet_num tweets
    """
    messages: List[TwitterMessage] = Field(default=[])
    tweet_num: int = 5

    def add_message(self, messages: List[TwitterMessage]) -> None:
        # only reserve the post/retweet action
        # pay attention to the storage size
        for message in messages:
            self.messages.insert(0, message)
        self.messages = self.messages[:self.tweet_num]

    def to_string(self) -> str:
        return "\n".join(
            [
                # f'tweet id: {message.tweet_id} [{message.sender}]: {message.content} --Post Time: {message.post_time}'
                f'tweet id: {message.tweet_id} [{message.sender}]: {message.content} '
                for message in self.messages
            ]
        )

    def reset(self) -> None:
        self.messages = []
