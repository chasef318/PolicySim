from typing import List, Union

from pydantic import Field

from src.message import Message, TwitterMessage


from .base import BaseMemory
from tqdm import tqdm

class TwitterRecommendPage(BaseMemory):
    """
    messages: list of TwitterMessage Recommended to the agent in the last round
    """
    messages: List[TwitterMessage] = Field(default=[])
    #tweet_num: int=5
    
    def add_message(self, messages: List[TwitterMessage]) -> None:
        for message in messages:
            self.messages.append(message)

    def to_string(self) -> str:
        return "\n".join(
            [
                #f'tweet id: {message.tweet_id} [{message.sender}]: {message.content} --Post Time: {message.post_time}'
                f'tweet id: {message.tweet_id} [{message.sender}]: {message.content} '
                for message in self.messages
            ]
        )
    def get_messages(self):
        return self.messages
    
    def reset(self) -> None:
        self.messages = []