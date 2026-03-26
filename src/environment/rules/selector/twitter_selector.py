from pydantic import BaseModel
from src.message import Message, TwitterMessage
from typing import List


class TwitterSelector(BaseModel):
    """
    Base class for all selecters
    """

    def select_message(self, environment, messages: List[TwitterMessage]) -> List[Message]:
        """
        Selects a set of valid messages from all messages
        all_messages: all messages generated in this round
        reward_messages: messages that are used to calculate the reward for the last round's recommendation
        messages_for_recommendation: messages that are used to recommend for the next round's actions
        """
        all_messages = [message for message in messages if message != None]
        reward_messages = [message for message in all_messages if message.parent_id != None]
        recommendation_action_list = ["post", "retweet", "reply"]
        recommendation_messages = [message for message in all_messages if message.msg_type in recommendation_action_list]
        relation_action_list = ["follow", "unfollow"]
        relation_messages = [message for message in all_messages if message.msg_type in relation_action_list]
        return all_messages, reward_messages, recommendation_messages, relation_messages

    def reset(self) -> None:
        pass
