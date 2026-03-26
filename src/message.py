from pydantic import BaseModel, Field
from typing import List, Tuple, Set, Union, Any, Literal
from typing import Optional

from datetime import datetime as dt


class Message(BaseModel):
    # BasseModel 定义结构化数据, Field 限制数据类型与自动转化
    content: Any = Field(default="")
    sender: str = Field(default="")
    receiver: Set[str] = Field(default=set())
    sender_agent: object = Field(default=None)


# tool_response:List[str] = Field(default=[])

class TwitterMessage(Message):
    # post_time: dt
    msg_type: Literal['post', 'reply', 'retweet', 'like', "dislike", "follow", "unfollow", "do_nothing",None] = None
    tweet_id: Optional[str] = None
    parent_id: Optional[str] = None
    parent_agent: Optional[object] = None
    num_rt: int = 0
    num_cmt: int = 0
    num_like: int = 0
    num_dislike: int = 0
    receiver: Set = Field(default=set())
    toxicity:float = 0.0
    # embedding:list=[]
    # need_embedding: bool=True

    def to_string(self):
        # message = (
        #     f"(Message content: {self.content}\n"
        #     f"number of retweets: {self.num_rt}, number of comment{self.num_cmt}, number of likes: {self.num_like}), num of dislikes:{self.num_dislike}\n"
        # )
        return self.content
