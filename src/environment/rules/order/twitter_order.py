from pydantic import BaseModel
from typing import List
import random


class TwitterOrder(BaseModel):
    """
    The agents speak concurrently in a random order
    """
    def get_next_agent_idx(self, environment) -> List[int]:
        res = list(range(len(environment.agents)))
        random.shuffle(res)
        return res

    def reset(self) -> None:
        pass
