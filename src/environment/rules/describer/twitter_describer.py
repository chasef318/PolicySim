from pydantic import BaseModel
from typing import List
import random


class TwitterDescriber(BaseModel):

    def get_env_description(self, environment) -> List[str]:
        """Return the environment description for each agent"""
        cnt_turn = environment.cnt_turn
        trigger_news = environment.trigger_news
        if cnt_turn in trigger_news:
            # broadcast the event news
            return [trigger_news[cnt_turn] for _ in range(len(environment.agents))]
        else:
            return ["" for _ in range(len(environment.agents))]

    def reset(self) -> None:
        pass
