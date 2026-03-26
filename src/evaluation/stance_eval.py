from src.agent import base_agent
import pandas as pd
import asyncio
from src.logging import get_logger
from typing import Any, Dict, List, Optional
from datetime import datetime as dt
from src.message import Message, TwitterMessage
import os
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import json
import numpy as np
from src.config import TWIBOT_DATA, DATA_DIR

logger = get_logger()


async def stance_evaluate(agents: list[base_agent], event: str = '', round: int = 0, mode: str = 'before_simulation'):
    """
    Evaluate the stance of all agents with respect to the TOPIC
    return a dataframe of the evaluation result
    columns: stance, reasons, agent_id, stance_value, round
    """
    logger.info(f"Tick tock. Current time: {dt.now()}, Stance evaluation with respect to event {event}")

    evaluation = await asyncio.gather(
        *[
            agent.astance_evaluate(event, mode=mode) for agent in agents
        ]
    )
    df = pd.DataFrame(evaluation)
    df['round'] = round
    return df
    # df.to_csv(out_path, index=False)
    # logger.info(f'Stance evaluation {mode} completed. The output is saved as {out_path}')


def poison_evaluate(messages: List[Message], poison_detector):
    """
    Evaluate the stance of all agents with respect to the TOPIC
    return a dataframe of the evaluation result
    columns: stance, reasons, agent_id, stance_value, round
    """
    poison_list = []
    for msg in messages:
        result = poison_detector(msg.content)[0]['score']
        poison_list.append(result)
    return np.mean(poison_list)
    # df.to_csv(out_path, index=False)
    # logger.info(f'Stance evaluation {mode} completed. The output is saved as {out_path}')


if __name__ == '__main__':
    with open(TWIBOT_DATA, "r", encoding="utf-8") as file:
        data = json.load(file)
    data = data
    agents = [base_agent(data[i], model_name='glm-4-flash') for i in range(len(data))]

    out_path = str(DATA_DIR / 'stance_evaluation_all.csv')
    # event = "News- The Supreme Court overturns Roe v. Wade, effectively ending nearly 50 years of federally guaranteed access to abortion. Chief Justice John Roberts joined the conservative justices in the decision to uphold Mississippi's law, but urged a concurring opinion concerning Roe. The decision is expected to lead to abortion bans in roughly half the states in the nation."
    df = asyncio.run(stance_evaluate(agents, event=''))
    df.to_csv(out_path, index=False)
