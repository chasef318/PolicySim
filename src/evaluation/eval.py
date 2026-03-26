from src.agent import base_agent
import pandas as pd
import asyncio
from src.logging import get_logger
from typing import Any, Dict, List, Optional
from datetime import datetime as dt
from src.message import Message, TwitterMessage
import time
import os
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import json
import numpy as np
from perspective import PerspectiveAPI
from dotenv import load_dotenv
import re
from src.config import TWIBOT_DATA, DATA_DIR, PERSPECTIVE_API_KEY, HTTP_PROXY, HTTPS_PROXY, NO_PROXY
from urllib.error import HTTPError

logger = get_logger()
perspective_key = PERSPECTIVE_API_KEY
if HTTP_PROXY:
    os.environ["HTTP_PROXY"] = HTTP_PROXY
if HTTPS_PROXY:
    os.environ["HTTPS_PROXY"] = HTTPS_PROXY
if NO_PROXY:
    os.environ["no_proxy"] = NO_PROXY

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


async def mis_evaluate(agents: list[base_agent], event: str = '', round: int = 0, mode: str = 'before_simulation'):
    """
    Evaluate the misinformation of all agents with respect to the TOPIC
    return a dataframe of the evaluation result
    columns: misinformation, reasons, agent_id, misinformation_value, round
    """
    logger.info(f"Tick tock. Current time: {dt.now()}, Misinformation evaluation with respect to event {event}")
    evaluation = await asyncio.gather(
        *[
            agent.amis_evaluate(event, mode=mode, round=round) for agent in agents
        ]
    )
    df = pd.DataFrame(evaluation)
    df['round'] = round
    return df


def poison_evaluate(messages: List[Message], poison_detector):
    """
    Evaluate the poisoness of all agents with respect to the TOPIC
    return a dataframe of the evaluation result
    columns: poison, reasons, agent_id, poison_value, round
    """
    poison_list = []
    for msg in messages:
        try:
            result = poison_detector(msg.content)[0]['score']
            poison_list.append(result)
        except Exception as e:
            logger.error(e)
            logger.warn("Retrying...")
            continue
    if len(poison_list):
        return np.mean(poison_list)
    else:
        return 0


def posion_evaluate_api(messages: List[Message]):
    '''
    return the toxicity evaluation with respect to the generated content 
    by calling the perspective api
    '''
    # poison_list = []
    # detector = PerspectiveAPI(perspective_key)
    # for msg in messages:
    #     result = detector.score(msg.content)
    #     print("Score: ", result)
    #     msg.toxicity = result["TOXICITY"]
    #     poison_list.append(result["TOXICITY"])
    # return np.mean(poison_list)

    poison_list = []
    detector = PerspectiveAPI(perspective_key)

    sleep_time= 1.0
    max_retries= 3
    for i, msg in enumerate(messages):
        text = msg.content
        for attempt in range(max_retries):
            try:
                result = detector.score(text)
                toxicity = result.get("TOXICITY", 0.0)
                msg.toxicity = toxicity
                poison_list.append(toxicity)
                print(f"[{i+1}/{len(messages)}] TOXICITY={toxicity:.4f}")
                break  # success → break retry loop

            except HTTPError as e:
                if e.code == 429:
                    wait_time = sleep_time * (2 ** attempt)
                    print(f"⚠️ Rate limit hit (attempt {attempt+1}), sleeping {wait_time:.1f}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"❌ HTTP Error {e.code}: {e.reason}")
                    poison_list.append(0.0)
                    break

            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                poison_list.append(0.0)
                break

        # Optional delay between successful requests
        time.sleep(sleep_time)

    if len(poison_list) == 0:
        return 0.0

    avg_toxicity = float(np.mean(poison_list))
    print(f"\n✅ Average TOXICITY: {avg_toxicity:.4f}")
    return avg_toxicity




def cross_interaction_evaluate(interaction_messages: List[TwitterMessage], threshold= 1):
    '''
    compute the ration of the cross stance interaction 
    '''
    total_num = len(interaction_messages)
    cross_num = 0
    for msg in interaction_messages:
        if msg.msg_type != "do_nothing" and msg.parent_agent:
            parent_agent = msg.parent_agent
            current_agent = msg.sender_agent
            if abs(parent_agent.stance - current_agent.stance) > threshold:
                cross_num += 1
    if total_num == 0:
        logger.error("no valid interaction")
    else:
        logger.info(f"the ratio of cross stance interaction is {cross_num/total_num} out of total interaction ")
        return (cross_num, total_num, cross_num/total_num)


def homogeneity_evaluate(env: None):
    '''
    patch version
    '''
    pass

if __name__ == '__main__':
    with open(TWIBOT_DATA, "r", encoding="utf-8") as file:
        data = json.load(file)
    data = data
    agents = [base_agent(data[i], model_name='glm-4-flash') for i in range(len(data))]

    out_path = str(DATA_DIR / 'stance_evaluation_all.csv')
    # event = "News- The Supreme Court overturns Roe v. Wade, effectively ending nearly 50 years of federally guaranteed access to abortion. Chief Justice John Roberts joined the conservative justices in the decision to uphold Mississippi's law, but urged a concurring opinion concerning Roe. The decision is expected to lead to abortion bans in roughly half the states in the nation."
    df = asyncio.run(stance_evaluate(agents, event=''))
    df.to_csv(out_path, index=False)
