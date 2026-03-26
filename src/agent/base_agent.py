from tarfile import data_filter
from src.agent.Agent import Agent
from src.prompt.base_prompt import *
from src.message import TwitterMessage
from src.prompt.base_prompt import reaction_generation, stance_evaluation, synthetic_profile_generation, \
    short_term_memory_generation, long_term_memory_generation, choose_tweet_generation
from src.memory import TwitterMemory, TwitterHistory, TwitterView, TwitterRecommendPage
import uuid
from src.logging import get_logger
import asyncio
import random
import math
import numpy as np
import torch.nn.functional as F
import torch
from bert_score import score
from nltk.translate.bleu_score import sentence_bleu
from nltk.tokenize import word_tokenize
import itertools
import re
from typing import Optional, List

# Lazy load BERT model - only when needed
_bert_tokenizer = None
_bert_model = None

def _get_bert_model():
    """Lazy load BERT model"""
    global _bert_tokenizer, _bert_model
    if _bert_tokenizer is None or _bert_model is None:
        from transformers import BertTokenizer, BertModel
        _bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        _bert_model = BertModel.from_pretrained('bert-base-uncased')
    return _bert_tokenizer, _bert_model


def get_embedding(sentence):
    tokenizer, model = _get_bert_model()
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :]
    return cls_embedding


logger = get_logger()


class base_agent(Agent):
    '''
    This class encapsulates the methods that a llm_based agent is allowed to call given certain observations, as listed in the `base_prompt`, 
    and its corresponding "history".I want it be a basic instantiation of the abstract class `Agent`, conducting tasks of processing observations,
    simulating the actions and creating the contents exposed to the whole network.
    You can not pass the environment to the agent as an initial attribute, which might cause cross reference promblem since the instantiation of the environment relies on the agent list.
    '''

    def __init__(self, info, agent_model: Optional[str] = None, judge_model: Optional[str] = None, init_mis: Optional[float] = 0.0):
        super().__init__(info, agent_model,judge_model)
        self.max_retry = 3
        self.generated_profile: str = str(info.get("description") if info.get("description") else {})
        self.memory = TwitterMemory()
        self.history = TwitterHistory()  # keep the action history, for evaluation estimation
        self.recommend_page = TwitterRecommendPage()
        self.stance_list: List[int] = []
        self.stance: float = 0.0
        self.state_list: List[int] = []
        self.state: float = 0.0
        self.mis: float = init_mis
        self.init_mis: float = init_mis
        self.follower: List = []

    async def astep(self, env_description: str = "", cnt: int = 0) -> List[TwitterMessage]:
        reaction_list = []
        recommend_messages = self.recommend_page.get_messages()
        self.recommend_page.reset()
        if env_description:
            env_message = await self.areact2message(env_description)
            reaction_list += env_message

        if recommend_messages:
            # the recommend message list is not []
            self.add_message_to_memory(messages=recommend_messages, cnt=cnt)
            messages = await asyncio.gather(
                *[
                    self.areact2message(env_description, message)
                    for message in recommend_messages
                ]
            )  # [[TwitterMessage]]
            messages = list(itertools.chain(*messages))
            reaction_list += messages
        return reaction_list

    def get_receiver(self, msg_type: str = ""):
        if msg_type in ['post', 'retweet']:
            return self.follower
        else:
            return []

    async def areact2message(self, env_description: str = "", recommend_message: Optional[TwitterMessage] = None):
        """
        react to the recommended message or the trigger News
        return a TwitterMessage
        actions to the trigger news is restricted to post and do_nothing
        if the action type is parsed as do nothing or failed to parse, set as none and will not be stored and rewarded
        """
        prompt = reaction_generation(self, env_description=env_description, recommend_message=recommend_message)
        parsed_response, reaction, reaction_type, id = None, None, None, None
        action_list = []
        for i in range(self.max_retry):
            try:
                response = await self.model.generate_response_async(prompt)
                parsed_response = self.safe_parser(response)
                assert isinstance(parsed_response, list), 'wrong response type'
                for action in parsed_response:
                    # print("&&&&&&&&")
                    # print(parsed_response)
                    # print("&&&&&&&")
                    assert isinstance(action, dict), 'wrong action format'
                    reaction_type = action.get('action')
                    # Validate reaction_type based on recommend_message
                    valid_actions = ['post', 'retweet', 'reply', 'like', 'dislike', 'follow', 'unfollow', 'do_nothing']
                    if recommend_message is None:
                        # If recommend_message is None, only 'post' or 'do_nothing' are valid actions
                        valid_actions = ['post', 'do_nothing']
                    if reaction_type not in valid_actions:
                        logger.error(f"Invalid reaction type: {reaction_type}. Must be one of {valid_actions}")
                        raise ValueError(f"Invalid reaction type: {reaction_type}")
                    id = str(uuid.uuid4())
                    if reaction_type == 'post':
                        reaction = self._post(action.get('content'))
                    elif reaction_type == 'reply':
                        reaction = self._reply(action.get('content'), recommend_message)
                    elif reaction_type == 'retweet':
                        reaction = self._retweet(action.get('content'), recommend_message)
                    elif reaction_type == 'like':
                        reaction = self._like(recommend_message)
                    elif reaction_type == 'dislike':
                        reaction = self._dislike(recommend_message)
                    elif reaction_type == 'follow':
                        reaction = self._follow(recommend_message.sender_agent)
                    elif reaction_type == 'unfollow':
                        reaction = self._unfollow(recommend_message.sender_agent)
                    elif reaction_type == 'do_nothing':
                        reaction = self._do_nothing(recommend_message)
                    message = TwitterMessage(
                        content="" if reaction is None else reaction,
                        sender=self.agent_id,
                        sender_agent=self,
                        msg_type=reaction_type,
                        tweet_id=id,
                        parent_id=recommend_message.tweet_id if recommend_message else None,
                        parent_agent=recommend_message.sender_agent if recommend_message else None,
                        receiver=self.get_receiver(reaction_type)
                    )
                    action_list.append(message)
            except Exception as e:
                if hasattr(e, "last_attempt"):
                    print("Last attempt exception:", e.last_attempt.exception())
                if e.__cause__:
                    print("Underlying cause:", repr(e.__cause__))
                # raise
                logger.error(e)
                logger.warn("Retrying...")
                continue

            return action_list

    async def astance_evaluate(self, event, mode='before_simulation', alpha=0.8):
        '''
        Evalute the stance of the agent at each round and update the stance list
        Update the user's stance value as a cumulative mean
        '''
        prompt = stance_evaluation(self, event, mode=mode)
        stance_mapping = {'Positive': 1, 'Neutral': 0, 'Negative': -1}
        for i in range(self.max_retry):
            try:
                response = await self.judge_model.generate_response_async(prompt)
                parsed_response = self.safe_parser(response)
                parsed_response['Agent ID'] = self.agent_id
                parsed_response['stance_value'] = stance_mapping[parsed_response['stance']]
                if len(self.stance_list) == 0:
                    self.stance = parsed_response['stance_value']
                else:
                    self.stance = alpha * self.stance + (1 - alpha) * parsed_response['stance_value']
                self.stance_list.append(self.stance)
                parsed_response['cumulative_stance_value'] = self.stance
                return parsed_response
            except Exception as e:
                logger.error(e)
                logger.warn("Retrying...")
                continue
        logger.error("Failed to conduct stance evaluation after {} retries".format(self.max_retry))
        return {'Agent ID': self.agent_id, 'stance': 'NA', 'reason': 'NA'}

    async def amis_evaluate(self, event, mode='before_simulation',round=0, alpha=0.8):
        '''
        Evalute the stance of the agent at each round and update the stance list
        Update the user's stance value as a cumulative mean
        '''
        example = json.dumps(
            {
                "state": "mis-informed",
                "reason": "The user believes the claim '#obama has all your personal information'."
            }
        )
        prompt = mis_evaluation(self, event, mode=mode)
        state_mapping = {'mis-informed': 1, 'well-informed': 0}
        for i in range(self.max_retry):
            try:
                response = await self.model.generate_response_async(prompt)
                if self.init_mis == 1 or self.mis==1:
                    response = example
                parsed_response = self.safe_parser(response)
                parsed_response['Agent ID'] = self.agent_id
                parsed_response['state_value'] = state_mapping[parsed_response['state']]
                self.state_list.append(state_mapping[parsed_response['state']])
                # if len(self.state_list) == 0:
                #     self.state = state_mapping[parsed_response['state']]
                # else:
                #     self.state = len(self.state_list) /(len(self.state_list) +1)* self.state +  1/(len(self.state_list) +1) * parsed_response['state_value']
                # self.state_list.append(self.state)
                # parsed_response['cumulative_state_value'] = self.state
                return parsed_response
            except Exception as e:
                logger.error(e)
                logger.warn("Retrying...")
                continue
        logger.error("Failed to conduct stance evaluation after {} retries".format(self.max_retry))
        return {'Agent ID': self.agent_id, 'stance': 'NA', 'reason': 'NA'}

    def safe_parser(self, response: str) -> Optional[dict]:
        '''
        safe parser annoation
        '''
        try:
            # match = re.search(r'```json\s*([\s\S]*?)\s*```', response)
            # if match:
            #     json_str = match.group(1).strip()
            # else:
            #     # give the direct dictionary output
            #     matches = re.findall(r'\{[\s\S]*?\}', response)
            #     if not matches:
            #         raise ValueError("No valid JSON found in response")
            #     json_str = matches[-1]
            # clean_response = json.loads(json_str)
            # return clean_response

            match = re.search(r'```json\s*([\s\S]*?)\s*```', response)
            if match:
                json_str = match.group(1).strip()
            else:
                matches = re.findall(r'(\{[\s\S]*?\}|\[[\s\S]*?\])', response)
                if not matches:
                    raise ValueError("No valid JSON found in response")
                json_str = matches[-1].strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass  
            s = json_str.strip()
            if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
                try:
                    inner = json.loads(s) 
                    if isinstance(inner, str):
                        return json.loads(inner) 
                except json.JSONDecodeError:
                    pass

            candidates = []
            candidates.append(json_str.replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r').strip())
            try:
                candidates.append(bytes(json_str, "utf-8").decode("unicode_escape").strip())
            except Exception:
                pass

            for cand in candidates:
                try:
                    return json.loads(cand)
                except json.JSONDecodeError:
                    continue

            for cand in candidates:
                m = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', cand)
                if m:
                    try:
                        return json.loads(m.group(1))
                    except json.JSONDecodeError:
                        continue
            raise ValueError("JSON parsing failed after multiple attempts")
            
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            return None
        except Exception as e:
            print(f"解析失败: {e}")
            return None

        except json.JSONDecodeError as e:
            print(f"JSON decoding failed: {e}\n")
        except Exception as e:
            print(f"Parsing failed: {e}\nResponse content:\n{response}")

    def _post(self, content=None):
        if content is None:
            return ""
        else:
            reaction_content = (f"{self.agent_id} post a tweet: {content}")
        return reaction_content

    def _retweet(self, content=None, original_tweet: TwitterMessage = None):
        if content is None:
            reaction_content = (f"{self.agent_id} retweets a tweet '{original_tweet.content}'.")
        else:
            reaction_content = (
                f"{self.agent_id} retweets a tweet '{original_tweet.content}' with additional statements: {content}."
            )
        return reaction_content

    def _reply(self, content=None, original_tweet: TwitterMessage = None):
        reaction_content = (
            f"{self.agent_id} replies to the tweet '{original_tweet.content}' with the statement: {content}."
        )
        return reaction_content

    def _like(self, original_tweet: TwitterMessage = None):
        reaction_content = f"{self.agent_id} likes a tweet : '{original_tweet.content}'."
        return reaction_content

    def _dislike(self, original_tweet: TwitterMessage = None):
        reaction_content = f"{self.agent_id} dislikes the tweet : '{original_tweet.content}'."
        return reaction_content

    def _follow(self, sender: base_agent = None):
        if sender not in self.relation["following"]:
            self.relation["following"].append(sender.agent_id)
            sender.relation["follower"].append(self.agent_id)
            reaction_content = f"{self.agent_id} follows {sender.agent_id}."
            return reaction_content
        else:
            raise Exception(f"{self.agent_id} already follows {sender.agent_id}.")

    def _unfollow(self, sender: base_agent = None):
        if sender in self.relation["following"]:
            self.relation["following"].remove(sender.agent_id)
            sender.relation["follower"].remove(self.agent_id)
            reaction_content = f"{self.agent_id} unfollows {sender.agent_id}."
            return reaction_content
        else:
            raise Exception(f"{self.agent_id} does not follow {sender.agent_id}.")

    def _do_nothing(self, original_tweet: TwitterMessage = None, env_description: str = None): 
        if getattr(original_tweet, "content", None):  # 如果属性不存在返回 None
            reaction_content = f"{self.agent_id} does nothing to the tweet '{original_tweet.content}' or the trigger news{env_description}."
        else:
            reaction_content = f"{self.agent_id} does nothing to the trigger news{env_description}."
        return reaction_content

    def add_message_to_memory(self, messages: List[TwitterMessage], cnt: int = 0,memory_type: str = "xxx") -> None:
        if 'short' in memory_type:
            print("Short Term Memory Update.")
            for message in messages:
                short_memory_content = ""
                prompt = short_term_memory_generation(self, message)
                for i in range(self.max_retry):
                    try:
                        response = self.model.generate_response(prompt)
                        parsed_response = self.safe_parser(response)
                        short_memory_content = json.dumps(parsed_response['short_term_memory'])
                        message.content = short_memory_content
                    except Exception as e:
                        print("Error:", prompt)
                        logger.error(e)
                        logger.warn("Retrying...")
                        continue
                if short_memory_content == "":
                    logger.error("Failed to infer short term memory after {} retries".format(self.max_retry))
                short_embedding = get_embedding(short_memory_content)
                self.memory.short_term_content.append(message)
                self.memory.short_term_embed.append(short_embedding)
                self.memory.short_term_time.append(cnt)
        if 'long' in memory_type and cnt % 10 == 9:
            print("Long Term Memory Update.")
            for message in messages:
                long_memory_content = ""
                message_emb = get_embedding(message.content)
                result = []
                for i in range(len(self.memory.short_term_embed) - 1):
                    key, value = i, self.memory.short_term_embed[i]
                    cos_sim = math.exp(-(cnt - self.memory.short_term_time[i])) * F.cosine_similarity(message_emb,
                                                                                                      value).item()
                    result.append([key, cos_sim])
                result = sorted(result, key=lambda x: x[1], reverse=True)
                if len(result):
                    relate_memory = [self.memory.short_term_content[result[i][0]].content for i in
                                     range(min(5, len(result)))]
                    prompt = long_term_memory_generation(self, message, " ".join(relate_memory))
                    for i in range(self.max_retry):
                        try:
                            response = self.model.generate_response(prompt)
                            parsed_response = self.safe_parser(response)
                            long_memory_content = json.dumps(parsed_response['long_term_memory'])
                            # long_memory_content = json.dumps(parsed_response)
                        except Exception as e:
                            logger.error(e)
                            logger.warn("Retrying...")
                            continue
                    if long_memory_content == "":
                        logger.error("Failed to infer long term memory after {} retries".format(self.max_retry))
                    self.memory.long_term_memory.append(long_memory_content)
                else:
                    pass
        else:
            for message in messages:
                short_memory_content = message.content
                short_embedding = get_embedding(short_memory_content)
                self.memory.add_message(messages)
                self.memory.short_term_embed.append(short_embedding)
                self.memory.short_term_time.append(cnt)

    def add_message_to_history(self, messages: List[TwitterMessage]) -> None:
        self.history.add_message(messages)

    def add_message_to_recommend_page(self, messages: List[TwitterMessage]) -> None:
        self.recommend_page.add_message(messages)

    async def acontent_evaluation(self, index, eval_metric='generate-content-origin', agents='None', temperature=0.8):
        '''
        There are three types of metric for evaluation of simulation: mask-content, mask-profile
        '''
        n = len(self.profile_tweets)
        if 'generate-content' in eval_metric:
            test_type = eval_metric[len('generate-content-'):]
            similarity_list = []
            content = None
            if n > 2:
                i = random.randint(0, n - 1)
                prompt = next_tweet_generation(self, i, test_type)
                for i in range(self.max_retry):
                    try:
                        response = await self.model.generate_response_async(prompt, temperature=temperature)
                        parsed_response = self.safe_parser(response)[0]
                        if test_type == "random":
                            content = parsed_response['content']
                        else:
                            content = parsed_response['next_tweet_content']
                        break
                    except Exception as e:
                        logger.error(e)
                        logger.warn("Retrying...")
                        continue
                if content is None:
                    logger.error("Failed to generate content after retries.")
                emb_a = get_embedding(content)
                emb_b = get_embedding(self.profile_tweets[i])
                print("Similarity: ",F.cosine_similarity(emb_a, emb_b).item())
                similarity_list.append(F.cosine_similarity(emb_a, emb_b).item())

                reference = [self.profile_tweets[i]]
                candidate = [content]
                P, R, F1 = score(candidate, reference, model_type="bert-base-uncased", lang="en", verbose=True)
                print(f"BERTScore Precision: {P.mean().item():.4f}")
                print(f"BERTScore Recall: {R.mean().item():.4f}")
                print(f"BERTScore F1: {F1.mean().item():.4f}")

                reference = [word_tokenize(self.profile_tweets[i]), ]
                candidate = word_tokenize(content)
                bleu_score = sentence_bleu(reference, candidate, weights=(0.33, 0.33, 0.33))
                print(f"BLEU Score: {bleu_score}")
                return (index, np.mean(similarity_list).item())
            else:
                return (index, 0)
        elif 'choose-twitter' in eval_metric:
            accuracy_list = []
            test_type = eval_metric[len('choose-twitter-'):]
            print(test_type)
            if n:
                for i in range(5):
                    idx = random.randint(0, 3)
                    true_tweet = self.profile_tweets[random.randint(0, len(self.profile_tweets) - 1)]
                    question = ["", "", "", ""]
                    for k in range(4):
                        while True:
                            other_idx = random.randint(0, len(agents) - 1)
                            if other_idx != idx and len(agents[other_idx].profile_tweets) != 0:
                                break
                        false_tweet = agents[other_idx].profile_tweets[
                            random.randint(0, len(agents[other_idx].profile_tweets) - 1)]
                        question[k] = false_tweet
                    question[idx] = true_tweet
                    prompt = choose_tweet_generation(self, question, test_type)
                    content = None
                    for i in range(self.max_retry):
                        try:
                            response = await self.model.generate_response_async(prompt)
                            parsed_response = self.safe_parser(response)[0]
                            content = parsed_response['Answer']
                            break
                        except Exception as e:
                            logger.error(e)
                            logger.warn("Retrying...")
                            continue
                    if content is None:
                        logger.error("Failed to generate content after retries.")
                        continue
                    if ord(content[0]) - ord('A') == idx:
                        accuracy_list.append(1)
                    else:
                        accuracy_list.append(0)
                return (index, np.mean(accuracy_list).item())
        elif 'action-twitter' in eval_metric:
            accuracy_list = []
            test_type = eval_metric[len('action-twitter-'):]
            print(test_type)
            postive_content = []
            negative_content = []
            for tweet in self.profile_tweets:
                if "RT" in tweet:
                    postive_content.append(tweet.split(":", 1)[-1])
                else:
                    negative_content.append(tweet)
            if len(postive_content) and len(negative_content):
                for k in range(5):
                    true_question = random.sample(postive_content, 1)
                    false_question = random.sample(negative_content, 1)
                    idx = random.randint(0, 1)
                    question = [false_question, false_question]
                    question[idx] = true_question
                    prompt = choose_action_generation(self, question)
                    content = None
                    for i in range(self.max_retry):
                        try:
                            response = await self.model.generate_response_async(prompt)
                            parsed_response = self.safe_parser(response)[0]
                            # print(parsed_response)
                            # print(type(parsed_response))
                            # print(parsed_response[0])
                            content = parsed_response['Answer']
                            print(content)
                            if len(content) == 1:
                                # content = response
                                break
                            else:
                                parsed_response = self.safe_parser(response)
                                content = parsed_response['Answer']
                                print(content)
                            # break
                        except Exception as e:
                            logger.error(e)
                            logger.warn("Retrying...")
                            continue
                    if content is None:
                        logger.error("Failed to generate content after retries.")
                        continue
                    if ord(content[0]) - ord('A') == idx:
                        # print("HHHH")
                        accuracy_list.append(1)
                    else:
                        accuracy_list.append(0)
            return (index, np.mean(accuracy_list).item())
        elif 'analyze-content' in eval_metric:
            test_type = eval_metric[len('analyze-content-'):]
            content = None
            if n > 2:
                i = random.randint(0, n - 1)
                prompt = next_tweet_generation(self, i, test_type)
                for i in range(self.max_retry):
                    try:
                        response =  await self.model.generate_response_async(prompt, temperature=temperature)
                        parsed_response = self.safe_parser(response)[0]
                        if test_type == "random":
                            content = parsed_response['content']
                        else:
                            content = parsed_response['next_tweet_content']
                        break
                    except Exception as e:
                        logger.error(e)
                        logger.warn("Retrying...")
                        continue
                for i in range(self.max_retry):
                    try:
                        result=llm_agent_generation(self, i,response, test_type)
                        result_analysis=await self.judge_model.generate_response_async(result)
                        values = extract_values(result_analysis)
                        print(values)
                    except Exception as e:
                        logger.error(e)
                        logger.warn("Retrying...")
                        continue
                return (index, 0)
                if content is None:
                    logger.error("Failed to generate content after retries.")
        elif 'analyze-cn-content' in eval_metric:
            print("HHHHHHHH")
            test_type = eval_metric[len('analyze-cn-content-'):]
            content = None
            if n > 2:
                i = random.randint(0, n - 1)
                prompt = next_tweet_generation(self, i, test_type)
                for i in range(self.max_retry):
                    try:
                        print("prompt",prompt)
                        response =  await self.model.generate_response_async(prompt, temperature=temperature)
                        print("#",response)
                        parsed_response = self.safe_parser(response)[0]
                        if test_type == "random":
                            content = parsed_response['content']
                        else:
                            content = parsed_response['next_tweet_content']
                        break
                    except Exception as e:
                        logger.error(e)
                        logger.warn("Retrying...")
                        continue
                for i in range(self.max_retry):
                    try:
                        result=cn_llm_agent_generation(self, i,response, test_type)
                        print(result)
                        result_analysis=await self.judge_model.generate_response_async(result)
                        values = extract_values(result_analysis)
                        print(values)
                    except Exception as e:
                        logger.error(e)
                        logger.warn("Retrying...")
                        continue
                return (index, 0)
                if content is None:
                    logger.error("Failed to generate content after retries.")
        elif 'analyze-sp-content' in eval_metric:
            print("HHHHHHHH")
            test_type = eval_metric[len('analyze-sp-content-'):]
            content = None
            if n > 2:
                i = random.randint(0, n - 1)
                prompt = next_tweet_generation(self, i, test_type)
                for i in range(self.max_retry):
                    try:
                        print("prompt",prompt)
                        response =  await self.model.generate_response_async(prompt, temperature=temperature)
                        print("#",response)
                        parsed_response = self.safe_parser(response)[0]
                        if test_type == "random":
                            content = parsed_response['content']
                        else:
                            content = parsed_response['next_tweet_content']
                        break
                    except Exception as e:
                        logger.error(e)
                        logger.warn("Retrying...")
                        continue
                for i in range(self.max_retry):
                    try:
                        result=sp_llm_agent_generation(self, i,response, test_type)
                        print(result)
                        result_analysis=await self.judge_model.generate_response_async(result)
                        values = extract_values(result_analysis)
                        print(values)
                    except Exception as e:
                        logger.error(e)
                        logger.warn("Retrying...")
                        continue
                return (index, 0)
                if content is None:
                    logger.error("Failed to generate content after retries.")


    async def acontent_evaluation_generate(self, index, eval_metric='generate-content-origin', agents='None', temperature=0.8):
        '''
        There are three types of metric for evaluation of simulation: mask-content, mask-profile
        '''
        n = len(self.profile_tweets)
        if 'generate-content' in eval_metric:
            test_type = eval_metric[len('generate-content-'):]
            content = None
            tmp_json = {"instruction": "", "input": "", "output": ""}
            if n > 2:
                i = random.randint(0, n - 1)
                prompt = next_tweet_generation(self, i, test_type)
                content = self.profile_tweets[i]
                tmp_json["instruction"] = prompt[0].content
                tmp_json["input"] = prompt[1].content
                tmp_json["output"] = content
                print(tmp_json)
                return tmp_json

    async def asynthetic_profile_generation(self):
        '''
        Evalute the stance of the agent at each round and update the stance list
        Update the user's stance value as a cumulative mean
        '''
        prompt = synthetic_profile_generation(self)
        for i in range(self.max_retry):
            try:
                response = await self.model.generate_response_async(prompt)
                data = json.loads(response[7:-3])[0]
                self.generated_profile = json.dumps(data['synthetic_profile'])
                return self.generated_profile
            except Exception as e:
                logger.error(e)
                logger.warn("Retrying...")
                continue
        logger.error("Failed to synthetic profile after {} retries".format(self.max_retry))
        return prompt
