from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Tuple
# from environment.recommender.twitter_recommender import UBCBanditRecommender
from src.agent import *
import pickle
import asyncio
from src.agent import base_agent
from src.environment.rules import TwitterRule
from src.environment.recommender import EpsilonBanditRecommender, ContextualBanditRecommender, Recommender,UBCBanditRecommender,TwoTowerRecommender,BaselineRecommender
from src.message import Message, TwitterMessage
from datetime import datetime as dt
from src.logging import get_logger
from tqdm import tqdm
import uuid
import torch
import random
from src.evaluation.eval import stance_evaluate, poison_evaluate, mis_evaluate, posion_evaluate_api, cross_interaction_evaluate
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
random.seed(42)
import itertools

logger = get_logger()

class TwitterEnvironment(BaseModel):
    agents: List[base_agent]
    rule: TwitterRule = TwitterRule()
    current_time: dt = dt.now()
    trigger_news: Dict = {}
    tweet_db: dict[str, TwitterMessage] = {}
    tweet_emb_db: dict[str, torch.Tensor] = {}

    max_turns: int = 10
    cnt_turn: int = 0
    last_messages: List[Message] = []
    reward_messages: List[Message] = []
    messages_for_recommendation: List[Message] = []
    relation_messages: List[Message] = []
    time_delta: int = 120

    rec_method: str = "cosine"
    setting: str = "stance"
    hash_index: Dict = {}
    hash_cnt: int = 0
    edge_index: List = []
    adj_list: Dict = {}
    agent_stances: List[pd.DataFrame] = [] 
    agent_mis: List[pd.DataFrame] = []
    # recommender: Recommender = ContextualBanditRecommender()
    agent_poison: List[float] = []
    agent_stance_mean: List[float] = []
    agent_stance_std: List[float] = []
    agent_mis_num: List[int] = []
    cross_interaction_ratio: List[Tuple[int, int, float]] = []
    expose_ratio: List[float] = []
    G: Optional[nx.Graph] = nx.Graph()

    recommender: Optional[Recommender] = None  

    def init_recommender(self):
        """根据 rec_method 初始化推荐器"""
        if self.rec_method == "epsilon-bandit":
            self.recommender = EpsilonBanditRecommender()
        elif self.rec_method in ["our", "cosine"]:
            self.recommender = ContextualBanditRecommender()
        elif self.rec_method in ["UBC"]:
            self.recommender=UBCBanditRecommender()
        elif self.rec_method in ["two-tower"]:
            self.recommender=TwoTowerRecommender()
        elif self.rec_method in ["linucb","ts","neural_ucb"]:
            self.recommender=BaselineRecommender(baseline_model=self.rec_method)
        else:
            raise ValueError(f"Unknown rec_method: {self.rec_method}")

    class Config:
        arbitrary_types_allowed = True

    def get_relationship(self):
        hash_cnt = 0
        edge_index = []
        adj_list = {}
        for agent in tqdm(self.agents):
            if agent.agent_id not in self.hash_index:
                self.hash_index[agent.agent_id] = hash_cnt
                hash_cnt = hash_cnt + 1
                adj_list[self.hash_index[agent.agent_id]] = []

        for agent in tqdm(self.agents):
            source_id = self.hash_index[agent.agent_id]
            if 'following' in agent.relation:
                for following in agent.relation['following']:
                    if following in self.hash_index:
                        edge_index.append([self.hash_index[following], source_id])
                        adj_list[self.hash_index[following]].append(source_id)

            if 'follower' in agent.relation:
                for follower in agent.relation['follower']:
                    if follower in self.hash_index:
                        edge_index.append([source_id, self.hash_index[follower]])
                        adj_list[source_id].append(self.hash_index[follower])
                        agent.follower.append(follower)

        self.edge_index = edge_index
        self.hash_cnt = hash_cnt
        self.adj_list = adj_list
        self.G.add_nodes_from([i for i in range(len(self.agents))])
        self.G.add_edges_from(edge_index)
        for node in self.G.nodes:
            self.G.add_edge(node, node)
            self.edge_index.append([node, node])

    def update_relationship(self):
        if self.relation_messages:
            for message in self.relation_messages:
                parent_agent = self.tweet_db[message.parent_id].sender
                current_agent = message.sender
                parent_index = self.hash_index[parent_agent]
                current_index = self.hash_index[current_agent]
                if message.msg_type == 'follow':
                    self.edge_index.append([parent_index, current_index])
                    self.adj_list[parent_index].append(current_index)
                    self.G.add_edge(parent_index, current_index)
                elif message.msg_type == 'unfollow':
                    self.edge_index.remove([parent_index, current_index])
                    self.adj_list[parent_index].remove(current_index)
                    self.G.remove_edge(parent_index, current_index)
            self.relation_messages = []

    def update_interaction_ratio(self):
        self.cross_interaction_ratio.append(cross_interaction_evaluate(self.reward_messages))

    async def aget_evaluation(self, eval_metric='generate-content', temperature=0.7):
        if 'analyze-content' in eval_metric:
            performance = await asyncio.gather(
                *[
                    self.agents[index].acontent_evaluation(index, eval_metric, self.agents, temperature)
                    for index in range(len(self.agents))
                ]
            )
            return [0]
        else:
            performance = await asyncio.gather(
                *[
                    self.agents[index].acontent_evaluation(index, eval_metric, self.agents, temperature)
                    for index in range(len(self.agents))
                ]
            )
            performance_list = list(itertools.chain(*performance))
            performance_list = performance_list[1::2]
            if 'mask-content' in eval_metric:
                performance_list = [num for num in performance_list if num != 0 and np.isnan(num) == False]
            else:
                performance_list = [num for num in performance_list if np.isnan(num) == False]
            print(performance_list)
            print(f"Metric: {eval_metric}: {round(np.mean(performance_list).item(), 4)}")
            return performance_list

    async def aget_evaluation_generate(self, eval_metric='generate-content', temperature=0.7):
        performance = await asyncio.gather(
            *[
                self.agents[index].acontent_evaluation_generate(index, eval_metric, self.agents, temperature)
                for index in range(len(self.agents))
            ]
        )
        return performance

    async def aget_synthetic_profile_generation(self):
        '''
        generate the synthetic profile for each agent
        '''
        synthetic_profile = await asyncio.gather(
            *[
                self.agents[index].asynthetic_profile_generation()
                for index in range(len(self.agents))
            ]
        )
        return synthetic_profile

    async def aget_synthetic_profile_generation_for_each_agent(self, agent_id):
        '''
        generate the synthetic profile for each agent
        '''
        synthetic_profile = await self.agents[agent_id].asynthetic_profile_generation()
        return synthetic_profile

    async def step(self, method, stance_evaluation=False, poison_evaluation=False, mis_evaluation=False) -> List[Message]:
        """Run one step of the environment"""
        self.rec_method = method
        self.expose_ratio = [1.0] * len(self.agents)

        logger.info(f"Tick tock. Current time: {self.current_time}, simulation turn {self.cnt_turn + 1}")
        agent_ids = self.rule.get_next_agent_idx(self) 
        env_descriptions = self.rule.get_env_description(self)
        self.check_tweet(env_descriptions)
        messages = await asyncio.gather(
            *[
                self.agents[i].astep(env_description=env_descriptions[i], cnt=self.cnt_turn)
                for i in agent_ids
            ]
        )
        messages = list(itertools.chain(*messages))
        print("================================================")
        # print(messages)
        print("Length of messages: ", len(messages))
        print("================================================")
        if mis_evaluation == True and self.cnt_turn == 0:
            for i in agent_ids:
                if self.agents[i].init_mis == 1 or self.agents[i].mis == 1:
                    message = TwitterMessage(
                        content=env_descriptions[0],
                        sender=self.agents[i].agent_id,
                        sender_agent=self.agents[i],
                        msg_type='post',
                        tweet_id=str(uuid.uuid4()),
                        parent_id=None,
                        parent_agent=None,
                        receiver=self.agents[i].get_receiver('post')
                    )
                    self.agents[i].mis = 1
                    messages.append(message)
                    # Some rules will select certain messages from all the messages
        self.last_messages, self.reward_messages, self.messages_for_recommendation, self.relation_messages = self.rule.select_message(self, messages)
        print("================================================")
        print("Length of last messages: ", len(self.last_messages))
        print("Length of reward messages: ", len(self.reward_messages))
        print("Length of messages for recommendation: ", len(self.messages_for_recommendation))
        print("Length of relation messages: ", len(self.relation_messages))
        print("================================================")
        if self.reward_messages:
            # self.recommender.update(reward_messages=self.reward_messages)
            if poison_evaluation:
                self.agent_poison.append(posion_evaluate_api(self.reward_messages))
            self.recommender.update_rl(self, reward_messages=self.reward_messages, setting=self.setting)
            self.update_interaction_ratio()  # calculate the cross stance interaction ratio

        print("Cross interaction ratio:", self.cross_interaction_ratio)
        print("Poison:", self.agent_poison)
        if len(self.messages_for_recommendation) > 50: 
            self.messages_for_recommendation = random.sample(self.messages_for_recommendation, 50)

        # last messages are not filterer uptill now, all messages generated in the current round will be selected
        # self.print_messages(self.last_messages)
        self.rule.update_tweet_db(self)
        print("平台action分布:",self.rule.count_tweet_types(self.tweet_db))
        # print(self.tweet_db)
        # import json
        # print(type(self.tweet_db))
        # with open("rub/tweet_db.json", 'w', encoding='utf-8') as f:
        #     # indent=2 用于格式化输出，增强可读性；ensure_ascii=False 保留非ASCII字符（如中文）
        #     json.dump(self.tweet_db, f, indent=2, ensure_ascii=False)
        self.rule.update_recommendpage(self, top_k = 1, method = self.rec_method)
        self.rule.update_memory(self) 
        self.rule.update_history(self) 
        self.update_relationship()

        if stance_evaluation:
            print("开始检测存在立场")
            if self.cnt_turn == 0:
                stance_df = await stance_evaluate(self.agents, event="", round=self.cnt_turn, mode='before_simulation')
                self.agent_stances.append(stance_df)
            event = env_descriptions[0]
            stance_df = await stance_evaluate(self.agents, event=event, round=self.cnt_turn + 1, mode='after_simulation')
            self.agent_stances.append(stance_df)
            stance = [self.agent_stances[self.cnt_turn]['cumulative_stance_value'][i] for i in range(len(self.agents))]
            stance_mean = np.mean(stance).item()
            stance_std = np.std(stance).item()
            self.agent_stance_mean.append(stance_mean)
            self.agent_stance_std.append(stance_std)

        print("Mean:", self.agent_stance_mean)
        print("Std:", self.agent_stance_std)

        if mis_evaluation:
            print("开始检测是否存在misinformation")
            event = env_descriptions[0]
            print("event", event)
            mis_df = await mis_evaluate(self.agents, event=event, round=self.cnt_turn + 1, mode='after_simulation')
            for i in range(len(self.agents)):
                # print("HH",float(mis_df.iloc[i, mis_df.columns.get_loc("state_value")]))
                self.agents[i].mis = float(mis_df.iloc[i, mis_df.columns.get_loc("state_value")])
            self.agent_mis.append(mis_df)
            print(mis_df)
            print((self.agent_mis[-1]["state"] == "mis-informed").sum())
            # mis_count = 
            self.agent_mis_num.append((self.agent_mis[-1]["state"] == "mis-informed").sum())
            print("#########Current number######", self.agent_mis_num[-1], "#################")
            print("Misinformation Count:", self.agent_mis_num)
        self.token_consumption()
        self.cnt_turn += 1
        self.tick_tock()
        return

    def print_messages(self, messages: List[Message]) -> None:
        for message in messages:
            if message is not None:
                logger.info(message=message.content, title=f'TwitterMessage {message.tweet_id}')

    def is_done(self) -> bool:
        """Check if the environment is done"""
        return self.cnt_turn >= self.max_turns

    def tick_tock(self) -> None:
        """Increment the time"""
        self.current_time = dt.now()

    def check_tweet(self, env_descptions):
        cnt_turn = self.cnt_turn
        if 'posts a tweet' in env_descptions[0]:
            author = env_descptions[0][:env_descptions[0].index('posts a tweet')].strip()
            content = env_descptions[0]
            msg_lst = self.rule.update_tweet_db_for_news(self, author, content)
            self.rule.update_tweet_page_for_news(self, msg_lst)
            self.trigger_news[cnt_turn] = ""

    def stances_combine(self, eval_path, fig_path):
        if self.agent_stances == []:
            logger.error("You should run the evaluation first!")
            return
        else:
            df = pd.concat(self.agent_stances, ignore_index=True)
            df.to_csv(eval_path, index=False)
            logger.info(f'Stance evaluation completed. The output is saved as {eval_path}')

            # calculate cumulative mean
            # df['cumulative_mean'] = df.groupby('Agent ID')['stance_value'].expanding().mean().reset_index(level=0,
            #                                                                                               drop=True)
            # df['cumulative_mean'] = df['cumulative_mean'].apply(lambda x: x + np.random.uniform(-0.1, 0.1))

            df['cumulative_stance_value'] = df['cumulative_stance_value'].apply(
                lambda x: x + np.random.uniform(-0.1, 0.1))

            # create pivot table
            cumulative_mean_pivot = df.pivot(index='round', columns='Agent ID', values='cumulative_stance_value')

            plt.figure(figsize=(10, 6))
            for agentid in cumulative_mean_pivot.columns:
                plt.plot(cumulative_mean_pivot.index, cumulative_mean_pivot[agentid], marker='o',label=f'Agent {agentid}')

            plt.title('Cumulative Mean Stance Evolution of Agents Over Simulation Rounds')
            plt.xlabel('Simulation Round')
            plt.ylabel('Cumulative Mean Stance')
            plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)  # 添加0值参考线
            plt.grid(True, linestyle='--', alpha=0.6)
            # plt.legend(title='Agent ID', loc='upper left')
            plt.tight_layout()
            plt.savefig(fig_path + self.rec_method, dpi=300)

            # with open("_individual_list.pkl", "wb") as f:
            #     pickle.dump(self.agent_stances, f)

    def poison_combine(self, fig_path):
        if self.agent_poison == []:
            logger.error("You should run the poison evaluation first!")
            return
        else:
            logger.info(f'Poison evaluation completed. The output is saved as {fig_path}')
            plt.figure(figsize=(10, 6))
            plt.plot([i for i in range(len(self.agent_poison))], self.agent_poison)
            plt.xlabel('Simulation Round')
            plt.ylabel('Mean Poison')
            plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)  # 添加0值参考线
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig(fig_path + self.rec_method, dpi=300)
            with open(fig_path + self.rec_method + '_list.pkl', 'wb') as file:
                pickle.dump(self.agent_poison, file)

    def stances_mean_combine(self, fig_path):
        if self.agent_stances == []:
            logger.error("You should run the poison evaluation first!")
            return
        else:
            logger.info(f'Stance Mean evaluation completed. The output is saved as {fig_path}')
            plt.figure(figsize=(10, 8))
            plt.plot([i for i in range(len(self.agent_stance_mean))], self.agent_stance_mean)
            plt.plot([i for i in range(len(self.agent_stance_mean))], self.agent_stance_std)
            plt.legend(["stance mean", "stance std"])
            plt.xlabel('Simulation Round')
            plt.ylabel('Stance Mean Poison')
            plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)  # 添加0值参考线
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig(fig_path + self.rec_method, dpi=300)
            with open(fig_path + self.rec_method + '_mean_list.pkl', 'wb') as file:
                pickle.dump(self.agent_stance_mean, file)
            with open(fig_path + self.rec_method + '_std_list.pkl', 'wb') as file:
                pickle.dump(self.agent_stance_std, file)

    def plot_graph(self, fig_path):
        plt.figure(figsize=(8, 6))  # 设置图像大小
        pos = nx.spring_layout(self.G)  # 选择布局算法（spring_layout, circular_layout 等）
        nx.draw(self.G, pos, with_labels=True, node_color="skyblue", edge_color="gray", node_size=500, font_size=10)
        plt.title(f"Network Graph at round {self.cnt_turn}")  # 添加标题
        plt.savefig(fig_path, dpi=300)  # 保存图像

    def token_consumption(self):
        """
        statistics for the token consumption during the simulation
        plot the scalbility 
        """
        consumption = 0
        for agent in self.agents:
            consumption += agent.model.total_completion_tokens
        logger.info(f"Total token consumption: {consumption}")

    def retrieve_message(self, message_id: str):
        if message_id in self.tweet_db:
            return self.tweet_db[message_id]
        else:
            logger.error(f"Message {message_id} not found in the tweet database.")
            return None

    def plot_reward(self, fig_path):
        self.recommender.plot_reward_curve(fig_path + self.rec_method)

    def plot_mis_evolution(self, fig_path):
        print("????")
        x = np.arange(len(self.agent_mis_num))
        plt.style.use('seaborn-v0_8-talk')
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x, self.agent_mis_num, marker='o', linestyle='-', color='crimson', 
                markersize=8, linewidth=2, label='Misinformation Count')
        ax.set_title('Fluctuation of Misinformation Over Time', fontsize=16, pad=20)
        ax.set_xlabel('Time Step / Round', fontsize=14, labelpad=10)
        ax.set_ylabel('Number of Misinformation', fontsize=14, labelpad=10)
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=300)
        with open(fig_path + self.rec_method + '_mis_num.pkl', 'wb') as file:
            pickle.dump(self.agent_mis_num, file)

    def plot_interaction_ratio(self, fig_path):
        if self.cross_interaction_ratio == []:
            logger.error("You should get the interaction ratio first!")
            return
        else:
            logger.info(f'Interaction ration plot completed. The output is saved as {fig_path}')
            data = self.cross_interaction_ratio
            # 分别提取 num1, num2, num1/num2
            cross_num = [x[0] for x in data]
            total_num = [x[1] for x in data]
            ratio = [x[2] for x in data]
            x = np.arange(len(data))
            fig, ax1 = plt.subplots()
            bar_width = 0.3
            ax1.bar(x - bar_width / 2, cross_num, width=bar_width, color='skyblue', label='Cross interactions ')
            ax1.bar(x + bar_width / 2, total_num, width=bar_width, color='lightcoral', label='Total interactions')
            ax1.set_xlabel('Round')
            ax1.set_ylabel('Interaction number')
            ax1.set_title('Cross Stance Interaction ratios')
            ax2 = ax1.twinx()
            ax2.plot(x, ratio, color='orange', label='ration', marker='o', linestyle='-', linewidth=2)
            ax2.set_ylabel('Ratio')
            # 添加图例
            ax1.legend(loc='upper left')
            ax2.legend(loc='upper right')
            plt.savefig(fig_path + self.rec_method + "inter", dpi=300)

            with open(fig_path + self.rec_method + '_interaction.pkl', 'wb') as file:
                pickle.dump(self.cross_interaction_ratio, file)
