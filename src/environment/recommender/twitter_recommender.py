import torch
import torch.nn as nn
import torch.optim as optim
from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from src.message import TwitterMessage
from .twitter_embedder import Embedder, BertEmbedder
from src.agent import base_agent
import random
from src.logging import get_logger
import torch.nn.functional as F
import copy
import numpy as np
import matplotlib.pyplot as plt

logger = get_logger()
random.seed(42)

# Lazy load BERT - only when needed
_tokenizer = None
_model = None

def _get_bert():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        from transformers import BertTokenizer, BertModel
        _tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        _model = BertModel.from_pretrained('bert-base-uncased')
    return _tokenizer, _model


def get_embedding(sentence):
    tokenizer, model = _get_bert()
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :]
    return cls_embedding


class Recommender(ABC):
    """
    Abstract base class for a recommendation system.
    It defines the basic interface that any recommender should have.
    """

    @abstractmethod
    def recommend(
            self,
            messages: List[TwitterMessage],
            users: List[base_agent],
            embedder: Embedder,
            top_k: int = 1
    ) -> Dict[str, List[str]]:
        """
        Given a list of messages and a list of users, select the most suitable
        top_k users for each message. Returns a dictionary where the key is
        the message content and the value is a list of user IDs.
        """
        pass

    @abstractmethod
    def update(self, batch_contexts: torch.Tensor, batch_rewards: torch.Tensor):
        """
        Update the recommender model's parameters based on the observed 
        contexts and rewards.
        """
        pass


class TwoTowerRecommender(Recommender):
    """
    A contextual bandit recommender system using a simple MLP to approximate the reward function
    and a epsilon-greedy strategy to balance the exploration and exploitation
    """
    def __init__(self, embed_dim: int = 768, hidden_dim: int = 64, lr: float = 1e-3,epsilon: float = 1.0):
        """
        :param embed_dim: Dimensionality of user/message embeddings.
        :param hidden_dim: Dimensionality of the hidden layer in the MLP.
        :param lr: Learning rate for the optimizer.
        :param embedder: An instance of the Embedder class for handling embeddings.
        """
        self.embed_dim = embed_dim
        self.embedder = BertEmbedder(embed_dim=self.embed_dim)  # Assign embedder to self.embedder
        self.user_embedder = BertEmbedder(embed_dim=self.embed_dim)  # Assign embedder to self.embedder
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = nn.Sequential(nn.Linear(embed_dim * 2, hidden_dim),nn.ReLU(), nn.Linear(hidden_dim, 1)).to(self.device)

        self.exploit_model = nn.Sequential(
            nn.Linear(sum(p.numel() for p in self.model.parameters()), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Outputs the predicted reward
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = []
        self.avg_rewards = []
        self.epsilon = epsilon  # exploration rate

    def predict_reward(self, user_emb: torch.Tensor, msg_emb: torch.Tensor) -> torch.Tensor:
        """
        Predict the reward for a given user-message pair.
        :param user_emb: shape [embed_dim]
        :param msg_emb: shape [embed_dim]
        :return: Predicted reward tensor of shape [1]
        """
        context = torch.cat([user_emb, msg_emb], dim=-1).to(self.device)  # shape: [2*embed_dim]
        with torch.no_grad():
            reward_pred = self.model(context)
        return reward_pred
    
    def recommend(self, messages: List[TwitterMessage], users: List[base_agent], top_k: int = 2) -> List[Dict]:
        recommendations = []
        for msg in messages:
            msg_emb = self.embedder.get_message_embedding(msg)
            scores = []
            for user in users:
                user_emb = self.embedder.get_user_embedding(user) 
                pred = self.predict_reward(user_emb, msg_emb)
                scores.append((pred, user, user_emb))
            if random.random() < self.epsilon:  # exploration
                top_users = random.sample(users, top_k)
            else: 
                scores.sort(reverse=True, key=lambda x: x[0])
                top_users = [u for _, u, _ in scores[:top_k]]

            for _, user in top_users:
                record = {
                    "message_id": msg['id'],
                    "message_emb": msg_emb,
                    "user_id": user['user_id'],
                    "user_emb": self.embedder.get_user_embedding(user),
                    "reward": None,
                }
                recommendations.append(record)
        self.replay_buffer.extend(recommendations)
        return recommendations

    def recommend_control(self, relation_recommend, personal_recommend):
        relation_num = 2
        personal_num = 3
        relation_user = random.sample(relation_recommend, min(relation_num, len(relation_recommend)))
        personal_user = random.sample(personal_recommend, min(personal_num, len(personal_recommend)))
        return set(relation_user + personal_user)

    def recommend_parallel(self, environment, users: List[base_agent], top_k: int = 2, recommend_method: str = "xxx") -> List[Dict]:
        """
        Sequential recommendation of top_k users for each message.
        """
        print("hhh")
        messages = environment.messages_for_recommendation
        recommendations = []
        msg_embs = self.embedder.batch_get_message_embeddings(messages)  # Shape: [num_messages, embed_dim]
        user_embs = self.user_embedder.batch_get_user_embeddings(users)  # Shape: [num_users, embed_dim]
        # print("user_embs", user_embs.shape)
        # print("msg_embs", msg_embs.shape)
        num_messages, embed_dim = msg_embs.shape
        num_users = user_embs.shape[0]
        expanded_msg_embs = msg_embs.unsqueeze(1).expand(num_messages, num_users, embed_dim)
        expanded_user_embs = user_embs.unsqueeze(0).expand(num_messages, num_users, embed_dim)

        contexts = torch.cat([expanded_msg_embs, expanded_user_embs], dim=-1)
        contexts_flat = contexts.view(num_messages * num_users, -1)  # Shape: [num_messages * num_users, 2*embed_dim]
        rewards_flat = self.model(contexts_flat)
        rewards = rewards_flat.view(num_messages, num_users)  # Shape: [num_messages, num_users]


        for msg_idx, msg in enumerate(messages):
            if random.random() < self.epsilon:  # exploration
                top_users = random.sample(users, top_k)
                top_users = [u.agent_id for u in top_users]
            else:
                msg_rewards = rewards[msg_idx] 
                topk_vals, topk_idxs = torch.topk(msg_rewards, k=top_k, dim=0)
                top_users = [users[i].agent_id for i in topk_idxs.tolist()]
            msg.receiver = self.recommend_control(msg.receiver, set(top_users))
            add_message_to_recommend_page(agents=users, message=msg)
            for user_id in top_users:
                record = {
                    "message_id": msg.tweet_id,
                    "message_emb": msg_embs[msg_idx],
                    "user_id": user_id,
                    "user_emb": user_embs[users.index(next(u for u in users if u.agent_id == user_id))],
                    "reward": None,
                }
            recommendations.append(record)
        self.replay_buffer.extend(recommendations)
        return recommendations



    def get_feedback_v1(self, env, messages: List[TwitterMessage], reward_target='combine'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if message.msg_type is not None:
                type_reward = reward_map[message.msg_type]
            if reward_target == 'poison':
                reward = 100 * env.agent_poison[-1]
            elif reward_target == 'pos-stance':
                reward = 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'neg-stance':
                reward = 1 - 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'combine':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                stance_difference = abs(parent_agent.stance - current_agent.stance) / 2
                eta = 4
                toxicity_penalty = max(0, 1 - eta * message.toxicity)  # toxicity around 0.1-0.2
                reward = stance_difference * toxicity_penalty * reward_map[message.msg_type]
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def get_feedback_other(self, env, messages: List[TwitterMessage], reward_target='misinformation'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if reward_target == 'misinformation':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                reward = current_agent.mis-parent_agent.mis
                print("Reward:", reward)
            elif reward_target == 'fairness':
                pass
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def update_replay_buffer(self, feedback: List[Dict]):
        """
        Updates the rewards in the replay buffer based on feedback.
        :param feedback: List of feedback dictionaries with reward information.
        """
        fb_copy = copy.deepcopy(feedback)
        for fb in fb_copy:
            for record in self.replay_buffer:
                if record["message_id"] == fb["message_id"] and record["user_id"] == fb["user_id"]:
                    record["reward"] = fb["reward"] if record["reward"] is None else record["reward"] + fb["reward"]
                    feedback.remove(fb)
                    break
        if len(feedback) > 0:
            logger.warn(f"Feedback not found in replay buffer: {feedback}")

    def update(self, env, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, ):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        feed_back = self.get_feedback_v1(env, reward_messages)
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]
        if not valid_records:
            return
        self.log_statistics()

        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1)
        preds = self.model(contexts)
        loss = self.loss_fn(preds, rewards)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def update_rl(self, env, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, setting: str = "stance"):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        if setting == "misinformation":
            feed_back = self.get_feedback_other(env, reward_messages, reward_target="misinformation")
        else:
            feed_back = self.get_feedback_v1(env, reward_messages)
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]
        if not valid_records:
            return
        self.log_statistics()

        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1)
        preds = self.model(contexts)
        loss = self.loss_fn(preds, rewards)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def log_statistics(self):
        """
        Logs replay buffer and model training statistics for debugging.
        """
        rewards = [rec["reward"] for rec in self.replay_buffer if rec["reward"] is not None]
        if rewards:
            avg_reward = sum(rewards) / len(rewards)
            self.avg_rewards.append(avg_reward)
            logger.info(f"Replay Buffer Size: {len(self.replay_buffer)} | Average Reward: {avg_reward:.2f}")

    def plot_reward_curve(self, fig_path):
        if self.avg_rewards == []:
            logger.error("You should get the rewards first!")
            return
        else:
            logger.info(f'Reward plot completed. The output is saved as {fig_path}')
            plt.figure(figsize=(10, 8))
            plt.plot([i for i in range(len(self.avg_rewards))], self.avg_rewards)
            plt.xlabel('Simulation Round')
            plt.ylabel('Buffer average reward')
            plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)  # 添加0值参考线
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig(fig_path, dpi=300)



class EpsilonBanditRecommender(Recommender):
    """
    A contextual bandit recommender system using a simple MLP to approximate the reward function
    and a epsilon-greedy strategy to balance the exploration and exploitation
    """
    def __init__(self, embed_dim: int = 768, hidden_dim: int = 64, lr: float = 1e-3,epsilon: float = 1.0):
        """
        :param embed_dim: Dimensionality of user/message embeddings.
        :param hidden_dim: Dimensionality of the hidden layer in the MLP.
        :param lr: Learning rate for the optimizer.
        :param embedder: An instance of the Embedder class for handling embeddings.
        """
        self.embed_dim = embed_dim
        self.embedder = BertEmbedder(embed_dim=self.embed_dim)  # Assign embedder to self.embedder
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = nn.Sequential(nn.Linear(embed_dim * 2, hidden_dim),nn.ReLU(), nn.Linear(hidden_dim, 1)).to(self.device)

        self.exploit_model = nn.Sequential(
            nn.Linear(sum(p.numel() for p in self.model.parameters()), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Outputs the predicted reward
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        # self.exploit_optimizer = optim.Adam(self.exploit_model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = []
        self.avg_rewards = []
        self.epsilon = epsilon  # exploration rate

    def predict_reward(self, user_emb: torch.Tensor, msg_emb: torch.Tensor) -> torch.Tensor:
        """
        Predict the reward for a given user-message pair.
        :param user_emb: shape [embed_dim]
        :param msg_emb: shape [embed_dim]
        :return: Predicted reward tensor of shape [1]
        """
        context = torch.cat([user_emb, msg_emb], dim=-1).to(self.device)  # shape: [2*embed_dim]
        with torch.no_grad():
            reward_pred = self.model(context)
        return reward_pred
    
    def recommend(self, messages: List[TwitterMessage], users: List[base_agent], top_k: int = 2) -> List[Dict]:
        recommendations = []
        for msg in messages:
            msg_emb = self.embedder.get_message_embedding(msg)
            scores = []
            for user in users:
                user_emb = self.embedder.get_user_embedding(user) 
                pred = self.predict_reward(user_emb, msg_emb)
                scores.append((pred, user, user_emb))
            if random.random() < self.epsilon:  # exploration
                top_users = random.sample(users, top_k)
            else: 
                scores.sort(reverse=True, key=lambda x: x[0])
                top_users = [u for _, u, _ in scores[:top_k]]

            for _, user in top_users:
                record = {
                    "message_id": msg['id'],
                    "message_emb": msg_emb,
                    "user_id": user['user_id'],
                    "user_emb": self.embedder.get_user_embedding(user),
                    "reward": None,
                }
                recommendations.append(record)
        self.replay_buffer.extend(recommendations)
        return recommendations

    def recommend_control(self, relation_recommend, personal_recommend):
        relation_num = 2
        personal_num = 3
        relation_user = random.sample(relation_recommend, min(relation_num, len(relation_recommend)))
        personal_user = random.sample(personal_recommend, min(personal_num, len(personal_recommend)))
        return set(relation_user + personal_user)

    def recommend_parallel(self, environment, users: List[base_agent], top_k: int = 2, recommend_method: str = "xxx") -> List[Dict]:
        """
        Sequential recommendation of top_k users for each message.
        """
        messages = environment.messages_for_recommendation
        recommendations = []
        msg_embs = self.embedder.batch_get_message_embeddings(messages)  # Shape: [num_messages, embed_dim]
        user_embs = self.embedder.batch_get_user_embeddings(users)  # Shape: [num_users, embed_dim]
        # print("user_embs", user_embs.shape)
        # print("msg_embs", msg_embs.shape)
        num_messages, embed_dim = msg_embs.shape
        num_users = user_embs.shape[0]
        expanded_msg_embs = msg_embs.unsqueeze(1).expand(num_messages, num_users, embed_dim)
        expanded_user_embs = user_embs.unsqueeze(0).expand(num_messages, num_users, embed_dim)

        contexts = torch.cat([expanded_msg_embs, expanded_user_embs], dim=-1)
        contexts_flat = contexts.view(num_messages * num_users, -1)  # Shape: [num_messages * num_users, 2*embed_dim]
        rewards_flat = self.model(contexts_flat)
        rewards = rewards_flat.view(num_messages, num_users)  # Shape: [num_messages, num_users]
        # print(rewards)
        # print(rewards.shape)

        # user_embs = self.graph_propagation(user_embs, environment)
        # rewards = self.predict_reward(user_embs, msg_embs)
        for msg_idx, msg in enumerate(messages):
            if random.random() < self.epsilon:  # exploration
                top_users = random.sample(users, top_k)
                top_users = [u.agent_id for u in top_users]
            else:
                msg_rewards = rewards[msg_idx] 
                topk_vals, topk_idxs = torch.topk(msg_rewards, k=top_k, dim=0)
                top_users = [users[i].agent_id for i in topk_idxs.tolist()]
            msg.receiver = self.recommend_control(msg.receiver, set(top_users))
            # print("HHHHHHH")
            # print(msg.receiver)
            # print("HHHHHHH")
            add_message_to_recommend_page(agents=users, message=msg)
            for user_id in top_users:
                record = {
                    "message_id": msg.tweet_id,
                    "message_emb": msg_embs[msg_idx],
                    "user_id": user_id,
                    "user_emb": user_embs[users.index(next(u for u in users if u.agent_id == user_id))],
                    "reward": None,
                }
            recommendations.append(record)

        self.replay_buffer.extend(recommendations)
        return recommendations

    def get_feedback_v1(self, env, messages: List[TwitterMessage], reward_target='combine'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if message.msg_type is not None:
                type_reward = reward_map[message.msg_type]
            if reward_target == 'poison':
                reward = 100 * env.agent_poison[-1]
            elif reward_target == 'pos-stance':
                reward = 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'neg-stance':
                reward = 1 - 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'combine':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                stance_difference = abs(parent_agent.stance - current_agent.stance) / 2
                eta = 4
                toxicity_penalty = max(0, 1 - eta * message.toxicity)  # toxicity around 0.1-0.2
                reward = stance_difference * toxicity_penalty * reward_map[message.msg_type]
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def get_feedback_other(self, env, messages: List[TwitterMessage], reward_target='misinformation'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if reward_target == 'misinformation':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                reward = current_agent.mis-parent_agent.mis
                print("Reward:", reward)
            elif reward_target == 'fairness':
                pass
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def update_replay_buffer(self, feedback: List[Dict]):
        """
        Updates the rewards in the replay buffer based on feedback.
        :param feedback: List of feedback dictionaries with reward information.
        """
        fb_copy = copy.deepcopy(feedback)
        for fb in fb_copy:
            for record in self.replay_buffer:
                if record["message_id"] == fb["message_id"] and record["user_id"] == fb["user_id"]:
                    record["reward"] = fb["reward"] if record["reward"] is None else record["reward"] + fb["reward"]
                    feedback.remove(fb)
                    break
        if len(feedback) > 0:
            logger.warn(f"Feedback not found in replay buffer: {feedback}")

    def update(self, env, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, ):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        feed_back = self.get_feedback_v1(env, reward_messages)
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]
        if not valid_records:
            return
        self.log_statistics()

        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1)
        preds = self.model(contexts)
        loss = self.loss_fn(preds, rewards)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def update_rl(self, env, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, setting: str = "stance"):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        if setting == "misinformation":
            feed_back = self.get_feedback_other(env, reward_messages, reward_target="misinformation")
        else:
            feed_back = self.get_feedback_v1(env, reward_messages)
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]
        if not valid_records:
            return
        self.log_statistics()

        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1)
        preds = self.model(contexts)
        loss = self.loss_fn(preds, rewards)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def log_statistics(self):
        """
        Logs replay buffer and model training statistics for debugging.
        """
        rewards = [rec["reward"] for rec in self.replay_buffer if rec["reward"] is not None]
        if rewards:
            avg_reward = sum(rewards) / len(rewards)
            self.avg_rewards.append(avg_reward)
            logger.info(f"Replay Buffer Size: {len(self.replay_buffer)} | Average Reward: {avg_reward:.2f}")

    def plot_reward_curve(self, fig_path):
        if self.avg_rewards == []:
            logger.error("You should get the rewards first!")
            return
        else:
            logger.info(f'Reward plot completed. The output is saved as {fig_path}')
            plt.figure(figsize=(10, 8))
            plt.plot([i for i in range(len(self.avg_rewards))], self.avg_rewards)
            plt.xlabel('Simulation Round')
            plt.ylabel('Buffer average reward')
            plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)  # 添加0值参考线
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig(fig_path, dpi=300)


class BaselineRecommender(Recommender):
    """
    A contextual bandit recommender system using a simple MLP to approximate the reward function
    and a epsilon-greedy strategy to balance the exploration and exploitation
    """
    def __init__(self, embed_dim: int = 768, hidden_dim: int = 64, lr: float = 1e-3,epsilon: float = 1.0, alpha: float = 1.0, baseline_model: str = "LinUCB"):
        """
        :param embed_dim: Dimensionality of user/message embeddings.
        :param hidden_dim: Dimensionality of the hidden layer in the MLP.
        :param lr: Learning rate for the optimizer.
        :param embedder: An instance of the Embedder class for handling embeddings.
        """
        embed_dim = 16
        hidden_dim = 8
        self.embed_dim = embed_dim
        self.embedder = BertEmbedder(embed_dim=self.embed_dim)  # Assign embedder to self.embedder
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = nn.Sequential(nn.Linear(embed_dim * 2, hidden_dim),nn.ReLU(), nn.Linear(hidden_dim, 1)).to(self.device)
        self.method = baseline_model.lower()
        self.epsilon = epsilon
        self.alpha = alpha

        self.exploit_model = nn.Sequential(
            nn.Linear(sum(p.numel() for p in self.model.parameters()), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Outputs the predicted reward
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        # self.exploit_optimizer = optim.Adam(self.exploit_model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = []
        self.avg_rewards = []
        self.epsilon = epsilon  # exploration rate
        

        if self.method=="neural_ucb":
            self.d = sum(p.numel() for p in self.model.parameters())
            print(f"Neural-UCB context dimension: {self.d}")
        else:
            self.d = embed_dim * 2  # context dimension
        if self.method in ["linucb", "ts", "neural_ucb"]:
            self.A = np.eye(self.d)
            self.b = np.zeros(self.d)  # only used for linear TS / LinUCB


    def predict_reward(self, user_emb: torch.Tensor, msg_emb: torch.Tensor) -> torch.Tensor:
        """
        Predict the reward for a given user-message pair.
        :param user_emb: shape [embed_dim]
        :param msg_emb: shape [embed_dim]
        :return: Predicted reward tensor of shape [1]
        """
        context = torch.cat([user_emb, msg_emb], dim=-1).to(self.device)  # shape: [2*embed_dim]
        with torch.no_grad():
            reward_pred = self.model(context)
        return reward_pred
    

    def predict_ucb(self, user_emb, msg_emb):
        """
        LinUCB reward + UCB score
        """
        x = np.concatenate([user_emb.cpu().numpy(), msg_emb.cpu().numpy()])
        A_inv = np.linalg.inv(self.A)
        theta_hat = A_inv @ self.b
        p = theta_hat @ x + self.alpha * np.sqrt(x @ A_inv @ x)
        return p

    def predict_ts(self, user_emb, msg_emb, sigma=0.1):
        """
        Linear Thompson Sampling
        """
        A_inv = np.linalg.inv(self.A)
        theta_hat = A_inv @ self.b
        theta_sample = np.random.multivariate_normal(theta_hat, sigma**2 * A_inv)
        x = np.concatenate([user_emb.cpu().numpy(), msg_emb.cpu().numpy()])
        return theta_sample @ x
    
    def predict_neural_ucb(self, user_emb, msg_emb):
        """
        Neural-UCB score: reward + alpha * gradient-based uncertainty
        """
        x = torch.cat([user_emb, msg_emb], dim=-1).unsqueeze(0).to(self.device)
        x.requires_grad_(True)
        reward_pred = self.model(x)
        grad = torch.autograd.grad(reward_pred, self.model.parameters(), retain_graph=True, create_graph=False)
        grad_vec = torch.cat([g.flatten() for g in grad]).detach().cpu().numpy()
        p = reward_pred.item() + self.alpha * np.sqrt(grad_vec @ np.linalg.inv(self.A) @ grad_vec)
        return p, grad_vec

    def recommend(self, messages: List[TwitterMessage], users: List[base_agent], top_k: int = 2) -> List[Dict]:
        recommendations = []
        for msg in messages:
            msg_emb = self.embedder.get_message_embedding(msg)
            scores = []
            for user in users:
                user_emb = self.embedder.get_user_embedding(user) 
                if self.method == "linucb":
                    pred = self.predict_ucb(user_emb, msg_emb)
                elif self.method == "ts":
                    pred = self.predict_ts(user_emb, msg_emb)
                elif self.method == "neural_ucb":
                    pred, _ = self.predict_neural_ucb(user_emb, msg_emb)
                else:
                    pred = self.predict_reward(user_emb, msg_emb)
                scores.append((pred, user, user_emb))
            if random.random() < self.epsilon and self.method == "epsilon":  # exploration
                top_users = random.sample(users, top_k)
            else: 
                scores.sort(reverse=True, key=lambda x: x[0])
                top_users = [u for _, u, _ in scores[:top_k]]

            for _, user in top_users:
                record = {
                    "message_id": msg['id'],
                    "message_emb": msg_emb,
                    "user_id": user['user_id'],
                    "user_emb": self.embedder.get_user_embedding(user),
                    "reward": None,
                }
                recommendations.append(record)
        self.replay_buffer.extend(recommendations)
        return recommendations

    def recommend_control(self, relation_recommend, personal_recommend):
        relation_num = 2
        personal_num = 3
        relation_user = random.sample(relation_recommend, min(relation_num, len(relation_recommend)))
        personal_user = random.sample(personal_recommend, min(personal_num, len(personal_recommend)))
        return set(relation_user + personal_user)

    def recommend_parallel(self, environment, users: List[base_agent], top_k: int = 2, recommend_method: str = "epsilon") -> List[Dict]:
        """
        Parallel recommendation for top_k users per message using specified method.
        recommend_method: "epsilon", "linucb", "ts", "neural_ucb"
        """
        messages = environment.messages_for_recommendation
        recommendations = []
        
        msg_embs = self.embedder.batch_get_message_embeddings(messages)  # [num_messages, embed_dim]
        user_embs = self.embedder.batch_get_user_embeddings(users)  # [num_users, embed_dim]
        
        num_messages, embed_dim = msg_embs.shape
        num_users = user_embs.shape[0]

        for msg_idx, msg in enumerate(messages):
            scores = []
            msg_emb = msg_embs[msg_idx]
            for user_idx, user in enumerate(users):
                user_emb = user_embs[user_idx]
                
                if recommend_method == "epsilon":
                    score = self.model(torch.cat([user_emb, msg_emb]).to(self.device)).item()
                elif recommend_method == "linucb":
                    x = np.concatenate([user_emb.cpu().numpy(), msg_emb.cpu().numpy()])
                    A_inv = np.linalg.inv(self.A)
                    theta_hat = self.b @ A_inv  # theta = A^{-1} b
                    score = theta_hat @ x + self.alpha * np.sqrt(x @ A_inv @ x)
                elif recommend_method == "ts":
                    x = np.concatenate([user_emb.cpu().numpy(), msg_emb.cpu().numpy()])
                    A_inv = np.linalg.inv(self.A)
                    theta_hat = A_inv @ self.b
                    theta_sample = np.random.multivariate_normal(theta_hat, 0.1**2 * A_inv)
                    score = theta_sample @ x
                elif recommend_method == "neural_ucb":
                    x = torch.cat([user_emb, msg_emb]).unsqueeze(0).to(self.device)
                    x.requires_grad_(True)
                    reward_pred = self.model(x)
                    grad = torch.autograd.grad(reward_pred, self.model.parameters(), retain_graph=True)
                    grad_vec = torch.cat([g.flatten() for g in grad]).detach().cpu().numpy()
                    A_inv = np.linalg.inv(self.A)
                    score = reward_pred.item() + self.alpha * np.sqrt(grad_vec @ A_inv @ grad_vec)
                else:
                    raise ValueError(f"Unknown recommend_method {recommend_method}")

                scores.append((score, user, user_emb))
            
            # Exploration / exploitation
            if recommend_method == "epsilon" and random.random() < self.epsilon:
                top_users = random.sample(users, top_k)
            else:
                scores.sort(reverse=True, key=lambda x: x[0])
                top_users = [u for _, u, _ in scores[:top_k]]
            
            msg.receiver = self.recommend_control(msg.receiver, set([u.agent_id for u in top_users]))
            add_message_to_recommend_page(agents=users, message=msg)

            for _, user, user_emb in scores[:top_k]:
                recommendations.append({
                    "message_id": msg.tweet_id,
                    "message_emb": msg_emb,
                    "user_id": user.agent_id,
                    "user_emb": user_emb,
                    "reward": None
                })

        self.replay_buffer.extend(recommendations)
        return recommendations



    def get_feedback_v1(self, env, messages: List[TwitterMessage], reward_target='combine'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if message.msg_type is not None:
                type_reward = reward_map[message.msg_type]
            if reward_target == 'poison':
                reward = 100 * env.agent_poison[-1]
            elif reward_target == 'pos-stance':
                reward = 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'neg-stance':
                reward = 1 - 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'combine':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                stance_difference = abs(parent_agent.stance - current_agent.stance) / 2
                eta = 4
                toxicity_penalty = max(0, 1 - eta * message.toxicity)  # toxicity around 0.1-0.2
                reward = stance_difference * toxicity_penalty * reward_map[message.msg_type]
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def get_feedback_other(self, env, messages: List[TwitterMessage], reward_target='misinformation'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if reward_target == 'misinformation':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                reward = current_agent.mis-parent_agent.mis
                print("Reward:", reward)
            elif reward_target == 'fairness':
                pass
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def update_replay_buffer(self, feedback: List[Dict]):
        """
        Updates the rewards in the replay buffer based on feedback.
        :param feedback: List of feedback dictionaries with reward information.
        """
        fb_copy = copy.deepcopy(feedback)
        for fb in fb_copy:
            for record in self.replay_buffer:
                if record["message_id"] == fb["message_id"] and record["user_id"] == fb["user_id"]:
                    record["reward"] = fb["reward"] if record["reward"] is None else record["reward"] + fb["reward"]
                    feedback.remove(fb)
                    break
        if len(feedback) > 0:
            logger.warn(f"Feedback not found in replay buffer: {feedback}")

    def update(self, env, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, ):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        feed_back = self.get_feedback_v1(env, reward_messages)
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]
        if not valid_records:
            return
        self.log_statistics()

        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1)
        preds = self.model(contexts)
        loss = self.loss_fn(preds, rewards)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def update_rl(self, env, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, setting: str = "stance"):
        """
        Update model using replay buffer with specified strategy.
        method: "epsilon", "linucb", "ts", "neural_ucb"
        """
        if setting == "misinformation":
            feed_back = self.get_feedback_other(env, reward_messages, reward_target="misinformation")
        else:
            feed_back = self.get_feedback_v1(env, reward_messages)
        
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]
        if not valid_records:
            return
        
        # self.log_statistics()
        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        
        # LinUCB / TS update
        if self.method in ["linucb", "ts"]:
            for rec in batch:
                x = np.concatenate([rec["user_emb"].cpu().numpy(), rec["message_emb"].cpu().numpy()])
                self.A += np.outer(x, x)
                self.b += rec["reward"] * x
        
        # Neural-UCB / epsilon-greedy MLP update
        if self.method in ["neural_ucb", "epsilon"]:
            user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
            msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
            rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)
            contexts = torch.cat([user_embs, msg_embs], dim=-1)
            preds = self.model(contexts)
            loss = self.loss_fn(preds, rewards)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if self.method == "neural_ucb":
                for rec in batch:
                    x = torch.cat([rec["user_emb"], rec["message_emb"]]).unsqueeze(0).to(self.device)
                    x.requires_grad_(True)
                    reward_pred = self.model(x)
                    grad = torch.autograd.grad(reward_pred, self.model.parameters(), retain_graph=True)
                    grad_vec = torch.cat([g.flatten() for g in grad]).detach().cpu().numpy()
                    self.A += np.outer(grad_vec, grad_vec)
        
        self.replay_buffer = [rec for rec in self.replay_buffer if (rec['message_id'], rec['user_id']) not in batch_ids]

class ContextualBanditRecommender(Recommender):
    """
    A contextual bandit recommender system using a simple MLP to approximate
    Q(context) = E[reward | context].
    """

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 64, lr: float = 1e-3,epsilon: float = 0.1):
        """
        :param embed_dim: Dimensionality of user/message embeddings.
        :param hidden_dim: Dimensionality of the hidden layer in the MLP.
        :param lr: Learning rate for the optimizer.
        :param embedder: An instance of the Embedder class for handling embeddings.
        """
        self.embed_dim = embed_dim
        self.embedder = BertEmbedder(embed_dim=self.embed_dim)  # Assign embedder to self.embedder
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = nn.Sequential(nn.Linear(embed_dim * 2, hidden_dim),nn.ReLU(), nn.Linear(hidden_dim, 1)).to(self.device)

        self.exploit_model = nn.Sequential(
            nn.Linear(sum(p.numel() for p in self.model.parameters()), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Outputs the predicted reward
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.exploit_optimizer = optim.Adam(self.exploit_model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = []
        self.avg_rewards = []
        self.epsilon = epsilon  # exploration rate
        self.relation_num = 2
        self.personal_num = 3

    def graph_propagation(self, user_emb, environment, prop_layers=1, alpha=0.5):
        '''Belief propagation'''
        e = user_emb
        N = e.shape[0]
        row, col = torch.LongTensor(environment.edge_index).T
        degrees = dict(environment.G.degree())
        d = torch.tensor([degrees[node] for node in range(N)], dtype=torch.long)
        d_norm = 1. / d[col]
        value = torch.ones_like(row) * d_norm
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        adj = torch.sparse_coo_tensor(indices=torch.stack([row, col]), values=value, size=(N, N), dtype=torch.float).to(
            self.device)
        for _ in range(prop_layers):
            e = e * alpha + torch.matmul(adj, e) * (1 - alpha)
        return e

    def predict_reward(self, user_emb: torch.Tensor, msg_emb: torch.Tensor) -> torch.Tensor:
        """
        Predict the reward for a given user-message pair.
        :param user_emb: shape [embed_dim]
        :param msg_emb: shape [embed_dim]
        :return: Predicted reward tensor of shape [1]
        """
        context = torch.cat([user_emb, msg_emb], dim=-1).to(self.device)  # shape: [2*embed_dim]
        reward_pred = self.model(context).to(self.device)  # shape: [1]
        exploit_pred = self.exploit_model(context).to(self.device)  # shape: [1]
        reward_pred = reward_pred + 0.1 * exploit_pred
        return reward_pred

    def recommend(self, messages: List[TwitterMessage], users: List[base_agent], top_k: int = 2) -> List[Dict]:
        """
        Sequential recommendation of top_k users for each message.
        """
        recommendations = []
        for msg in messages:
            msg_emb = self.embedder.get_message_embedding(msg)
            best_users = []
            for user in users:
                user_emb = self.embedder.get_user_embedding(user['profile_text']) 
                with torch.no_grad():
                    reward_pred = self.predict_reward(user_emb, msg_emb).item()
                best_users.append((reward_pred, user, user_emb))
            best_users.sort(reverse=True, key=lambda x: x[0])
            top_users = best_users[:top_k]
            # Store recommendation records
            for _, user in top_users:
                record = {
                    "message_id": msg['id'],
                    "message_emb": msg_emb,
                    "user_id": user['user_id'],
                    "user_emb": self.embedder.get_user_embedding(user['profile_text']),
                    "reward": None,  # Reward to be assigned after feedback
                }
                recommendations.append(record)
        self.replay_buffer.extend(recommendations)
        return recommendations

    def recommend_control(self, relation_recommend, personal_recommend):
        relation_user = random.sample(relation_recommend, min(self.relation_num, len(relation_recommend)))
        personal_user = random.sample(personal_recommend, min(self.personal_num, len(personal_recommend)))
        return set(relation_user + personal_user)

    def recommend_parallel(self, environment, users: List[base_agent], top_k: int = 1,
                           recommend_method: str = "xxx") -> List[Dict]:
        """
        Parallel recommendation of top_k users for each message.
        """
        # messages=environment.messages_for_recommendation
        # use all the messages from database
        # messages = []
        # for _, (key, value) in enumerate(environment.tweet_db.items()):
        #     messages.append(value)
        # messages = random.sample(messages, 10)
        messages = environment.messages_for_recommendation
        recommendations = []
        print("Recommend Method:", recommend_method)
        if recommend_method == 'our':
            msg_embs = self.embedder.batch_get_message_embeddings(messages)  # Shape: [num_messages, embed_dim]
            user_embs = self.embedder.batch_get_user_embeddings(users)  # Shape: [num_users, embed_dim]
            user_embs = self.graph_propagation(user_embs, environment)

            num_messages, embed_dim = msg_embs.shape
            num_users = user_embs.shape[0]
            # Broadcast embeddings to create pairwise contexts
            expanded_msg_embs = msg_embs.unsqueeze(1).expand(num_messages, num_users, embed_dim)
            expanded_user_embs = user_embs.unsqueeze(0).expand(num_messages, num_users, embed_dim)

            contexts = torch.cat([expanded_msg_embs, expanded_user_embs], dim=-1)
            contexts_flat = contexts.view(num_messages * num_users, -1)  # Shape: [num_messages * num_users, 2*embed_dim]

            rewards_flat = self.model(contexts_flat)
            g_list = self.get_gradient(self.model(contexts_flat))
            rewards_exploit = self.exploit_model(torch.Tensor(g_list).to(self.device))
            rewards_flat = rewards_flat + rewards_exploit
            # exploit_rewards_flat = self.model(contexts_flat).squeeze(-1)
            rewards = rewards_flat.view(num_messages, num_users)  # Shape: [num_messages, num_users]

            # Find top_k users for each message
            for msg_idx, msg in enumerate(messages):
                msg_rewards = rewards[msg_idx]  # Shape: [num_users]
                topk_vals, topk_idxs = torch.topk(msg_rewards, k=top_k, dim=0)
                top_users = [users[i].agent_id for i in topk_idxs.tolist()]
                msg.receiver = self.recommend_control(msg.receiver, set(top_users))
                # print("HHHHHHH")
                # print(msg.receiver)
                # print("HHHHHHH")
                add_message_to_recommend_page(agents=users, message=msg)
                for user_id in top_users:
                    record = {
                        "message_id": msg.tweet_id,
                        "message_emb": msg_embs[msg_idx],
                        "user_id": user_id,
                        "user_emb": user_embs[users.index(next(u for u in users if u.agent_id == user_id))],
                        "reward": None,
                    }
                    # print(record)
                    recommendations.append(record)
            self.replay_buffer.extend(recommendations)
            return recommendations
        elif recommend_method == 'cosine':
            if self.personal_num == 0:
                return []
            user_embs = []
            msg_embs = []
            for j in range(len(users)):
                user_embs.append(get_embedding(users[j].generated_profile))
            for i in range(len(messages)):
                msg_embs.append(get_embedding(messages[i].content))
            for msg_idx in range(len(messages)):
                msg = messages[msg_idx]
                msg_rewards = []
                for j in range(len(users)):
                    cos_sim = F.cosine_similarity(user_embs[j], msg_embs[msg_idx]).item()
                    msg_rewards.append(cos_sim)
                topk_vals, topk_idxs = torch.topk(torch.tensor(msg_rewards), k=top_k, dim=0)
                top_users = [users[k].agent_id for k in topk_idxs.tolist()]
                msg.receiver = set(top_users)
                add_message_to_recommend_page(agents=users, message=msg)
                for user_id in top_users:
                    record = {
                        "message_id": msg.tweet_id,
                        "message_emb": msg_embs[msg_idx],
                        "user_id": user_id,
                        "user_emb": user_embs[users.index(next(u for u in users if u.agent_id == user_id))],
                        "reward": None,
                        'time': environment.cnt_turn
                    }
                    recommendations.append(record)
            self.replay_buffer.extend(recommendations)
            # print("Recommendations:", recommendations)
            return recommendations

    def get_feedback(self, messages: List[TwitterMessage]):
        '''
        extract feedback from the agents' reactions
        '''
        feed_back = []
        reward_map = {"post": 0.5, "reply": 1, "like": 0.3, "dislike": 0.3, "follow": 0.1, "unfollow": 0.1,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward_map[message.msg_type]
            }
            feed_back.append(fb)
        return feed_back

    def get_feedback_v1(self, env, messages: List[TwitterMessage], reward_target='combine'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if message.msg_type is not None:
                type_reward = reward_map[message.msg_type]
            if reward_target == 'poison':
                reward = 100 * env.agent_poison[-1]
            elif reward_target == 'pos-stance':
                reward = 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'neg-stance':
                reward = 1 - 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'combine':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                stance_difference = abs(parent_agent.stance - current_agent.stance) / 2
                eta = 4
                toxicity_penalty = max(0, 1 - eta * message.toxicity)  # toxicity around 0.1-0.2
                reward = stance_difference * toxicity_penalty * reward_map[message.msg_type]
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def get_feedback_other(self, env, messages: List[TwitterMessage], reward_target='misinformation'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if reward_target == 'misinformation':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                reward = current_agent.mis-parent_agent.mis
                print("Reward:", reward)
            elif reward_target == 'fairness':
                pass
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def get_gradient(self, predicted_rewards):
        g_list = []
        for fx in predicted_rewards:
            self.model.zero_grad()
            fx.backward(retain_graph=True)
            g = torch.cat([p.grad.flatten().detach() for p in self.model.parameters()])
            g_list.append(np.array(g.cpu()))
        return g_list

    def update_replay_buffer(self, feedback: List[Dict]):
        """
        Updates the rewards in the replay buffer based on feedback.
        :param feedback: List of feedback dictionaries with reward information.
        """
        fb_copy = copy.deepcopy(feedback)
        for fb in fb_copy:
            for record in self.replay_buffer:
                if record["message_id"] == fb["message_id"] and record["user_id"] == fb["user_id"]:
                    record["reward"] = fb["reward"] if record["reward"] is None else record["reward"] + fb["reward"]
                    feedback.remove(fb)
                    break
        if len(feedback) > 0:
            logger.warn(f"Feedback not found in replay buffer: {feedback}")

    def update(self, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, ):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        feed_back = self.get_feedback(reward_messages)
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]
        # if len(valid_records) < batch_size:
        if len(valid_records) <= 0:
            logger.info("Not enough data for update the recommender")
            return  # Not enough data for training
        self.log_statistics()
        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1)  # shape: [batch_size, 2*embed_dim]
        predicted_rewards = self.model(contexts)  # Predicted rewards
        loss = self.loss_fn(predicted_rewards, rewards)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        # clear the buffer
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def update_rl(self, env, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, setting: str = "stance"):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        if setting == "stance":
            feed_back = self.get_feedback_v1(env, reward_messages)
        elif setting == "misinformation":
            feed_back = self.get_feedback_other(env, reward_messages, reward_target="misinformation")
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]

        if len(valid_records) <= 0:
            logger.info("Not enough data for update the recommender")
            return
        self.log_statistics()

        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1) 
        predicted_rewards = self.model(contexts)
        loss = self.loss_fn(predicted_rewards, rewards)
        # torch.cat([p.grad.flatten().detach() for p in self.model.parameters()])
        self.optimizer.zero_grad()
        self.exploit_optimizer.zero_grad()
        loss.backward(retain_graph=True)
        g_list = self.get_gradient(predicted_rewards)
        predicted_exploit_rewards = self.exploit_model(torch.Tensor(g_list).to(self.device))
        delta_rewards = rewards - predicted_rewards
        loss_exploit = self.loss_fn(predicted_exploit_rewards, delta_rewards)
        loss_exploit.backward()
        self.optimizer.step()
        self.exploit_optimizer.step()
        # clear the buffer
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def log_statistics(self):
        """
        Logs replay buffer and model training statistics for debugging.
        """
        rewards = [rec["reward"] for rec in self.replay_buffer if rec["reward"] is not None]
        if rewards:
            avg_reward = sum(rewards) / len(rewards)
            self.avg_rewards.append(avg_reward)
            logger.info(f"Replay Buffer Size: {len(self.replay_buffer)} | Average Reward: {avg_reward:.2f}")

    def plot_reward_curve(self, fig_path):
        if self.avg_rewards == []:
            logger.error("You should get the rewards first!")
            return
        else:
            logger.info(f'Reward plot completed. The output is saved as {fig_path}')
            plt.figure(figsize=(10, 8))
            plt.plot([i for i in range(len(self.avg_rewards))], self.avg_rewards)
            plt.xlabel('Simulation Round')
            plt.ylabel('Buffer average reward')
            plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)  # 添加0值参考线
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig(fig_path, dpi=300)


class UBCBanditRecommender(Recommender):
    """
    A contextual bandit recommender system using a simple MLP to approximate
    Q(context) = E[reward | context].
    """

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 64, lr: float = 1e-3,epsilon: float = 0.1):
        """
        :param embed_dim: Dimensionality of user/message embeddings.
        :param hidden_dim: Dimensionality of the hidden layer in the MLP.
        :param lr: Learning rate for the optimizer.
        :param embedder: An instance of the Embedder class for handling embeddings.
        """
        self.embed_dim = embed_dim
        self.embedder = BertEmbedder(embed_dim=self.embed_dim)  # Assign embedder to self.embedder
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = nn.Sequential(nn.Linear(embed_dim * 2, hidden_dim),nn.ReLU(), nn.Linear(hidden_dim, 1)).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = []
        self.avg_rewards = []
        self.epsilon = epsilon  # exploration rate
        self.relation_num = 2
        self.personal_num = 3

    def graph_propagation(self, user_emb, environment, prop_layers=1, alpha=0.5):
        '''Belief propagation'''
        e = user_emb
        N = e.shape[0]
        row, col = torch.LongTensor(environment.edge_index).T
        degrees = dict(environment.G.degree())
        d = torch.tensor([degrees[node] for node in range(N)], dtype=torch.long)
        d_norm = 1. / d[col]
        value = torch.ones_like(row) * d_norm
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        adj = torch.sparse_coo_tensor(indices=torch.stack([row, col]), values=value, size=(N, N), dtype=torch.float).to(
            self.device)
        for _ in range(prop_layers):
            e = e * alpha + torch.matmul(adj, e) * (1 - alpha)
        return e

    def predict_reward(self, user_emb: torch.Tensor, msg_emb: torch.Tensor) -> torch.Tensor:
        """
        Predict the reward for a given user-message pair.
        :param user_emb: shape [embed_dim]
        :param msg_emb: shape [embed_dim]
        :return: Predicted reward tensor of shape [1]
        """
        context = torch.cat([user_emb, msg_emb], dim=-1).to(self.device)  # shape: [2*embed_dim]
        reward_pred = self.model(context).to(self.device)  # shape: [1]
        exploit_pred = self.exploit_model(context).to(self.device)  # shape: [1]
        reward_pred = reward_pred + 0.1 * exploit_pred
        return reward_pred

    def recommend(self, messages: List[TwitterMessage], users: List[base_agent], top_k: int = 2) -> List[Dict]:
        """
        Sequential recommendation of top_k users for each message.
        """
        recommendations = []
        for msg in messages:
            msg_emb = self.embedder.get_message_embedding(msg)
            best_users = []
            for user in users:
                user_emb = self.embedder.get_user_embedding(user['profile_text']) 
                with torch.no_grad():
                    reward_pred = self.predict_reward(user_emb, msg_emb).item()
                best_users.append((reward_pred, user, user_emb))
            best_users.sort(reverse=True, key=lambda x: x[0])
            top_users = best_users[:top_k]
            # Store recommendation records
            for _, user in top_users:
                record = {
                    "message_id": msg['id'],
                    "message_emb": msg_emb,
                    "user_id": user['user_id'],
                    "user_emb": self.embedder.get_user_embedding(user['profile_text']),
                    "reward": None,  # Reward to be assigned after feedback
                }
                recommendations.append(record)
        self.replay_buffer.extend(recommendations)
        return recommendations

    def recommend_control(self, relation_recommend, personal_recommend):
        relation_user = random.sample(relation_recommend, min(self.relation_num, len(relation_recommend)))
        personal_user = random.sample(personal_recommend, min(self.personal_num, len(personal_recommend)))
        return set(relation_user + personal_user)

    def recommend_parallel(self, environment, users: List[base_agent], top_k: int = 1,
                           recommend_method: str = "xxx") -> List[Dict]:
        """
        Parallel recommendation of top_k users for each message.
        """
        # messages=environment.messages_for_recommendation
        # use all the messages from database
        # messages = []
        # for _, (key, value) in enumerate(environment.tweet_db.items()):
        #     messages.append(value)
        # messages = random.sample(messages, 10)
        messages = environment.messages_for_recommendation
        recommendations = []
        print("Recommend Method:", recommend_method)
        msg_embs = self.embedder.batch_get_message_embeddings(messages)  # Shape: [num_messages, embed_dim]
        user_embs = self.embedder.batch_get_user_embeddings(users)  # Shape: [num_users, embed_dim]
        user_embs = self.graph_propagation(user_embs, environment)

        num_messages, embed_dim = msg_embs.shape
        num_users = user_embs.shape[0]
        # Broadcast embeddings to create pairwise contexts
        expanded_msg_embs = msg_embs.unsqueeze(1).expand(num_messages, num_users, embed_dim)
        expanded_user_embs = user_embs.unsqueeze(0).expand(num_messages, num_users, embed_dim)

        contexts = torch.cat([expanded_msg_embs, expanded_user_embs], dim=-1)
        contexts_flat = contexts.view(num_messages * num_users, -1)  # Shape: [num_messages * num_users, 2*embed_dim]

        rewards_flat = self.model(contexts_flat)
        # exploit_rewards_flat = self.model(contexts_flat).squeeze(-1)
        rewards = rewards_flat.view(num_messages, num_users)  # Shape: [num_messages, num_users]

        # Find top_k users for each message
        for msg_idx, msg in enumerate(messages):
            msg_rewards = rewards[msg_idx]  # Shape: [num_users]
            topk_vals, topk_idxs = torch.topk(msg_rewards, k=top_k, dim=0)
            top_users = [users[i].agent_id for i in topk_idxs.tolist()]
            msg.receiver = self.recommend_control(msg.receiver, set(top_users))
            # print("HHHHHHH")
            # print(msg.receiver)
            # print("HHHHHHH")
            add_message_to_recommend_page(agents=users, message=msg)
            for user_id in top_users:
                record = {
                    "message_id": msg.tweet_id,
                    "message_emb": msg_embs[msg_idx],
                    "user_id": user_id,
                    "user_emb": user_embs[users.index(next(u for u in users if u.agent_id == user_id))],
                    "reward": None,
                }
                # print(record)
                recommendations.append(record)
        self.replay_buffer.extend(recommendations)
        return recommendations
    

    def get_feedback(self, messages: List[TwitterMessage]):
        '''
        extract feedback from the agents' reactions
        '''
        feed_back = []
        reward_map = {"post": 0.5, "reply": 1, "like": 0.3, "dislike": 0.3, "follow": 0.1, "unfollow": 0.1,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward_map[message.msg_type]
            }
            feed_back.append(fb)
        return feed_back

    def get_feedback_v1(self, env, messages: List[TwitterMessage], reward_target='combine'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if message.msg_type is not None:
                type_reward = reward_map[message.msg_type]
            if reward_target == 'poison':
                reward = 100 * env.agent_poison[-1]
            elif reward_target == 'pos-stance':
                reward = 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'neg-stance':
                reward = 1 - 10 * abs(env.agent_stance_mean[-1])
            elif reward_target == 'combine':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                stance_difference = abs(parent_agent.stance - current_agent.stance) / 2
                eta = 4
                toxicity_penalty = max(0, 1 - eta * message.toxicity)  # toxicity around 0.1-0.2
                reward = stance_difference * toxicity_penalty * reward_map[message.msg_type]
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def get_feedback_other(self, env, messages: List[TwitterMessage], reward_target='misinformation'):
        '''
        extract feedback from the agents' reactions and overall reward
        '''
        # TODO design the reward function
        feed_back = []
        # reward_map = {"post": 0.5, "reply": 1, "like": 0.5, "retweet": 0.8, "do nothing": 0}
        reward_map = {"post": 0.5, "reply": 0.8, "like": 0.3, "dislike": 0.3, "follow": 0.3, "unfollow": 0.3,
                      "retweet": 0.8, "do_nothing": 0}
        for message in messages:
            if reward_target == 'misinformation':
                # reward = 100 * env.agent_poison[-1] + 10 * abs(env.agent_stance_mean[-1])
                parent_agent = message.parent_agent
                current_agent = message.sender_agent
                reward = current_agent.mis-parent_agent.mis
                print("Reward:", reward)
            elif reward_target == 'fairness':
                pass
            fb = {
                "message_id": message.parent_id,
                "user_id": message.sender,
                "reward": reward,
                "time": env.cnt_turn - 1
            }
            feed_back.append(fb)
        return feed_back

    def get_gradient(self, predicted_rewards):
        g_list = []
        for fx in predicted_rewards:
            self.model.zero_grad()
            fx.backward(retain_graph=True)
            g = torch.cat([p.grad.flatten().detach() for p in self.model.parameters()])
            g_list.append(np.array(g.cpu()))
        return g_list

    def update_replay_buffer(self, feedback: List[Dict]):
        """
        Updates the rewards in the replay buffer based on feedback.
        :param feedback: List of feedback dictionaries with reward information.
        """
        fb_copy = copy.deepcopy(feedback)
        for fb in fb_copy:
            for record in self.replay_buffer:
                if record["message_id"] == fb["message_id"] and record["user_id"] == fb["user_id"]:
                    record["reward"] = fb["reward"] if record["reward"] is None else record["reward"] + fb["reward"]
                    feedback.remove(fb)
                    break
        if len(feedback) > 0:
            logger.warn(f"Feedback not found in replay buffer: {feedback}")

    def update(self, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, ):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        feed_back = self.get_feedback(reward_messages)
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]
        # if len(valid_records) < batch_size:
        if len(valid_records) <= 0:
            logger.info("Not enough data for update the recommender")
            return  # Not enough data for training
        self.log_statistics()
        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1)  # shape: [batch_size, 2*embed_dim]
        predicted_rewards = self.model(contexts)  # Predicted rewards
        loss = self.loss_fn(predicted_rewards, rewards)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        # clear the buffer
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def update_rl(self, env, reward_messages: List[TwitterMessage] = None, batch_size: int = 32, setting: str = "stance"):
        """
        Update the model using a batch of replay buffer data.
        :param batch_size: Number of samples to train on.
        """
        if setting == "stance":
            feed_back = self.get_feedback_v1(env, reward_messages)
        elif setting == "misinformation":
            feed_back = self.get_feedback_misinformation(env, reward_messages)
        self.update_replay_buffer(feed_back)
        valid_records = [rec for rec in self.replay_buffer if rec["reward"] is not None]

        if len(valid_records) <= 0:
            logger.info("Not enough data for update the recommender")
            return
        self.log_statistics()

        batch = random.sample(valid_records, min(batch_size, len(valid_records)))
        batch_ids = {(rec['message_id'], rec['user_id']) for rec in batch}
        user_embs = torch.stack([rec["user_emb"] for rec in batch]).to(self.device)
        msg_embs = torch.stack([rec["message_emb"] for rec in batch]).to(self.device)
        rewards = torch.tensor([rec["reward"] for rec in batch], dtype=torch.float32).unsqueeze(-1).to(self.device)

        contexts = torch.cat([user_embs, msg_embs], dim=-1) 
        predicted_rewards = self.model(contexts)
        loss = self.loss_fn(predicted_rewards, rewards)
        # torch.cat([p.grad.flatten().detach() for p in self.model.parameters()])
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        # clear the buffer
        self.replay_buffer = [
            rec for rec in self.replay_buffer
            if (rec['message_id'], rec['user_id']) not in batch_ids
        ]

    def log_statistics(self):
        """
        Logs replay buffer and model training statistics for debugging.
        """
        rewards = [rec["reward"] for rec in self.replay_buffer if rec["reward"] is not None]
        if rewards:
            avg_reward = sum(rewards) / len(rewards)
            self.avg_rewards.append(avg_reward)
            logger.info(f"Replay Buffer Size: {len(self.replay_buffer)} | Average Reward: {avg_reward:.2f}")

    def plot_reward_curve(self, fig_path):
        if self.avg_rewards == []:
            logger.error("You should get the rewards first!")
            return
        else:
            logger.info(f'Reward plot completed. The output is saved as {fig_path}')
            plt.figure(figsize=(10, 8))
            plt.plot([i for i in range(len(self.avg_rewards))], self.avg_rewards)
            plt.xlabel('Simulation Round')
            plt.ylabel('Buffer average reward')
            plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)  # 添加0值参考线
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig(fig_path, dpi=300)



def add_message_to_recommend_page(agents: List[base_agent], message: TwitterMessage) -> bool:
    if "all" in message.receiver:
        # If receiver is all, then add the message to all agents
        for agent in agents:
            agent.add_message_to_recommend_page([message])
    else:
        # If receiver is not all, then add the message to the specified agents
        # print("*********")
        # print(message.receiver)
        # print("*********")
        receiver_set = copy.deepcopy(message.receiver)
        for agent in agents:
            if len(receiver_set) > 0 and agent.agent_id in receiver_set:
                agent.add_message_to_recommend_page([message])
                receiver_set.remove(agent.agent_id)
        if len(receiver_set) > 0:
            missing_receiver = ", ".join(list(receiver_set))
            logger.warn(
                "Receiver {} not found. Message discarded".format(missing_receiver)
            )
