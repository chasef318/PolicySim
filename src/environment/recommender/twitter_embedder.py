import os
from abc import ABC, abstractmethod
from typing import Optional, List

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from src.message import TwitterMessage
from src.agent import base_agent
import json

# Local model path
# LOCAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "bert-base-uncased"))

class Embedder(ABC):

    
    @abstractmethod
    def get_user_embedding(self, user_profile_text: str) -> torch.Tensor:
        """
        input:user's profile and history actions
        output: embedding (torch.Tensor)
        """
        pass

    @abstractmethod
    def get_message_embedding(self, message_content: str) -> torch.Tensor:
        """
        input:TwitterMessage content
        output:embedding (torch.Tensor)
        """
        pass
    @abstractmethod
    def batch_get_message_embeddings(self, messages: List[TwitterMessage]) -> torch.Tensor:
        """
        Returns a tensor of shape [num_messages, msg_embed_dim].
        """
        pass
    @abstractmethod
    def batch_get_user_embeddings(self, users: List[base_agent]) -> torch.Tensor:
        """
        Returns a tensor of shape [num_users, user_embed_dim].
        """
        pass

def textualize_user(agent: base_agent)-> str:
    '''
    return the textualized user profile and history actions
    '''
    user_desc = (
        f"User id in the network is {agent.agent_id}\n"
        f"User description:{agent.generated_profile}:\n"
    )
    #user_desc += f"Your past actions in the network(your posts/retweets/replies/likes) action history:{json.dumps(agent.history.to_string())}\n"
    return user_desc



class BertEmbedder(Embedder):

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        embed_dim: Optional[int] = None
    ):
        """
        :param model_name: pretrained model name, e.g. 'bert-base-uncased'
        :param device:  'cpu' or 'cuda'
        :param embed_dim: If not None, add a linear layer to reduce the embedding dimension to embed_dim
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # BERT defult output dim: 768
        self.bert_output_dim = self.model.config.hidden_size
        
        # If embed_dim
        self.embed_dim = embed_dim
        if embed_dim is not None and embed_dim != self.bert_output_dim:
            self.proj = nn.Linear(self.bert_output_dim, embed_dim).to(self.device)
        else:
            self.proj = None

    def _compute_embedding(self, text: str) -> torch.Tensor:
        """
        choose pooler_output、[CLS] token or mean pooling as the sentence embedding
        take pooler_output 
        """
        # in case the text is too short or empty
        if not text.strip():
            text = "[UNK]"
        
        inputs = self.tokenizer(
            text, 
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding="max_length"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # outputs.last_hidden_state: [batch_size, seq_len, hidden_size]
            # outputs.pooler_output: [batch_size, hidden_size]
            pooled_output = outputs.pooler_output  # shape: [1, 768]

        if self.proj is not None:
            embedding = self.proj(pooled_output)  # [1, embed_dim]
        else:
            embedding = pooled_output  # [1, 768]

        # return the 1D tensor
        embedding = embedding.squeeze(0).to(self.device)  # [embed_dim] or [768]
        return embedding

    def get_user_embedding(self, user:base_agent) -> torch.Tensor:
        return self._compute_embedding(textualize_user(user))

    def get_message_embedding(self, message: TwitterMessage) -> torch.Tensor:
        return self._compute_embedding(message.to_string())
    
    def batch_get_user_embeddings(self, users: List[base_agent]) -> torch.Tensor:
        """
        Returns a tensor of shape [num_users, user_embed_dim],
        possibly user_embed_dim = embed_dim (+ 1 if stance is appended).
        """
        user_embs = []
        for user in users:
            # get_user_embedding returns shape [embed_dim]
            emb = self.get_user_embedding(user).unsqueeze(0).to(self.device)
            user_embs.append(emb)
        return torch.cat(user_embs, dim=0)  # shape: [num_users, embed_dim]

    def batch_get_message_embeddings(self, messages: List[TwitterMessage]) -> torch.Tensor:
        """
        Returns a tensor of shape [num_messages, msg_embed_dim].
        """
        msg_embs = []
        for msg in messages:
            emb = self.get_message_embedding(msg).unsqueeze(0).to(self.device)
            msg_embs.append(emb)
        return torch.cat(msg_embs, dim=0).to(self.device)  # shape: [num_messages, embed_dim]