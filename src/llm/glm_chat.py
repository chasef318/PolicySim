import openai
import os
from typing import List, Union, Optional, Tuple
from dataclasses import asdict
import random
import httpx
from openai import OpenAI, AsyncOpenAI
import async_timeout
from tenacity import retry, wait_random_exponential, stop_after_attempt
import asyncio
from src.llm.llm_registry import LLMRegistry, LLM
from src.llm.format import LLMMessage
from src.logging import get_logger
from tenacity import RetryError
import time
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from src.config import (
    GLM_API_KEY, GLM_BASE_URL, GLM_MODEL,
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    LLAMA_PATH, PRETRAIN_MODEL_DIR, DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, REQUEST_TIMEOUT
)
logger = get_logger()


import tiktoken  # 用于 token 计数

async def prepare_qwen_messages(
    messages: List,
    model_name: str = "qwen1.5-state",
    max_tokens: int = 120000,
    max_context_tokens: int = 32768,
    max_messages: int = 20
) -> Tuple[List[dict], int]:
    """
    处理消息列表，自动截断并计算安全 max_tokens。

    Args:
        messages: list of dataclass，每个对象至少有 content 字段
        model_name: 模型名，用于选择编码器
        max_tokens: 用户期望生成长度
        max_context_tokens: 模型最大上下文长度
        max_messages: 最大保留消息条数

    Returns:
        formatted_messages: list[dict] 可直接传入模型
        safe_max_tokens: 调整后的 max_tokens，不超过上下文限制
    """
    enc=tiktoken.get_encoding("cl100k_base")
    messages = messages[-max_messages:]

    truncated_messages = []
    total_tokens = 0
    for msg in reversed(messages):
        msg_tokens = len(enc.encode(msg.content))
        if total_tokens + msg_tokens > max_context_tokens - 1000:  # 留安全空间
            break
        truncated_messages.insert(0, msg)
        total_tokens += msg_tokens

    formatted_messages = [asdict(m) for m in truncated_messages]
    safe_max_tokens = max_context_tokens - total_tokens
    safe_max_tokens = min(safe_max_tokens, max_tokens)
    safe_max_tokens = max(safe_max_tokens, 1)  # 避免 0
    return formatted_messages, safe_max_tokens

def convert_messages_to_prompt(messages, prompt_template=None):
    """
    将OpenAI格式的messages转换为适合Hugging Face模型的prompt
    
    Args:
        messages: OpenAI格式的消息列表，例如：
            [
                {"role": "system", "content": "你是一个助手"},
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！有什么可以帮你？"}
            ]
        prompt_template: 可选的提示模板，用于自定义格式
        
    Returns:
        转换后的字符串prompt
    """
    # 默认模板，可根据模型特点调整
    if not prompt_template:
        prompt_template = {
            "system": "System prompt：{content}\n",
            "user": "User：{content}\n",
            "assistant": "Assistant：{content}\n"
        }
    prompt_parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        
        # 根据角色选择对应的模板
        if role in prompt_template:
            prompt_parts.append(prompt_template[role].format(content=content))
        else:
            # 处理未知角色
            prompt_parts.append(f"{role}：{content}\n")
    
    # 添加生成提示，引导模型继续生成助手回应
    prompt_parts.append("Assistant：")
    return "".join(prompt_parts)


@LLMRegistry.register('GLMChat')
class GLMChat(LLM):
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    def __init__(self, model_name: str = "glm-4-flash"):
        self.model_name = model_name
        if self.model_name == "glm-4-flash":
            self.aclient = AsyncOpenAI(base_url=GLM_BASE_URL, api_key=GLM_API_KEY, http_client=httpx.AsyncClient(http2=False, timeout=30.0, trust_env=False))
        elif self.model_name == "DeepSeek-R1-Distill-Qwen-32B":
            self.aclient = AsyncOpenAI(base_url=DEEPSEEK_BASE_URL, api_key=DEEPSEEK_API_KEY, http_client=httpx.AsyncClient(http2=False, timeout=30.0, trust_env=False))
        elif self.model_name in ["Qwen2.5-7B-Instruct", "Qwen2.5-0.5B-Instruct", "Qwen2.5-3B-Instruct","Qwen2-1.5B-Instruct","Qwen2.5-32B-Instruct","Llama-3.1-8B-Instruct"]:
            # Use config PRETRAIN_MODEL_DIR for local models
            if self.model_name == "Llama-3.1-8B-Instruct":
                model_path = LLAMA_PATH
            else:
                model_path = f"{PRETRAIN_MODEL_DIR}/{self.model_name}"
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype="auto"
            )
            self.generator = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=1000
            )

    def generate_response(self, messages: List[LLMMessage], max_tokens: Optional[int] = None,
                          temperature: Optional[float] = None) -> str:
        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE

        if self.model_name == "glm-4-flash":
            client = OpenAI(base_url=GLM_BASE_URL, api_key=GLM_API_KEY, http_client=httpx.AsyncClient(http2=False, timeout=30.0, trust_env=False))
            formatted_messages = [asdict(message) for message in messages]
            response = client.chat.completions.create(
                model=self.model_name,
                messages=formatted_messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        elif self.model_name == 'DeepSeek-R1-Distill-Qwen-32B':
            client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, http_client=httpx.AsyncClient(http2=False, timeout=30.0, trust_env=False))
            formatted_messages = [asdict(message) for message in messages]
            response = client.chat.completions.create(
                model="DeepSeek-R1-Distill-Qwen-32B",
                messages=formatted_messages,
                temperature=temperature,
                top_p=0.8,
                max_tokens=max_tokens,
                extra_body={
                    "repetition_penalty": 1.05,
                },
            )
        self.collect_metrics(response)
        return response.choices[0].message.content

    @retry(wait=wait_random_exponential(max=60), stop=stop_after_attempt(5))
    async def generate_response_async(self, messages: List[LLMMessage], max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> str:
        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE

        if self.model_name in ["Qwen2.5-7B-Instruct", "Qwen2.5-0.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2-1.5B-Instruct","Qwen2.5-32B-Instruct","Llama-3.1-8B-Instruct"]:
            formatted_messages = [asdict(message) for message in messages]
            converted_prompt = convert_messages_to_prompt(formatted_messages)
            response = self.generator(converted_prompt)
            return response[0]['generated_text'][len(converted_prompt):].strip()
        elif self.model_name in ["glm-4-flash", "DeepSeek-R1-Distill-Qwen-32B"]:
            formatted_messages = [asdict(message) for message in messages]
            try:
                async with async_timeout.timeout(100):
                    response = await self.aclient.chat.completions.create(
                        model=self.model_name,
                        messages=formatted_messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    # print(response)
            except asyncio.TimeoutError:
                raise TimeoutError("Timeout")
            except Exception as e:
                print(e)
                raise
            self.collect_metrics(response)
            return response.choices[0].message.content

    def collect_metrics(self, response):
        self.total_prompt_tokens += response.usage.prompt_tokens
        self.total_completion_tokens += response.usage.completion_tokens

    def get_spend(self) -> int:
        input_cost_map = {
            "gpt-3.5-turbo": 0.0015,
            "gpt-3.5-turbo-16k": 0.003,
            "gpt-3.5-turbo-0613": 0.0015,
            "gpt-3.5-turbo-0125": 0.006,
            "gpt-3.5-turbo-16k-0613": 0.003,
            "gpt-4": 0.03,
            "gpt-4-0613": 0.03,
            "gpt-4-32k": 0.06,
            "llama-2-7b-chat-hf": 0.0,
            "vicuna-7b-v1.5": 0.0,
            "vicuna-7b-v1.3": 0.0,
            "glm-4v-flash": 0.0
        }

        output_cost_map = {
            "gpt-3.5-turbo": 0.002,
            "gpt-3.5-turbo-16k": 0.004,
            "gpt-3.5-turbo-0613": 0.002,
            "gpt-3.5-turbo-0125": 0.018,
            "gpt-3.5-turbo-16k-0613": 0.004,
            "gpt-4": 0.06,
            "gpt-4-0613": 0.06,
            "gpt-4-32k": 0.12,
            "llama-2-7b-chat-hf": 0.0,
            "vicuna-7b-v1.5": 0.0,
            "vicuna-7b-v1.3": 0.0,
            "glm-4v-flash": 0.0
        }

        model = self.model_name
        if model not in input_cost_map or model not in output_cost_map:
            raise ValueError(f"Model type {model} not supported")

        return (
                self.total_prompt_tokens * input_cost_map[model] / 1000.0
                + self.total_completion_tokens * output_cost_map[model] / 1000.0
        )
