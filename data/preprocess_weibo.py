import os
import json
import numpy as np
import random
import torch
from datetime import datetime

# Use relative path based on current file location
_current_dir = os.path.dirname(os.path.abspath(__file__))
_default_weibo_path = os.path.join(_current_dir, "data", "dataset", "weibo")

seed_num = 46
# 设置随机种子与设备
random.seed(seed_num)
np.random.seed(seed_num)
torch.manual_seed(seed_num)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = "1"
from transformers import AutoTokenizer, AutoModelForCausalLM

import pandas as pd

import asyncio
import aiohttp
import re
# Default to data/dataset/weibo if file not provided
_default_test_file = os.path.join(_default_weibo_path, "test", "4264473811.json")
file_path = os.environ.get("WEIBO_TEST_FILE", _default_test_file)
with open(file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
tweets=data

# parser.add_argument("--comment_n", type=int, default=300)
# parser.add_argument("--batch_size", type=int, default=16)
# parser.add_argument("--simulation_start", type=int, default=100)
# parser.add_argument("--alg", type=str, default='mf')
# parser.add_argument("--model", type=str, default='1.5B') # "DeepSeek-R1-Distill-Qwen-32B"
# parser.add_argument("--task", type=str, default='')
# parser.add_argument("--file_name", type=str, default='retirement')
comment_n = 300
batch_size = 16
simulation_start = 100
alg = 'mf'
model_type = '1.5B'
generate_true = True
task = ''
# file_results = run_simulation(data, comment_n,tokenizer, a_model,mf_model, batch_size=batch_size, alg=alg,model_type=model_type, generate_true=generate_true, simulation_start=simulation_start)
topic = tweets[0]['text']  # 讨论主题
sorted_tweets = sorted(tweets[1:], key=lambda x: x.get('t', 0))  # 排除第一个主题 tweet

comment_n = min(len(sorted_tweets), comment_n)
sampled_indices = list(range(comment_n))  # 选取前 comment_n 个索引
print(f"agent num:{len(sorted_tweets)}")
agents = [
    {
        'uid': sorted_tweets[idx]['uid'],
        'text': sorted_tweets[idx]['text'] if sorted_tweets[idx]['text'] else "转发微博" + sorted_tweets[idx]['original_text'],
        'user_description': sorted_tweets[idx].get('user_description', "未知"),
        'friends_count': sorted_tweets[idx].get('friends_count', 0),
        'followers_count': sorted_tweets[idx].get('followers_count', 0),
        'hot_count': sorted_tweets[idx].get('reposts_count', 0)
                        + sorted_tweets[idx].get('attitudes_count', 0)
                        + sorted_tweets[idx].get('comments_count', 0),
        'fans_count': sorted_tweets[idx].get('followers_count', 0)
                        + sorted_tweets[idx].get('bi_followers_count', 0),
        'original_index': idx  # 在排序中的索引
    } for idx in sampled_indices
]

results = []

total_steps = (len(agents) + batch_size - 1) // batch_size  # 计算总步数
mean_field = ['']
mf_loss = torch.tensor([0.], device=device)

# API configuration - use environment variables
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "sk-XXX")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_LOCAL_URL = os.environ.get("DEEPSEEK_LOCAL_URL", "http://localhost:10086/v1")

if "gpt" in model_type:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
elif "ds" in model_type:
    from openai import OpenAI
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
elif "DeepSeek" in model_type:
    from openai import OpenAI
    client = OpenAI(
        api_key="EMPTY",
        base_url=DEEPSEEK_LOCAL_URL,
    )
else:
    client = None
    
for step in range(total_steps):
    # 确定当前批次的代理
    start_idx = step * batch_size
    end_idx = min(start_idx + batch_size, len(agents))
    batch_agents_list = agents[start_idx:end_idx]
    batch_agents = pd.DataFrame(batch_agents_list)
    
    latest_hot_comment_texts = ['暂无最新热门评论'] * batch_size
    # 批量计算最新热门评论（若包含 hot 逻辑）
    if 'hot' in alg:
        relevant_results = results[max(len(results) - 30, 0):]
        top_hot_comments = sorted(
            relevant_results,
            key=lambda x: x.get('fans_count', 0),
            reverse=True
        )[:5]

        if top_hot_comments:
            all_hot_comment = "当前最热门的评论如下："
            is_before_simulation = start_idx < simulation_start
            if is_before_simulation:
                label = 'real_comment'
            else:
                label = 'generated_comment'
            for i, comment in enumerate(top_hot_comments):
                all_hot_comment += f"第{i+1}位网友评论：{comment[label]}。\n"
            latest_hot_comment_texts = [all_hot_comment] * batch_size
        else:
            latest_hot_comment_texts = ['暂无最新热门评论'] * batch_size
    elif 'pre' in alg:
        relevant_results = results[max(len(results) - 5, 0):]
        if relevant_results:
            all_hot_comment = "最新的网友评论如下："
            is_before_simulation = start_idx < simulation_start
            if is_before_simulation:
                label = 'real_comment'
            else:
                label = 'generated_comment'
            for i, comment in enumerate(relevant_results):
                all_hot_comment += f"第{i+1}位网友评论：{comment[label]}。\n"
            latest_hot_comment_texts = [all_hot_comment] * batch_size
        else:
            latest_hot_comment_texts = ['暂无最新热门评论'] * batch_size

    # 批量构建状态
    print(batch_agents_list)
    batch_states = [build_state(agent) for agent in batch_agents_list]

    related_cases_infos = [""] * batch_size

    
    print(f"Batch {step+1} mean field: {mean_field}")
    
    batch_prompts = [
        build_prompt(state, topic, latest_hot_comment_text, mean_field, related_cases_info, alg=alg, model_type=model_type)
        for state, latest_hot_comment_text, related_cases_info in zip(
            batch_states, latest_hot_comment_texts, related_cases_infos
        )
    ]

    batch_prompts_wo_mf = [
        build_prompt(state, topic, [''] * batch_size, "", related_cases_info, alg=alg, model_type=model_type)
        for state, latest_hot_comment_text, related_cases_info in zip(
            batch_states, latest_hot_comment_texts, related_cases_infos
        )
    ]
    
    # 批量生成评论
    
    batch_true_actions = list(batch_agents['text'])

    # generated_comments = ["转发微博" if item == "" else item for item in batch_true_actions]
    generated_comments = batch_true_actions
    if generate_true:
        is_before_simulations = start_idx + batch_size < simulation_start
        if not is_before_simulations:
            print("========= simulation ========")
            if "gpt" in model_type:
                try:
                    for i, prompt in enumerate(batch_prompts):
                        response = client.chat.completions.create(
                            model=a_model,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0.8,  # 与 model.generate 保持一致
                            max_tokens=50,  # max_new_tokens 对应 max_tokens
                            top_p=0.85,  # 与 top_p 保持一致
                        )

                        generated_comments[i] = response.choices[0].message.content.split('\n')[0]
                    print(f"Batch {step + 1} generated_comment: {generated_comments}")
                except Exception as e:
                    print(f"调用OpenAI API出错: {e}")
                    for i in range(batch_size):
                        generated_comments[i] = "（OpenAI API 调用失败）"
            if "DeepSeek" in model_type:  # local
                try:
                    generated_comments = asyncio.run(
                        async_generate_with_vllm(
                            batch_prompts=batch_prompts,
                            model_name=a_model,
                            temperature=0.8,
                            top_p=0.85,
                            max_tokens=500
                        )
                    )
                    # print(f"Batch {step + 1} generated_comment: {generated_comments}")
                except Exception as e:
                    print(f"调用 vLLM 异步接口出错: {e}")
                    generated_comments = ["（OpenAI API 调用失败）"] * batch_size

            elif "ds" in model_type:   # web
                try:
                    for i, prompt in enumerate(batch_prompts):

                        response = client.chat.completions.create(
                            model="deepseek-chat",
                            messages=[
                                {"role": "system", "content": "You are a helpful assistant"},
                                {"role": "user", "content": prompt},
                            ],
                            temperature=0.8,  # 与 model.generate 保持一致
                            max_tokens=50,  # max_new_tokens 对应 max_tokens
                            top_p=0.85,  # 与 top_p 保持一致
                            stream=False,

                        )

                        generated_comments[i] = response.choices[0].message.content.split('\n')
                    print(f"Batch {step + 1} generated_comment: {generated_comments}")
                except Exception as e:
                    print(f"调用OpenAI API出错: {e}")
                    for i in range(batch_size):
                        generated_comments[i] = "（OpenAI API 调用失败）"

            
            else:
                generated_comments = generate_batch_comments(batch_prompts, tokenizer, a_model, device)

    else:
        print(f"Batch {step + 1} -- True comment = {batch_true_actions}")

    if alg == "mf_w_inter":
        # ## Intervention
        if step == 4:
            generated_comments[1] = "真的假的？"
            generated_comments[3] = "求真相"
            generated_comments[5] = "我不相信，奥运会又不是闹着玩的？"
            generated_comments[7] = "等待真相，不要传谣！请大家理智看待！！"

    elif alg == "mf_w_key":
        '''
        simulation with key notes:
        '''
        if step == 4:
            generated_comments[-1] = "真的假的？"
        if step == 5:
            generated_comments[1] = batch_true_actions[1]
            generated_comments[3] = batch_true_actions[3]

    print(f"Batch {step + 1} ---------------------------------------------")
    print('\n'.join(generated_comments))

    
    if "gpt" not in model_type and "ds" not in model_type and "DeepSeek" not in model_type:
        try:
            # 假设 calculate_log_probs 支持批量计算
            batch_log_probs = calculate_log_probs(
                model=a_model,
                tokenizer=tokenizer,
                prompts=batch_prompts,
                true_actions=batch_true_actions,
                max_length=600,
                device=device
            )

            print(f"Batch {step + 1} -- log p = {batch_log_probs}")
        except Exception as e:
            print(f"计算 log_prob 出错: {e}")
    else:
        batch_log_probs=10
        batch_log_probs_wo_mf=10


    for i, agent in enumerate(batch_agents_list):
        results.append({
            'step': step + 1,  # 当前步骤编号（批次编号）
            'agent_index': start_idx + i + 1,  # 代理的全局索引
            'topic': topic,
            'state': batch_states[i],
            'generated_comment': generated_comments[i],
            'real_comment': agent['text'],
            'log_prob': batch_log_probs,
            'mf_loss': mf_loss.item(),
            'mean_field': mean_field,
            'hot_count': agent['hot_count']
        })

    
    if "mf" in alg:
        mean_field, mf_loss = calculate_mean_field(
            topic,
            batch_states,
            generated_comments,
            mean_field,
            mf_model,
            device=device,
            alg=alg,
            model_type=model_type,
            client=client,
            # sampling_params=mf_sampling_params,
            use_real_action=False,
            tokenizer=tokenizer,
            use_vllm=use_vllm
        )
    
        