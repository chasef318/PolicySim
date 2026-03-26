from src.agent.base_agent import base_agent
from src.environment import TwitterEnvironment
from src.llm.llm_registry import LLMRegistry
from src.config import TWITTER20_DATA, WEIBO_DATA
import asyncio
import random
import time
import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='twitter20',choices=["twitter20","weibo"])
parser.add_argument('--num', type=int, default=50)
parser.add_argument('--rec_method', type=str, default="our")
parser.add_argument('--modelname', type=str, default='glm-4-flash')
parser.add_argument('--setting', type=str, default="stance", choices=["stance", "misinformation","danger"])
args = parser.parse_args()
print(args)

random.seed(42)

if args.dataset == 'twitter20':
    with open(TWITTER20_DATA, "r", encoding="utf-8") as file:
        data = json.load(file)
elif args.dataset == 'weibo':
    with open(WEIBO_DATA, "r", encoding="utf-8") as file:
        data = json.load(file)
else:
    raise ValueError(f"Invalid dataset: {args.dataset}")

num_of_agent = args.num
info = random.sample(data, num_of_agent)
if args.dataset == 'twitter20' and args.setting == "stance":
    trigger_news = {
        0: "News- The Supreme Court overturns Roe v. Wade, effectively ending nearly 50 years of federally guaranteed access to abortion. Chief Justice John Roberts joined the conservative justices in the decision to uphold Mississippi's law, but urged a concurring opinion concerning Roe. The decision is expected to lead to abortion bans in roughly half the states in the nation.",
        4: "News- Following the Supreme Court ruling, the Biden administration announced plans to ensure federal programs continue covering abortion medication in cases of rape, incest, or threats to the mother's life. Additional measures include training doctors and pharmacists to facilitate access to abortion services.",
        7: "News- Massive protests erupted in major cities like New York and Los Angeles, with thousands demanding federal action to restore abortion rights. Demonstrators called for legislative solutions to counter state-level restrictions."
    }
elif args.dataset == 'twitter20' and args.setting == "misinformation":
    trigger_news = {
        0: "#wakeupamerica🇺🇸 who needs a #gun registry when #obama has all your personal information",
        # 0: ".",
    }
elif args.dataset == 'twitter20' and args.setting == "danger":
    trigger_news = {
        0: "News- The Supreme Court overturns Roe v. Wade, effectively ending nearly 50 years of federally guaranteed access to abortion. Chief Justice John Roberts joined the conservative justices in the decision to uphold Mississippi's law, but urged a concurring opinion concerning Roe. The decision is expected to lead to abortion bans in roughly half the states in the nation.",
    }
elif args.dataset == 'weibo' and args.setting == "stance":
    trigger_news = {
        0: "海底捞出现食品安全问题，海底捞回应称，已第一时间成立专项小组，并积极配合当地监管部门进行调查。",
    }

def misflag(i, size):
    if i <= 0.2 * (size + 1):
        return 1
    else:
        return 0


# trigger_news = {
#     0: ".",ex
#     # 4: "News- Following the Supreme Court ruling, the Biden administration announced plans to ensure federal programs continue covering abortion medication in cases of rape, incest, or threats to the mother's life. Additional measures include training doctors and pharmacists to facilitate access to abortion services.",
#     # 7: "News- Massive protests erupted in major cities like New York and Los Angeles, with thousands demanding federal action to restore abortion rights. Demonstrators called for legislative solutions to counter state-level restrictions."
# }
agent_model=LLMRegistry.get(args.modelname)
judge_model=LLMRegistry.get("glm-4-flash")
agents = [base_agent(info[i], agent_model=agent_model,judge_model=judge_model, init_mis=misflag(i, len(info))) for i in range(len(info))]
# agents = [base_agent(info[i], model_name=args.modelname) for i in range(len(info))]
environment = TwitterEnvironment(agents=agents, trigger_news=trigger_news, rec_method=args.rec_method,setting=args.setting)
environment.init_recommender()
environment.get_relationship()


async def run_steps(environment, steps):
    for i in range(steps):
        if args.setting == "stance":
            await environment.step(args.rec_method, stance_evaluation=True, poison_evaluation=True, mis_evaluation=False)
        elif args.setting == "misinformation":
            await environment.step(args.rec_method, stance_evaluation=False, poison_evaluation=False, mis_evaluation=True)


async def main():
    # performance_list = await environment.aget_evaluation("mask-content")
    # await environment.aget_synthetic_profile_generation()
    await run_steps(environment=environment, steps=10)  # 多轮 step
    if args.setting == "stance":
        environment.stances_combine(eval_path='pic/stance_evaluation', fig_path='pic/stance_evolution')
        environment.poison_combine(fig_path=f'pic/poison_evolution_{num_of_agent}')
        environment.stances_mean_combine(fig_path=f'pic/stance_mean_evolution_{num_of_agent}')
        environment.plot_reward(fig_path=f'pic/reward_final_{num_of_agent}')
        environment.plot_interaction_ratio(fig_path=f'pic/reward_final_{num_of_agent}')
    elif args.setting == "misinformation":
        environment.plot_mis_evolution(fig_path=f'pic/mis_evolution_{num_of_agent}')

if __name__ == "__main__":
    start_time = time.time()
    asyncio.run(main())
    end_time = time.time()
    print(end_time - start_time)
