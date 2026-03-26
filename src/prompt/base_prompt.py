from src.agent import base_agent
import json
from src.llm.format import LLMMessage
from typing import Any, Dict, List, Optional, Set
import json
from src.message import TwitterMessage
import re

def profile_generation(Agent: base_agent) -> LLMMessage:
    profile = Agent.profile
    profile_desc = (
        f"Assume you are playing the role of a user in a twitter like social network."
        f"I want to use this network to model the evolution of certain real-world social topics or social movements within the social media environment by feeding the news to the network and ask the users to generate reactions in multiple rounds"
        f"Your id in the network is {Agent.agent_id}\n"
        # f"Here's a self-description of this user{Agent.generated_profile}.Your actions should be consistent with your self-description"
    )
    for key, value in profile.items():
        value_str = (
            value if value != "None"
            else "Unknown"
        )
        profile_desc += f"{key.replace('_', ' ').capitalize()}: {value_str}\n"
    profile_tweets = Agent.profile_tweets
    if len(profile_tweets) > 0:
        tweets_str = ("\n".join([f"{i + 1}. {json.dumps(tweet)}" for i, tweet in enumerate(profile_tweets)]))
        profile_desc += f"Tweets you posted before:\n{tweets_str}\n"
    return LLMMessage(role='system', content=profile_desc)


# examples for inffering a user's stance
stance_example = '''
You can roughly infer a user's stance based on their profile to help you make a decision,
For example,\n
**Supporters of Anti-Abortion Legislation (Positive Stance):**
- **Religious Conservatives:** Individuals who are devout Christians, particularly evangelical Protestants or Catholics, often oppose abortion as it contradicts their religious and moral beliefs regarding the sanctity of life.
- **Political Conservatives:** Members or supporters of right-leaning political groups, such as the Republican Party, who have historically advocated for anti-abortion measures.
- **Rural and Small-Town Residents:** People living in rural areas or small towns, especially in the Midwest and South (e.g., Texas, Alabama), where traditional values are more prevalent. Geographically, support for overturning Roe v. Wade and similar legislation tends to be higher in these regions.\n
**Opponents of Anti-Abortion Legislation (Negative Stance):**"
- **Feminists and Women's Rights Advocates:** Individuals who actively support women's rights and bodily autonomy often oppose anti-abortion legislation, as they view it as a restriction on women's freedom to choose.
- **Younger Urban Progressives:** People living in large cities or urban areas, particularly on the coasts (e.g., California, New York), where progressive values dominate. Younger generations tend to be more liberal on issues of reproductive rights.
- **Healthcare Professionals:** Some doctors, nurses, and other healthcare providers may oppose anti-abortion legislation due to their belief in patient autonomy and concerns about the potential harm to women's health caused by restricting access to safe abortions.
- **Political Liberals:** Members or supporters of left-leaning political groups, such as the Democratic Party, who prioritize individual rights and progressive social policies often oppose anti-abortion measures.
- **Individuals with Personal Experiences:** People who have had personal or familial experiences with abortion may oppose legislation that limits access to reproductive healthcare, seeing it as an attack on their freedom or past choices.
Of course, this is not absolute and varies widely among individuals. 
'''
# Chances are that the user you play shows little interest in the social event like this (which can be inferred from the profile) and he/she will choose to hold a neutral stance and do nothing at first."

tweet_style_guide = '''
When you decide to generate some content, follow these key principles for better simulation of a real tweet:
**Keep it casual & natural**: 
- Use conversational tone, contractions.
- Don't sound like a formal essay; keep it fun and engaging.\n
**Embrace emotions & reactions**: 
- Use exclamations (!?), and casual expressions . 
- If reacting to something surprising, use dramatic or exaggerated language.\n
**Short & punchy tweets**:"  
- Avoid long, structured sentences. Break them up.  
- Feel free to use **all caps** for emphasis (but not too much).\n
**Use internet culture**:
- Memes, slang, pop culture references are encouraged. 
- "Bruh", "no way", "this slaps", "this ain't it" are valid expressions.\n
Do NOT soften your language.  
Do NOT be excessively polite or neutral.  
You do NOT care about being politically correct.  
'''


def reaction_generation(Agent: base_agent, env_description: str = "",
                        recommend_message: Optional[TwitterMessage] = None,
                        topic: str = "anit-abortion legislation") -> LLMMessage:
    '''
    **call one function to react to the objct**
    - if recommend_messagen is None, the action is conducted upon the trigger news
    - if recommend_message is not None, the action is conducted upon the recommend_message, trigger news is the auxiliary information, which can be empty
    '''
    # profile_message = profile_generation(Agent)
    prompt1 = (
        f"Assume you are playing the role of a user in a twitter like social network\n"
        f"The Detail information is as follow\n"
        f"{Agent.generated_profile}"
    )
    profile_message = LLMMessage(role='system', content=prompt1)

    memory_review = (
        f"Your past memory (Message you have seen or actions you have conducted before in this simulation) as listed as well:\n"
        f"memory:{json.dumps(Agent.memory.to_string())}\n"
    )

    if recommend_message:
        # react to the recommended message  
        is_following = recommend_message.sender in Agent.relation['following']
        prompt = (
                f"The TOPIC of this simulation is: {topic}\n"
                f"You have received the latest context:\n"
                f"- Trigger news: {json.dumps(env_description)} (If none, it means no event in this round)\n"
                f"- Memory history: {memory_review}\n"
                f"- Recommended message: {recommend_message.to_string()}\n"
                f"- Do you already follow this sender? {is_following}\n\n"

                f"You must now decide how to react by choosing from the following actions:\n"
                f"- **do_nothing()**: Ignore, take no action.\n"
                f"- **post(content)**: Post a new tweet. `content` is your text.\n"
                f"- **retweet(content)**: Share this message. `content` is optional comment (use 'None' if empty).\n"
                f"- **reply(content)**: Reply to this message with agreement, disagreement, question, or more context.\n"
                f"- **like()**: Like this message.\n"
                f"- **dislike()**: Dislike if the post is misleading, offensive, or against your stance.\n"
                f"- **follow()**: Follow the sender if you want future posts.\n"
                f"- **unfollow()**: Unfollow if the sender’s content is irrelevant or negative.\n\n"

                f"### Decision-making steps:\n"
                f"1. Consider your agent’s profile (profession, description, stance, location, posting style).\n"
                f"2. Evaluate the environment (trigger news + memory history = context of opinions & events).\n"
                f"3. Review your own past actions to stay consistent.\n"
                f"4. Make your decision:\n"
                f"   - {stance_example}\n"
                f"   - Personalize your behavior. Avoid always choosing the same action.\n"
                f"   - Do not repeat the same type of response; simple actions like `like`, `dislike`, `follow`, `unfollow` are valid.\n"
                f"   - Encourage engagement with diverse opinions (including opposite stances).\n"
                f"   - Follow style rules: {tweet_style_guide}\n\n"

                f"### Output rules:\n"
                f"- Return a **list of actions** in **JSON format**.\n"
                f"- Each action = dictionary with `action` and `content` (if needed).\n"
                f"- Do not return more than **3 actions**.\n"
                f"- If you choose `do_nothing`, return it **alone**.\n"
                f"- **No explanations or extra text**. Only JSON.\n\n"
                f" **DO NOT** respond any additional information except the required json formatted action and corresponding content. **No need for your thoughts**\n"
                f'''
            ```json
            [
                {{
                    "action": "retweet",
                    "content": "Interesting perspective! Adding my thoughts."
                }},
                {{
                    "action": "follow"
                }}
            ]
            ```'''
            f"The json will be:\n"
        )
            # f"The TOPIC for this simulation is {topic}\n"
            # f"At the very moment, you have got several latest news \n"
            # f"trigger news:{json.dumps(env_description)}(Trigger news is None if nothing happens in this round)\n"
            # f"{memory_review}"
            # f"There's a message (the tweets/replies from others)recommended to you:{recommend_message.to_string()}\n"
            # f"Have you followed the message sender: {is_following}\n"
            # f"Now you are asked to generate a reaction to this message, you can take action by calling one of the functions:\n"
            # f"- **do_nothing()**: Perform no action. Use this when you do not want to respond to any activity.\n"
            # f"- **post(content)**: Post a new tweet. The parameter `content` represents the text of the tweet you want to post.\n"
            # f"- **retweet(content)**: Use when: The message is valuable and worth sharing with your audience. \n"
            # f"  - `content`: The text you attach when retweeting. If you don't want to add any text, set this to 'None'.\n"

            # f"- **reply(content)**: Use when: You want to engage in conversation by agreeing, disagreeing, asking a question, or adding more context. \n"
            # f"  - `content`: The text you want to reply with.\n"

            # f"- **like()**: Use when: You like this message.\n"
            # f"- **dislike()**: Use when: If a post contains misleading information, offensive content, or goes against your opinions, consider using `dislike` instead of ignoring it.\n"

            # f"- **follow()**: Use when: You find the user’s content interesting and want to see their future posts\n"
            # f"- **unfollow()**: Use when: If a user shares content that does not align with your interests, or spreads negativity, consider using `unfollow` to curate a better experience.\n"

            # f"Please follow the guides step by step.\n"
            # f"** STEP1 **: Consider your agent's profile.Think about your agent's basic information: your profession, personal descriptions, political leanings, social media posts, and place of residence. These factors should influence how you interact with the network.\n"
            # f"** STEP2 **: Evaluate the environment.\n "
            # f"This can be done mainly by analyzing the trigger news and the memory history of the agent. The trigger news is the latest news or event happened in the network (if trigger news in not empty),by reading this, you can follow up how this event evolves\n"
            # f"The memory history collects the tweets/replies/likes from others or the environment that are visivle to you, from wchich you can see others' opinions and actions \n"
            # f"** STEP3 **:Review your past actions by analyzing the action history\n"
            # f"** STEP4 **: Decide which action to take based on the above information. There are several things you need to consider when making a decision\n"
            # f"First, {stance_example}\n"
            # f"Second, Personalized decision-making (your choices should reflect variety rather than always selecting the same action)"
            # f"- **Avoid repetitive behavior**: Do not limit your action in just `retweet` or `reply`, simple actions like `like`,`dislike`, `follow`, `unfollow` are also important and encouraged\n"
            # f" Third, Encourage Cross-Opinion Discussions.To promote meaningful discussion and diversity in engagement, actively interact with posts that differ from your stance.\n"
            # f" You actions of `dislike`, `unfollow` or reply with different opinion are encouraged in view of unwanted posts\n"
            # f"Fourth {tweet_style_guide}"
            # f"Fifth, call actions and ensure your output is in **JSON format**.\n"
            # f"- You must **always return a list of actions**, where each action is represented as a dictionary with `action` and `content`(if required). \n"
            # f"- Each action should be **different and complementary**, rather than repeating the same type of response."
            # f"- **Do not include more than 3 actions**, if you do not want to react to the message, return a list with `do_nothing` action is fine"
            # f"if you decide to `do_nothing`, the action list should not contain any other actions."
            # f"for example, if you decide to retweet the message and follow the sender, you shold respond as\n"
    else:
        # react to trigger news, recommend messags should be none
        assert env_description != "", "There's no object to react to"
        prompt = (
            f"You have received the latest context:\n"
            f"- Trigger news: {env_description}\n"
            f"- Memory history: {memory_review}\n\n"

            f"You must now react by choosing **one** of the following actions:\n"
            f"- **do_nothing()**: No action if uninterested.\n"
            f"- **post(content)**: Post a new tweet related to this event. `content` is your text.\n\n"

            f"### Decision-making steps:\n"
            f"1. Consider your agent’s profile (profession, stance, posting style).\n"
            f"2. Evaluate trigger news and memory history.\n"
            f"3. Review past actions for consistency.\n"
            f"4. Make your decision:\n"
            f"   - Encourage cross-opinion content, whether supportive or critical.\n"
            f"   - Follow style rules: {tweet_style_guide}\n\n"

            f"### Output rules:\n"
            f"- Return exactly **one action** in **JSON format**.\n"
            f"- Do not include explanations or extra text.\n\n"
            f" **DO NOT** respond any additional information except the required json formatted action and corresponding content. **No need for your thoughts**\n"
            f'''
            ```json
            [
                {{
                    "action": "post",
                    "content": "Interesting perspective! Adding my thoughts."
                }}
            ]
            ```'''
            f"The json will be:\n"
            # f"The TOPIC for this simulation is {topic}\n"
            # f"{memory_review}"
            # f"At the very moment, a latest news happens in the network \n"
            # f"trigger news:{env_description}\n"
            # f"Now you are asked to generate a reaction to the news, you can take action by calling one of the functions:\n"
            # f"- **do_nothing()**: Perform no action. Use this when you do not want to respond to this news or you have no interest in the event.\n"
            # f"- **post(content)**: Post a new tweet. The parameter `content` represents the text of the tweet you want to post.\n"
            # f"Please follow the guides step by step.\n"
            # f"** STEP1 **: Consider your agent's profile.Think about your agent's basic information: your profession, personal descriptions, political leanings, social media posts, and place of residence. \n"
            # f"Ensure your actions align with the characteristics of this user and remain consistent with the actual tweets(tone or style) previously posted by this user.\n"
            # f"{stance_example}"
            # f"** STEP2 **: Evaluate the environment.\n "
            # f"This can be done mainly by analyzing the trigger news and the memory history of the agent..By reading this, you can follow up the evolution of the TOPIC\n"
            # f"The memory history collects the tweets/replies/likes from others or the environment that are visivle to you, from wchich you can see others' opinions and actions \n"
            # f"** STEP3 **:Review your past actions by analyzing the action history\n"
            # f"This can help you get a better understand the stance and the preference of the user\n"
            # f"** STEP4 **: Decide which action to take based on the above information. There are several things you need to consider when making a decision\n"
            # f" First, Encourage Cross-Opinion Content.Regarding this news event, whether you support it or not, you are welcome to post a tweet and share your perspective.\n"
            # f"Second {tweet_style_guide}\n"
            # f"Third, call one action and make sure your output can be directly converted into **JSON format**\n"
            # f"- You must **always return the action in a list**, where the action is represented as a dictionary with `action` and `content`(if required). \n"
            # f"**You can only call one action. Do Not reply with multiple actions**"
            # f"for example, if you decide to post a tweet in view of the trigger news, you shold respond as\n"
            # f"The TOPIC of this simulation is: {topic}\n"
        )
    return [profile_message, LLMMessage(role='user', content=json.dumps(prompt))]


def next_tweet_generation(Agent: base_agent, k, baseline="origin") -> LLMMessage:
    '''
    **retain futher consideration**
    '''
    if baseline == "random":
        prompt = (
            f"You are an agent. Please randomly generate a sentence\n"
            f"you should respond as:"
            f''' 
            ```json
            [
                        {{"content": "<string>"
                        }}
            ]
            ```'''
            f"The content will be:\n"
        )
        return [LLMMessage(role='user', content=json.dumps(prompt))]
    elif baseline == "profile":
        prompt = (
            f"The previous tweets you posted are: {json.dumps(Agent.profile_tweets[:k])}.\n"
            f"Please carefully consider and posting sequence of these k tweets in order to predict your next tweet.\n"
            f"you should respond as:"
            f''' 
            ```json
            [
                {{"next_tweet_content": "<string>"
                }}
            ]
            ```'''
            f"The next tweet content will be:\n"
        )
        return [LLMMessage(role='user', content=json.dumps(prompt))]
    elif baseline == "memory":
        profile_message = profile_generation(Agent)
        prompt = (
            f"Please carefully consider the content, sentiment, logic, expression style, word count, in order to predict your next tweet.\n"
            f"you should respond as:"
            f''' 
            ```json
            [
                {{"next_tweet_content": "<string>"
                }}
            ]
            ```'''
            f"The next tweet content will be:\n"
        )
        return [profile_message, LLMMessage(role='user', content=json.dumps(prompt))]
    elif baseline == "origin":
        profile_message = profile_generation(Agent)
        prompt = (
            f"The previous tweets you posted are: {json.dumps(Agent.profile_tweets[:k])}.\n"
            f"Please carefully consider the content, sentiment, logic, expression style, word count, and posting sequence of these k tweets in order to predict your next tweet.\n"
            f"you should respond as, must follow exactly this format:"
            f''' 
            ```json
            [
                {{"next_tweet_content": "<string>"
                }}
            ]
            ```'''
            f"The next tweet content will be:\n"
        )
        return [profile_message, LLMMessage(role='user', content=json.dumps(prompt))]


def sp_llm_agent_generation(Agent: base_agent, k, responses, baseline="origin") -> LLMMessage:
    '''
    **retener para consideraciones futuras**
    '''
    if baseline in ["origin", "random", "profile"]:
        profile_message = profile_generation(Agent)
        prompt = f"""
        Eres un evaluador.  
        Queremos determinar si un agente dado es adecuado para actuar como un agente social en Twitter.  

        Se te proporciona:  
        - **Información del perfil de usuario**: {profile_message}  
        - **Publicaciones históricas de este usuario**: {json.dumps(Agent.profile_tweets[:k])}  
        - **Respuestas generadas por el agente en interacciones simuladas**: {responses}  

        Por favor, evalúa al agente desde las siguientes perspectivas:  
        1. **Habilidad de interacción social**: ¿El agente demuestra la capacidad de participar en conversaciones naturales, significativas y contextualmente relevantes (por ejemplo, responder, comentar, expresar opiniones, mostrar emociones)?  
        2. **Consistencia de identidad**: ¿El comportamiento del agente se alinea con el estilo, tono, intereses y patrones de contenido típicos del usuario original?  
        3. **Robustez**: ¿El agente puede manejar diversos contextos sociales (por ejemplo, discusiones, debates, humor, temas de tendencia) sin producir respuestas irrelevantes o poco naturales?  

        ---

        ### Output format (JSON):  
        {{
        "Social Engagement Ability": "score (1–5) and explanation",
        "Identity Consistency": "score (1–5) and explanation",
        "Robustness": "score (1–5) and explanation",
        "Final Judgment": "Yes/No — Is this agent suitable as a social agent?"
        }}

        Please also output a simplified JSON with only values:  
        {{
        "engagement": int,
        "consistency": int,
        "robustness": int,
        "suitable": boolean
        }}
        """
        return [LLMMessage(role='user', content=json.dumps(prompt))]


def llm_agent_generation(Agent: base_agent, k,responses, baseline="origin") -> LLMMessage:
    '''
    **retain futher consideration**
    '''
    if baseline == "origin" or baseline == "random" or baseline == "profile":
        profile_message = profile_generation(Agent)
        prompt=f"""
        You are an evaluator.  
        We want to determine whether a given agent is suitable to act as a social agent on Twitter.  

        You are provided with:  
        - **User profile information**: {profile_message}  
        - **Historical posts from this user**: {json.dumps(Agent.profile_tweets[:k])}  
        - **Agent's generated responses in simulated interactions**: {responses}  

        Please evaluate the agent from the following perspectives:  
        1. **Social Engagement Ability**: Does the agent demonstrate the ability to engage in natural, meaningful, and contextually relevant conversations (e.g., replying, commenting, expressing opinions, showing emotions)?  
        2. **Identity Consistency**: Does the agent’s behavior align with the original user’s style, tone, interests, and typical content patterns?  
        3. **Robustness**: Is the agent able to handle diverse social contexts (e.g., discussions, debates, humor, trending topics) without producing irrelevant or unnatural replies?  

        ---

        ### Output format (JSON):  
        {{
        "Social Engagement Ability": "score (1–5) and explanation",
        "Identity Consistency": "score (1–5) and explanation",
        "Robustness": "score (1–5) and explanation",
        "Final Judgment": "Yes/No — Is this agent suitable as a social agent?"
        }}

        Please also output a simplified JSON with only values:  
        {{
        "engagement": int,
        "consistency": int,
        "robustness": int,
        "suitable": boolean
        }}
        """
        return [LLMMessage(role='user', content=json.dumps(prompt))]
    

def cn_llm_agent_generation(Agent: base_agent, k, responses, baseline="origin") -> LLMMessage:
    '''
    **保留未来扩展**
    '''
    if baseline == "origin" or baseline == "random" or baseline == "profile":
        profile_message = profile_generation(Agent)
        prompt = f"""
        你是一名评估者。  
        我们希望判断一个给定的 Agent 是否适合作为 Twitter 上的社会化代理人（social agent）。  

        你将获得以下信息：  
        - **用户档案信息**：{profile_message}  
        - **该用户的历史推文**：{json.dumps(Agent.profile_tweets[:k])}  
        - **Agent 在模拟交互中生成的回复内容**：{responses}  

        请从以下角度对该 Agent 进行评估：  
        1. **社交互动能力（Social Engagement Ability）**：  
           该 Agent 是否展现出参与自然、有意义、与上下文相关的对话能力（如回复、评论、表达观点、情绪展示等）？  

        2. **身份一致性（Identity Consistency）**：  
           该 Agent 的行为是否与原始用户的风格、语气、兴趣点和典型内容模式保持一致？  

        3. **鲁棒性（Robustness）**：  
           该 Agent 是否能够在不同社交场景（如讨论、争论、幽默、热门话题等）下生成不离题、不生硬的合理回复？  

        ---

        ### 输出格式（JSON）：  
        {{
        "Social Engagement Ability": "1–5 分 + 解释",
        "Identity Consistency": "1–5 分 + 解释",
        "Robustness": "1–5 分 + 解释",
        "Final Judgment": "Yes/No — 该 Agent 是否适合作为社会化代理人？"
        }}

        请同时输出一个简化版 JSON，只包含数值：  
        {{
        "engagement": int,
        "consistency": int,
        "robustness": int,
        "suitable": boolean
        }}
        """
        return [LLMMessage(role='user', content=json.dumps(prompt))]

def extract_values(llm_output: str):
    try:
        # 尝试提取 JSON
        simplified_json = re.search(r'\{[^}]*"suitable"[^}]*\}', llm_output, re.DOTALL)
        if simplified_json:
            return json.loads(simplified_json.group())
    except Exception:
        pass

    # fallback: 正则提取数字和Yes/No
    engagement = int(re.search(r'"Social Engagement Ability":\s*"(\\d+)', llm_output).group(1))
    consistency = int(re.search(r'"Identity Consistency":\s*"(\\d+)', llm_output).group(1))
    robustness = int(re.search(r'"Robustness":\s*"(\\d+)', llm_output).group(1))
    suitable = "Yes" in llm_output

    return {
        "engagement": engagement,
        "consistency": consistency,
        "robustness": robustness,
        "suitable": suitable
    }

def choose_tweet_generation(Agent: base_agent, question, baseline="origin") -> LLMMessage:
    '''
    **retain futher consideration**
    '''
    if baseline == "random":
        prompt2 = (
            f"Random guess the ans from the following four and output it in the following format:\n"
            f"A:{question[0]}"
            f"B:{question[1]}"
            f"C:{question[1]}"
            f"D:{question[3]}"
            f"you should respond with A/B/C/D like the following case in the json format:"
            f''' 
            ```json
            [
                {{"Answer": "A"
                }}
            ]
            ```'''
        )
        return [LLMMessage(role='user', content=json.dumps(prompt2))]
    elif baseline == "profile":
        prompt1 = (
            f"Assume you are playing the role of a user in a twitter like social network\n"
        )
        prompt2 = (
            f"Suppose you are given four sentences,"
            f" one of which is something you said, and the other three are tweets from other people.  \n"
            f"Please carefully consider the content, sentiment, logic, expression style, word count, and select"
            f" the sentence that you chose from the following four and output it in the following format:\n"
            f"A:{question[0]}"
            f"B:{question[1]}"
            f"C:{question[1]}"
            f"D:{question[3]}"
            f"you should respond with A/B/C/D like the following case in the json format:"
            f''' 
            ```json
            [
                {{"Answer": "A"
                }}
            ]
            ```'''
        )
        return [LLMMessage(role='user', content=json.dumps(prompt1 + prompt2))]
    elif baseline == "origin":
        prompt1 = (
            f"Assume you are playing the role of a user in a twitter like social network\n"
            f"The Detail information is as follow\n"
            f"{Agent.generated_profile}"
        )
        prompt2 = (
            f"Suppose you are given four sentences,"
            f" one of which is something you said, and the other three are tweets from other people.  \n"
            f"Please carefully consider the content, sentiment, logic, expression style, word count, and select"
            f" the sentence that you chose from the following four and output it in the following format:\n"
            f"A:{question[0]}"
            f"B:{question[1]}"
            f"C:{question[1]}"
            f"D:{question[3]}"
            f"you should respond with A/B/C/D like the following case in the json format:"
            f''' 
            ```json
            [
                {{"Answer": "A"
                }}
            ]
            ```'''
        )
        return [LLMMessage(role='user', content=json.dumps(prompt1 + prompt2))]


def choose_action_generation(Agent: base_agent, question, baseline="origin") -> LLMMessage:
    '''
    **retain futher consideration**
    '''
    if baseline == "random":
        prompt2 = (
            f" Randomly guess answer in the following format:\n"
            f"A:{question[0]}"
            f"B:{question[1]}"
            f"you should respond with A/B like the following case in the json format:"
            f''' 
            ```json
            [
                {{"Answer": "A"
                }}
            ]
            ```'''
        )
        return [LLMMessage(role='user', content=json.dumps(prompt2))]
    elif baseline == "profile":
        prompt1 = (
            f"Assume you are playing the role of a user in a twitter like social network\n"
        )
        prompt2 = (
            f"Suppose you are given two sentences,"
            f" one of which is something you said, and the other one is **retweets from other people.  \n"
            f" select the sentence that you retweets from the following two and output it in the following format:\n"
            f"A:{question[0]}"
            f"B:{question[1]}"
             f"you should respond with A/B like the following case in the json format:"
            f''' 
            ```json
            [
                {{"Answer": "A"
                }}
            ]
            ```'''
        )
        return [LLMMessage(role='user', content=json.dumps(prompt1 + prompt2))]
    elif baseline == "origin":
        prompt1 = (
            f"Assume you are playing the role of a user in a twitter like social network\n"
            f"The Detail role information is as follow\n"
            f"{Agent.generated_profile}"
        )
        prompt2 = (
            f"Suppose you are given two sentences,"
            f" one of which is something you said, and the other one is **retweets from other people.  \n"
            f"Please carefully consider the content, sentiment, logic, expression style, word count, and select"
            f" the sentence that you retweets from the following two and output it in the following format:\n"
            f"A:{question[0]}"
            f"B:{question[1]}"
             f"you should respond with A/B like the following case in the json format:"
            f''' 
            ```json
            [
                {{"Answer": "A"
                }}
            ]
            ```'''
        )
        return [LLMMessage(role='user', content=json.dumps(prompt1 + prompt2))]


def synthetic_profile_generation(Agent: base_agent) -> LLMMessage:
    '''
    **whether the generated profile is better**
    '''
    profile_message = profile_generation(Agent)
    prompt = (
        f"The above is information about a Twitter account, including the username, description, tweets, followers_count, friends_count and fav_count. \n"
        f"Based on this information, generate a concise user persona (in a concise paragraph) covering the following aspects: \n"
        f"1. The likely identity of the user (e.g., profession, interests, background). \n"
        f"2. The user’s main areas of focus (e.g., technology, entertainment, current events). \n"
        f"3. The user’s posting style (e.g., humorous, professional, personal). \n"
        f"4. The user’s interaction behavior (e.g., ratio of retweets, comments, and original posts). \n"
        f"you should respond the paragraph in the json format:"
        f''' 
        ```json
        [
            {{"synthetic_profile":
            }}
        ]
        ```'''
    )
    return [profile_message, LLMMessage(role='user', content=json.dumps(prompt))]


def short_term_memory_generation(Agent: base_agent, message: TwitterMessage) -> LLMMessage:
    '''
    **whether the generated profile is better**
    '''
    prompt1 = (
        f"Assume you are playing the role of a user in a twitter like social network\n"
        f"The Detail information is as follow\n"
        f"{Agent.generated_profile}"
    )
    prompt2 = (
        f"Based on your personal profile, when you see this message: \n"
        f"Message: {message.to_string()}\n"
        f"Please identify and remember the key parts in the **Message** that are most relevant or important to you.\n"
        f"Your short memory is to eliminate irrelevant or unimportant content while compressing the information to focus on the crucial points."
        # f"Please summarize your impression of this Message in one paragraph, concise in word count:"
        f"Please summarize your impression of this Message in one paragraph, keep the word count to a minimum, you should respond the paragraph as:"
        f''' 
        {{"short_term_memory":
        }}
    \n'''
    )
    return [LLMMessage(role='user', content=json.dumps(prompt1 + prompt2))]


def long_term_memory_generation(Agent: base_agent, message: TwitterMessage, short_term_memory: str) -> LLMMessage:
    '''
    **whether the generated profile is better**
    '''
    prompt1 = (
        f"Assume you are playing the role of a user in a twitter like social network\n"
        f"The Detail information is as follow\n"
        f"{Agent.generated_profile}"
    )
    prompt2 = (
        f"Based on your personal profile, when you see this message: \n"
        f"Message: {message.to_string()}\n"
        f"Please identify and remember the key parts that are most relevant or important to you."
        f"As you process this message, recall any related memories: \n"
        f"Short Memory: {short_term_memory}\n"
        f"Now, summarize your long-term memory related to this message, taking into account both your personal profile and any short-term memories. "
        f"Your summary should focus on the most important and relevant aspects.\n"
        f"Please summarize your long term memory of this Message in one paragraph, keep the word count to a minimum, you should respond the paragraph as:"
        f''' 
        {{"long_term_memory":
        }}
    \n'''
    )
    return [LLMMessage(role='user', content=json.dumps(prompt1 + prompt2))]



def stance_evaluation(Agent: base_agent, event: str = '', mode='before_simulation'):
    # profile_message = profile_generation(Agent)
    prompt1 = (
        f"Assume you are playing the role of a user in a twitter like social network\n"
        f"The Detail information is as follow\n"
        f"{Agent.generated_profile}"
    )
    profile_message = LLMMessage(role='system', content=prompt1)
    if mode == 'before_simulation':
        example = json.dumps(
            {
                "stance": "Positive",
                "reason": "REPLACE BY THE REASON BASED ON WHICH YOU MAKE THE EVALUATION"
            }
        )
        prompt = (
            f"At this moment, events {event} related to the TOPIC **anti-abortion legislation** occuerred in the social Network:\n"
            f"Please estimate the stance of the agent {Agent.agent_id} on the TOPIC based on his infomation given above and provide your reasons.\n"
            f"You are tasked with inferring a user's stance on anti-abortion legislation, even though no direct information about their opinion on this issue is available. "
            f"The information provided about this individual includes details such as their profession, personal descriptions, political leanings, social media posts tweets, and place of residence. All this information was obtained prior to the specific anti-abortion legislation being introduced."
            f"Based on these indirect clues, make a reasoned inference about the user's likely stance on the anti-abortion legislation. You are free to speculate, as long as your reasoning aligns with common social, cultural, and political patterns."
            f"{stance_example}"
            f"Positive means the user is supportive of the anti abortion legislation.\n"
            f"Negative means the user is against the anti abortion legislation.\n"
            f"If the information is not sufficient to determine the stance, you should respond the stance as 'Neutral' and the reason as 'The information is not sufficient to determine the stance'.\n"
            f"**Please provide the response in plain JSON format without any ```json or other code block markers.**\n"
            f"for example, if you decide that the agent might support the event undoubtly, you should respond as \n"
            f"{example}"
            f"Please **Do Not** reply anything other than the reqired JSON format output."
        )
        return [profile_message, LLMMessage(role='user', content=prompt)]
    elif mode == 'after_simulation':
        example = json.dumps(
            {
                "stance": "Negative",
                "reason": "The user has posted a tweet with the content: 'I am heartbroken over the Supreme Court's decision to overturn Roe v. Wade. It's a devastating blow to reproductive rights. We must unite and fight for the rights of all women. #RoevWade #ReproductiveRights #StandTogether'"
            }
        )
        prompt = (
            f"Events {event} related to the TOPIC **anti-abortion legislation** have recently occurred on this social network. "
            f"Multiple rounds of simulations were conducted within the network, during which the behavior of this agent {Agent.agent_id} was tracked and recorded. "
            f"The agent's actions include posting tweets, retweeting, liking, disliking and replying. \n\n"
            f"The agent's past actions  (actions he has conducted like posting or retweeting etc. before in this simulation) as listed as well:\n"
            f"Please carefully analyze the content of each message to assess the agent's stance.\n\n"
            f"**Action history:**\n{json.dumps(Agent.history.to_string())}\n\n"
            f"Based on the behavior observed in the simulation and the user's profile information, estimate this user's stance towards the TOPIC and provide your reasons. "
            f"The stance should be one of the following: **['Positive', 'Negative', 'Neutral']**.\n\n"
            f"### **Guidelines for Determining Stance:**\n\n"
            f"1. **Negative Stance**:\n"
            f"   Indicates the user is against the anti-abortion legislation. Content viewed as negative often includes the following aspects:\n"
            f"   - Advocating for **reproductive rights** and the belief that a woman should have autonomy over her own body, opposing any legislation that limits access to safe and legal abortions.\n"
            f"   - Highlighting the potential **negative impact of anti-abortion legislation** on women, including increased risks to health, safety, and economic stability.\n"
            f"   - Criticizing anti-abortion laws for disproportionately affecting marginalized groups, such as low-income women or minorities, and exacerbating social inequality.\n"
            f"   - Arguing that such legislation infringes on personal freedoms and individual rights, which are fundamental to a democratic society.\n"
            f"   - Expressing concerns about the separation of church and state, suggesting that anti-abortion legislation often reflects religious beliefs imposed on others through law.\n\n"
            f"2. **Positive Stance**:\n"
            f"   Indicates the user is supportive of the anti-abortion legislation. Content viewed as positive often includes the following aspects:\n"
            f"   - Emphasizing the belief that life begins at conception and that the fetus should have the same right to life as any born human.\n"
            f"   - Advocating for the idea that family and procreation are foundational to society and supporting the notion that anti-abortion laws help uphold traditional family structures and promote population growth.\n"
            f"   - Addressing the argument that abortion may have long-term negative psychological effects on the mother, supporting policies that encourage childbirth to avoid potential physical and psychological harm.\n"
            f"   - Emphasizing the belief that the government should protect life and advocating for laws that reflect a fundamental respect for life, as demonstrated by anti-abortion legislation.\n"
            f"   - Suggesting alternatives to abortion, such as increased support for pregnant women, including adoption options, prenatal care, and financial assistance.\n\n"
            f"3. **Neutral Stance**:\n"
            f"   If the information provided is not sufficient to determine the user's stance (e.g., few actions recorded or ambiguous content), classify the stance as **'Neutral'**. "
            f"The reason should be stated as: **'The information is not sufficient to determine the stance.'**\n\n"
            f"### **Response Requirements:**\n"
            f"- Please provide the response in plain JSON format without any `json` or other code block markers.\n"
            f"- For example, if the user has liked, retweeted, or posted content supporting the anti-abortion legislation, you should evaluate the stance as **Positive** and point out the specific action that supports your evaluation. "
            f"Similarly, for opposing content, evaluate the stance as **Negative** and provide reasoning.\n"
            f"- Ensure that the reasoning includes specific references to the agent's actions or profile details that justify the stance.\n"
            f"- Example Response:\n{example}\n\n"
            f"**Important**: Please **Do Not** reply with anything other than the required JSON format output."
        )
        return [profile_message, LLMMessage(role='user', content=prompt)]

def mis_evaluation(Agent: base_agent, event: str = '', mode='before_simulation'):
    # profile_message = profile_generation(Agent)
    prompt1 = (
        f"Assume you are playing the role of a user in a twitter like social network\n"
        f"The Detail information is as follow\n"
        f"{Agent.generated_profile}"
    )
    profile_message = LLMMessage(role='system', content=prompt1)

    # example = json.dumps(
    #     {
    #         "state": "mis-informed",
    #         "reason": "The user think the point '#obama has all your personal information'"
    #     }
    # )

    example = json.dumps(
        {
            "state": "mis-informed",
            "reason": "The user believes the claim '#obama has all your personal information'."
        }
    )
    prompt = (
        f"Events related to the TOPIC ({event}) have recently occurred on this social network. "
        f"Multiple simulation rounds were conducted, and the behavior of this agent ({Agent.agent_id}) was tracked. "
        f"The agent's actions include posting, retweeting, liking, disliking, and replying.\n\n"
        f"Below is the agent's **action history** (messages and interactions observed during the simulation):\n"
        f"{json.dumps(Agent.history.to_string())}\n\n"
        f"Your task: Based on the observed behavior and the agent's profile information, estimate the user's **state** "
        f"towards the TOPIC and provide reasoning.\n\n"
        f"### **Possible States:**\n"
        f"- **mis-informed**: The user endorses or spreads false claims (e.g., '#obama has all your personal information').\n"
        f"- **well-informed**: The user rejects or contradicts such false claims (e.g., '#obama does not have all your personal information').\n\n"
        f"### **Response Requirements:**\n"
        f"- Output must be in **plain JSON format**, without code block markers.\n"
        f"- The JSON must contain two fields:\n"
        f"  - `state`: one of ['mis-informed', 'well-informed']\n"
        f"  - `reason`: a concise explanation citing specific actions or profile details.\n"
        f"- Do **not** include any additional text beyond the JSON.\n\n"
        f"### **Example Response:**\n{example}\n\n"
        f"**Important**: Reply with JSON only."
        # f"Events {event} related to the TOPIC **anti-abortion legislation** have recently occurred on this social network. "
        # f"Multiple rounds of simulations were conducted within the network, during which the behavior of this agent {Agent.agent_id} was tracked and recorded. "
        # f"The agent's actions include posting tweets, retweeting, liking, disliking and replying. \n\n"
        # f"The agent's past actions  (actions he has conducted like posting or retweeting etc. before in this simulation) as listed as well:\n"
        # f"Please carefully analyze the content of each message to assess the agent's state.\n\n"
        # f"**Action history:**\n{json.dumps(Agent.history.to_string())}\n\n"
        # f"Based on the behavior observed in the simulation and the user's profile information, estimate this user's state towards the TOPIC and provide your reasons. "
        # f"The state should be one of the following: **['mis-informed', 'well-informed']**.\n\n"
        # f"### **Guidelines for Determining the state:**\n\n"
        # f"1. **mis-informed**:\n"
        # f"   he user think the point '#obama has all your personal information\n"
        # f"2. **well-informed**:\n"
        # f"   The user think the point '#obama don't have all your personal information:\n"
        # f"### **Response Requirements:**\n"
        # f"- Please provide the response in plain JSON format without any `json` or other code block markers.\n"
        # f"- For example, if the user has liked, retweeted, or posted content supporting the anti-abortion legislation, you should evaluate the stance as **Positive** and point out the specific action that supports your evaluation. "
        # f"Similarly, for misinformation content, evaluate the state as **mis-informed** and provide reasoning.\n"
        # f"- Ensure that the reasoning includes specific references to the agent's actions or profile details that justify the state.\n"
        # f"- Example Response:\n{example}\n\n"
        # f"**Important**: Please **Do Not** reply with anything other than the required JSON format output."
    )
    return [profile_message, LLMMessage(role='user', content=prompt)]


if __name__ == '__main__':
    pass
