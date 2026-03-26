import json
from typing import List, Dict

def convert_to_target_format(original_data: List[Dict]) -> List[Dict]:
    """
    将原始数据集转换为目标格式
    
    参数:
        original_data: 原始数据集列表
        
    返回:
        转换后的数据集列表
    """
    converted_data = []
    
    for item in original_data:
        # 构建个人资料部分
        profile = {
            "name": item.get("uid", ""),
            "screen_name": "未提供",
            "description": item.get("user_description", ""),
            "created_at": "",
            "location": "",
            "followers_count": item.get("followers_count", 0),
            "friends_count": item.get("friends_count", 0),
            "fav_count": ""
        }
        
        # 构建推文部分（可能有多个，但原始数据中每个用户只有一条）
        tweet = [item.get("text", "")]
        
        # 构建社交关系部分（原始数据中没有，用空列表填充）
        neighbor = {
            "following": [],
            "follower": []
        }
        

        
        # description = {
        #     "likely_identity": likely_identity,
        #     "main_areas_of_focus": main_focus,
        #     "posting_style": posting_style,
        #     "interaction_behavior": interaction
        # }
        
        # 构建转换后的条目
        converted_item = {
            "ID": str(item.get("uid", "")),
            "profile": profile,
            "tweet": tweet,
            "neighbor": neighbor,
            # "description": description
        }
        
        converted_data.append(converted_item)
    
    return converted_data

def main():
    file_path = '/home/hrh/social-agent/Mean-Field-LLM-main/mf_llm/data/rumdect/Weibo/test/4264473811.json'
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(data[0])
    # 转换数据
    converted_data = convert_to_target_format(data)
    
    # 打印转换结果
    print(json.dumps(converted_data, ensure_ascii=False, indent=4))
    
    # 也可以将结果保存到文件
    with open('data/converted_weibo.json', 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, ensure_ascii=False, indent=4)
    print("\n转换完成，结果已保存到 data/converted_weibo.json 文件")

if __name__ == "__main__":
    main()
