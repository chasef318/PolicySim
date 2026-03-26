# PolicySim

**LLM-Based Agent Social Simulation Sandbox for Proactive Policy Optimization**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

## 简介

PolicySim 是一个基于大语言模型（LLM）的智能体社交模拟框架，用于主动政策优化研究。该项目通过构建多智能体社交网络环境，模拟用户在特定政策或事件影响下的行为和态度演变，为政策效果评估提供可解释的仿真平台。

> **论文**：PolicySim: An LLM-Based Agent Social Simulation Sandbox for Proactive Policy Optimization


> ⚠️ **注意**：当前版本为**简化版本**，目前仅支持twitter的推荐功能。后续将推出：
> - 可部署版本（支持分布式部署）
> - 可视化版本（Web 界面和交互式分析）
å
## 功能特性

- 🤖 **LLM 驱动的智能体**：基于大语言模型的用户行为模拟
- 🕸️ **社交网络构建**：支持 Twitter等平台的网络结构
- 📊 **立场演化分析**：追踪用户对政策事件的态度变化
- 🔄 **多轮交互模拟**：支持长期社交互动和观点漂移
- 📈 **可解释评估**：多维度可视化政策影响效果

## 快速开始

### 环境要求

- Python 3.8+
- CUDA 11.8+ (使用本地模型时需要)

### 安装

```bash
# 克隆仓库
git clone https://github.com/your-repo/PolicySim.git
cd PolicySim

# 安装依赖
pip install -r requirements.txt
```

### 配置

```bash
# 复制配置模板
cp .env.example .env

# 编辑 .env 文件，填入您的 API Key
# 必需：GLM_API_KEY (智谱AI)
# 可选：其他模型配置
```

### 运行

```bash
# Twitter 20 数据集，立场检测任务
python main.py --dataset twitter20 --num 50 --setting stance

# 误信息传播任务
python main.py --dataset twitter20 --num 50 --setting misinformation
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--dataset` | 数据集选择 | `twitter20` |
| `--num` | 模拟用户数量 | `50` |
| `--modelname` | 使用的 LLM 模型 | `glm-4-flash` |
| `--setting` | 模拟场景 | `stance` |
| `--rec_method` | 推荐算法 | `our` |

### 场景说明

- `stance`: 立场演化模拟（默认）
- `misinformation`: 谣言传播模拟
- `danger`: 危险内容模拟

## 项目结构

```
PolicySim/
├── main.py              # 主入口
├── src/
│   ├── config.py         # 配置管理
│   ├── agent/            # 智能体实现
│   ├── environment/      # 环境模拟
│   │   └── rules/        # 规则定义
│   ├── llm/              # LLM 接口
│   ├── evaluation/       # 评估模块
│   └── memory/           # 记忆系统
├── data/                 # 数据集
│   ├── dataset/          # 原始数据集
│   └── preprocess_*.py   # 数据预处理
└── temp_files/           # 临时文件
```

## 数据说明
### 数据集格式

用户数据 JSON 文件格式：
```json
{
  "ID": "user_id",
  "profile": {
    "name": "用户名",
    "description": "用户描述",
    "followers_count": 100,
    "friends_count": 50
  },
  "tweet": ["推文内容"],
  "neighbor": {
    "following": ["following_ids"],
    "follower": ["follower_ids"]
  }
}
```

### 数据预处理

```bash
# Twitter 数据预处理
python data/preprocess_twitter15.py
```

## 依赖

主要依赖：
- torch
- transformers
- numpy, pandas
- matplotlib, seaborn
- jieba
- openai

