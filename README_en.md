# PolicySim

**LLM-Based Agent Social Simulation Sandbox for Proactive Policy Optimization**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

## Introduction

PolicySim is an LLM-based multi-agent social simulation framework for proactive policy optimization research. It simulates user behavior and attitude evolution under specific policies or events through a multi-agent social network environment, providing an interpretable simulation platform for policy effect evaluation.

> **Paper**: PolicySim: An LLM-Based Agent Social Simulation Sandbox for Proactive Policy Optimization

> ⚠️ **Note**: This is a **simplified version** providing core simulation capabilities. Future releases will include:
> - Deployable version (distributed deployment support)
> - Visualization version (Web interface and interactive analysis)

## Features

- 🤖 **LLM-Driven Agents**: Large language model-based user behavior simulation
- 🕸️ **Social Network Construction**: Supports Twitter/Weibo platform structures
- 📊 **Stance Evolution Analysis**: Tracks user attitude changes toward policy events
- 🔄 **Multi-round Interaction**: Supports long-term social interaction and opinion drift
- 📈 **Interpretable Evaluation**: Multi-dimensional visualization of policy impacts

## Quick Start

### Requirements

- Python 3.8+
- CUDA 11.8+ (required for local models)

### Installation

```bash
# Clone repository
git clone https://github.com/your-repo/PolicySim.git
cd PolicySim

# Install dependencies
pip install -r requirements.txt
```

### Configuration

```bash
# Copy configuration template
cp .env.example .env

# Edit .env file with your API keys
# Required: GLM_API_KEY (ZhipuAI)
# Optional: Other model configurations
```

### Run

```bash
# Twitter 20 dataset, stance detection task
python main.py --dataset twitter20 --num 50 --setting stance

# Misinformation propagation task
python main.py --dataset twitter20 --num 50 --setting misinformation
```

## Parameters

| Parameter | Description | Default |
|------------|-------------|---------|
| `--dataset` | Dataset selection | `twitter20` |
| `--num` | Number of agents | `50` |
| `--modelname` | LLM model | `glm-4-flash` |
| `--setting` | Simulation scenario | `stance` |
| `--rec_method` | Recommendation algorithm | `our` |

### Scenario Options

- `stance`: Stance evolution simulation (default)
- `misinformation`: Misinformation propagation
- `danger`: Dangerous content simulation

## Project Structure

```
PolicySim/
├── main.py              # Main entry
├── src/
│   ├── config.py         # Configuration management
│   ├── agent/            # Agent implementation
│   ├── environment/      # Environment simulation
│   │   └── rules/        # Rule definitions
│   ├── llm/              # LLM interface
│   ├── evaluation/      # Evaluation module
│   └── memory/           # Memory system
├── data/                 # Datasets
│   ├── dataset/          # Raw datasets
│   └── preprocess_*.py  # Data preprocessing
└── temp_files/           # Temporary files
```

## Supported Models

- **GLM** (ZhipuAI) - Default
- **DeepSeek** (local deployment)
- **Llama** (local HuggingFace model)

## Data Format

User data JSON format:
```json
{
  "ID": "user_id",
  "profile": {
    "name": "username",
    "description": "user description",
    "followers_count": 100,
    "friends_count": 50
  },
  "tweet": ["tweet content"],
  "neighbor": {
    "following": ["following_ids"],
    "follower": ["follower_ids"]
  }
}
```

## Data Preprocessing

```bash
# Twitter data preprocessing
python data/preprocess_twitter15.py
```

## Dependencies

Core dependencies:
- torch
- transformers
- numpy, pandas
- matplotlib, seaborn
- jieba 
- openai

