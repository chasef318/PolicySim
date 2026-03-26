"""
配置文件 - 统一管理所有可配置参数
从环境变量读取敏感信息，避免硬编码
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# ========== 项目根目录 ==========
PROJECT_ROOT = Path(__file__).parent.parent

# ========== 数据路径配置 ==========
DATA_DIR = PROJECT_ROOT / "data"
TWITTER20_DATA = os.getenv("TWITTER20_DATA", str(DATA_DIR / "twitter20_user_cleaned_Qwen2.5-7B.json"))
WEIBO_DATA = os.getenv("WEIBO_DATA", str(DATA_DIR / "converted_weibo_Qwen2.5-7B.json"))
TWIBOT_DATA = os.getenv("TWIBOT_DATA", str(DATA_DIR / "TwiBot-20_cleaned.json"))

# ========== 模型路径配置 ==========
PRETRAIN_MODEL_DIR = os.getenv("PRETRAIN_MODEL_DIR", "/data/pretrain_models")

# ========== LLM API 配置 ==========
# GLM (智谱AI)
GLM_API_KEY = os.getenv("GLM_API_KEY", "")
GLM_BASE_URL = os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
GLM_MODEL = os.getenv("GLM_MODEL", "glm-4-flash")

# DeepSeek
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "EMPTY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "http://localhost:10086/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "DeepSeek-R1-Distill-Qwen-32B")

# 腾讯混元
# TENCENT_HUNYUAN_API_KEY = os.getenv("TENCENT_HUNYUAN_API_KEY", "")
# TENCENT_HUNYUAN_BASE_URL = os.getenv("TENCENT_HUNYUAN_BASE_URL", "https://api.hunyuan.cloud.tencent.com/v1")
# TENCENT_HUNYUAN_MODEL = os.getenv("TENCENT_HUNYUAN_MODEL", "hunyuan-lite")

# ========== 本地模型配置 ==========
# Llama 本地模型路径
LLAMA_PATH = os.getenv("LLAMA_PATH", f"{PRETRAIN_MODEL_DIR}/Llama-3.1-8B-Instruct")

# ========== 模型参数配置 ==========
DEFAULT_MAX_TOKENS = int(os.getenv("DEFAULT_MAX_TOKENS", "120000"))
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.7"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "100"))
LLM_RETRY_ATTEMPTS = int(os.getenv("LLM_RETRY_ATTEMPTS", "5"))

# ========== 输出目录配置 ==========
OUTPUT_DIR = PROJECT_ROOT / "pic"
LOG_DIR = PROJECT_ROOT / "logs"

# ========== 其他配置 ==========
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ========== 评估服务配置 ==========
# Google Perspective API (毒性检测)
PERSPECTIVE_API_KEY = os.getenv("PERSPECTIVE_API_KEY", "")

# 代理配置 (可选)
HTTP_PROXY = os.getenv("HTTP_PROXY", "")
HTTPS_PROXY = os.getenv("HTTPS_PROXY", "")
NO_PROXY = os.getenv("NO_PROXY", "")
