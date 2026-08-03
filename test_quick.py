import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = './hf_cache'

import sys
import asyncio
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from transformers import AutoModel, AutoTokenizer
import requests

# 测试模型加载
print("加载模型...")
model = AutoModel.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir="./hf_cache",
    local_files_only=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir="./hf_cache",
    local_files_only=True
)
print("✅ 模型加载成功！")

# 测试 Ollama
print("测试 Ollama...")
try:
    r = requests.get("http://localhost:11434/api/tags", timeout=3)
    print(f"✅ Ollama 运行正常: {r.status_code}")
except:
    print("❌ Ollama 未运行，请启动: ollama serve")