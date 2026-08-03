# API keys removed before publishing. Add your own API key locally or use environment variables.
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path


# ==================================================
# 强制使用当前项目 MiniRAG-main3
# 必须放在所有 from minirag import ... 之前
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

project_root_str = str(PROJECT_ROOT)

# 防止重复路径，并确保 MiniRAG-main3 排在第一位
while project_root_str in sys.path:
    sys.path.remove(project_root_str)

sys.path.insert(0, project_root_str)


# 现在才可以导入 minirag
import minirag
from minirag import MiniRAG, QueryParam
from minirag.utils import EmbeddingFunc


# ==================================================
# 检查是否真的调用 MiniRAG-main3
# ==================================================

MINIRAG_SOURCE = Path(minirag.__file__).resolve()
EXPECTED_MINIRAG_DIR = (PROJECT_ROOT / "minirag").resolve()

print("=" * 80)
print("当前 MiniRAG 来源：")
print(MINIRAG_SOURCE)
print("=" * 80)


try:
    MINIRAG_SOURCE.relative_to(EXPECTED_MINIRAG_DIR)
except ValueError:
    raise RuntimeError(
        "\n调用了错误的 MiniRAG！\n"
        f"当前调用位置：{MINIRAG_SOURCE}\n"
        f"应该调用位置：{EXPECTED_MINIRAG_DIR}\n"
    )


# ==================================================
# 配置
# ==================================================

MODEL_NAME = "deepseek-v4-flash"

API_BASE = "https://aicvw.com/v1"


# 建议通过环境变量设置：
#
# AICVW_API_KEYS=密钥1,密钥2,密钥3
#
# 不要继续在代码中明文保存密钥


# ==================================================
# API Keys
# ==================================================

API_KEYS = [
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE"
]

API_KEYS = [
    key.strip()
    for key in API_KEYS
    if key and key.strip()
]

if not API_KEYS:
    raise RuntimeError(
        "API_KEYS 为空，请填写至少一个有效的 API Key"
    )


WORKING_DIR = (
    PROJECT_ROOT
    / "experiment_graphs"
    / "step10"
    / MODEL_NAME
    / "checkpoint_500"
)


USER_TEXT = """
just in case you feel like helping a person in need,
I am short of responses to complete my thesis data.

it is about content co-creation in gaming environment.

without the 400 responses I can not finish my work
and will be obliged to pay extra semester university fees.

please help me get out of desperation.
"""


# ==================================================
# OpenAI异步客户端
# ==================================================

from openai import AsyncOpenAI


client = AsyncOpenAI(
    api_key=API_KEYS[0],
    base_url=API_BASE
)


# ==================================================
# Embedding
# ==================================================

def create_embedding():

    from sentence_transformers import SentenceTransformer

    print("Loading embedding model...")

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # 重点：
    # MiniRAG 查询时内部使用：
    #
    # await self.embedding_func(...)
    #
    # 所以这里必须是 async def
    async def embedding_func(texts):

        # SentenceTransformer.encode 本身是同步函数，
        # 使用 asyncio.to_thread 防止阻塞异步事件循环
        embeddings = await asyncio.to_thread(
            model.encode,
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return embeddings

    return EmbeddingFunc(
        embedding_dim=384,
        max_token_size=1000,
        func=embedding_func
    )


# ==================================================
# DeepSeek异步函数
# ==================================================

async def deepseek_complete(
    prompt,
    system_prompt=None,
    history_messages=None,
    **kwargs
):

    messages = []

    if system_prompt:
        messages.append(
            {
                "role": "system",
                "content": system_prompt
            }
        )

    # MiniRAG可能会传入历史消息
    if history_messages:
        messages.extend(history_messages)

    messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    response = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0,
        max_tokens=2000
    )

    return response.choices[0].message.content


# ==================================================
# 报告Prompt
# ==================================================

def build_report_prompt(
    user_text,
    retrieval
):

    return f"""
You are an evidence-based mental health screening assistant.

This is NOT a clinical diagnosis.

Analyze depression severity based on:

1. User text
2. Retrieved MiniRAG evidence


====================
Retrieved Evidence
====================

{retrieval}


====================
User Text
====================

{user_text}


Tasks:

1.
Extract explicit evidence.


2.
Build evidence chain:

Original Evidence

↓

Psychological Signal

↓

PHQ-9 Mapping

↓

Severity Reasoning


3.
Classify severity:

Minimum
Mild
Moderate
Severe


Rules:

- Do not judge from one negative word.

- Consider:

symptom combination

duration

functional impairment

suicide risk


Output:


====================
Depression Severity
====================

Category:


====================
Evidence Chain
====================

Original Evidence:


Psychological Signal:


PHQ-9 Mapping:


Reasoning:


====================
Assessment Report
====================

Summary:


Severity Explanation:


Risk Assessment:


Confidence:


Limitations:

This is an auxiliary screening result.
"""


# ==================================================
# 主函数
# ==================================================

async def main():

    print("=" * 60)
    print("Loading MiniRAG")
    print(WORKING_DIR)
    print("=" * 60)

    if not WORKING_DIR.exists():
        raise FileNotFoundError(
            f"MiniRAG图谱目录不存在：\n{WORKING_DIR}"
        )

    # 再次输出实际调用位置
    print("\nMiniRAG package:")
    print(MINIRAG_SOURCE)

    embedding = create_embedding()

    print("\nInitializing MiniRAG...")

    rag = MiniRAG(
        working_dir=str(WORKING_DIR),
        llm_model_func=deepseek_complete,
        llm_model_max_token_size=2000,
        llm_model_name=MODEL_NAME,
        embedding_func=embedding
    )

    print("MiniRAG loaded")

    # ======================================
    # MiniRAG查询
    # ======================================

    print("\nRetrieving...\n")

    retrieval = await rag.aquery(
        USER_TEXT,
        param=QueryParam(
            mode="mini"
        )
    )

    print("=" * 80)
    print("MiniRAG Retrieval Result")
    print("=" * 80)
    print(retrieval)

    # ======================================
    # DeepSeek生成最终报告
    # ======================================

    prompt = build_report_prompt(
        USER_TEXT,
        retrieval
    )

    print("\nGenerating report...\n")

    final_answer = await deepseek_complete(
        prompt,
        system_prompt=(
            "You are an evidence-based mental health assistant."
        )
    )

    print("=" * 80)
    print("Final Assessment Report")
    print("=" * 80)
    print(final_answer)


if __name__ == "__main__":
    asyncio.run(main())