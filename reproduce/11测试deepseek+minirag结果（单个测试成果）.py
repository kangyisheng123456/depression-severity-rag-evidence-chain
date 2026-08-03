# API keys removed before publishing. Add your own API key locally or use environment variables.
from __future__ import annotations

import asyncio
from pathlib import Path


# ==================================================
# 配置
# ==================================================

MODEL_NAME = "deepseek-v4-flash"

API_BASE = "https://aicvw.com/v1"

API_KEYS = [
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE"
]


PROJECT_ROOT = Path(__file__).resolve().parent.parent


WORKING_DIR = (
    PROJECT_ROOT
    /
    "experiment_graphs"
    /
    "step10"
    /
    MODEL_NAME
    /
    "checkpoint_500"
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
# Embedding
# ==================================================

def create_embedding():

    from sentence_transformers import SentenceTransformer
    from minirag.utils import EmbeddingFunc


    print("Loading embedding model...")


    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


    async def embedding_func(texts):

        return model.encode(
            texts,
            normalize_embeddings=True
        )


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

    from openai import AsyncOpenAI


    client = AsyncOpenAI(
        api_key=API_KEYS[0],
        base_url=API_BASE
    )


    messages = []


    if system_prompt:

        messages.append(
            {
                "role": "system",
                "content": system_prompt
            }
        )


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
            WORKING_DIR
        )



    embedding = create_embedding()



    from minirag import MiniRAG, QueryParam



    print("Initializing MiniRAG...")



    rag = MiniRAG(

        working_dir=str(WORKING_DIR),

        llm_model_func=deepseek_complete,

        llm_model_max_token_size=2000,

        llm_model_name=MODEL_NAME,

        embedding_func=embedding

    )



    print("MiniRAG loaded")



    # ======================================
    # 重点：异步查询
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
    # DeepSeek生成报告
    # ======================================


    prompt = build_report_prompt(

        USER_TEXT,

        retrieval

    )


    print("\nGenerating report...\n")



    final_answer = await deepseek_complete(

        prompt,

        system_prompt=
        "You are an evidence-based mental health assistant."

    )



    print("=" * 80)

    print("Final Assessment Report")

    print("=" * 80)

    print(final_answer)



if __name__ == "__main__":

    asyncio.run(main())