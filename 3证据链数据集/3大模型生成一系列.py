# API keys removed before publishing. Add your own API key locally or use environment variables.
from __future__ import annotations

import os
import json
import time
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI


# ==================================================
# 路径
# ==================================================

INPUT_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\1-1dataset_split\train.csv"
)


PHQ_FILE = Path(
    r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\rag知识库\PHQ9_four_level_depression_labels_knowledge_base_EN.txt"
)


OUTPUT_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge.csv"
)

# ==================================================
# API
# ==================================================

BASE_URL = "https://aicvw.com/v1"

MODEL_NAME = "gpt-4o-mini"


API_KEYS = [
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
]



# ==================================================
# 参数
# ==================================================

MAX_WORKERS = 12

SAVE_INTERVAL = 50

MAX_RETRIES = 5



# ==================================================
# 读取PHQ知识
# ==================================================

PHQ_CONTEXT = PHQ_FILE.read_text(
    encoding="utf-8"
)



# ==================================================
# API Client池
# ==================================================

clients = []


for key in API_KEYS:

    clients.append(
        OpenAI(
            api_key=key,
            base_url=BASE_URL,
            timeout=120
        )
    )



def get_client(index):

    return clients[
        index % len(clients)
    ]



# ==================================================
# Prompt
# ==================================================

def build_prompt(
        text,
        label
):


    return f"""
You are an expert in mental health knowledge extraction.

Use the PHQ-9 knowledge base below as the classification guideline.

PHQ-9 Knowledge Base:
---------------------
{PHQ_CONTEXT}
---------------------


Given the Reddit depression text:

{text}


Known severity label:

{label}


Create a structured RAG knowledge record.

Requirements:

1. Identify depression-related symptoms from the text.

2. Map symptoms to relevant PHQ-9 items.

3. Explain why this severity label is appropriate.

4. Provide evidence-based reasoning.

5. Provide general intervention/support suggestions.

6. Do not diagnose.
7. Do not invent symptoms that are not supported by text.


Return JSON only:

{{
"phq9_evidence":"",
"symptom_mapping":"",
"severity_reasoning":"",
"classification_rationale":"",
"intervention_strategy":""
}}

"""



# ==================================================
# 单条处理
# ==================================================

def process_one(
        index,
        row
):


    text = str(
        row["text"]
    )


    label = str(
        row["label"]
    )


    prompt = build_prompt(
        text,
        label
    )


    for retry in range(
        MAX_RETRIES
    ):

        try:

            client = get_client(
                index
            )


            response = client.chat.completions.create(

                model=MODEL_NAME,

                messages=[
                    {
                        "role":"user",
                        "content":prompt
                    }
                ],

                temperature=0,

                max_tokens=1200
            )


            content = (
                response
                .choices[0]
                .message
                .content
            )


            data = json.loads(
                content
            )


            return {

                "post_id":
                    index,


                "text":
                    text,


                "severity_label":
                    label,


                "phq9_evidence":
                    data.get(
                        "phq9_evidence",
                        ""
                    ),


                "symptom_mapping":
                    data.get(
                        "symptom_mapping",
                        ""
                    ),


                "severity_reasoning":
                    data.get(
                        "severity_reasoning",
                        ""
                    ),


                "classification_rationale":
                    data.get(
                        "classification_rationale",
                        ""
                    ),


                "intervention_strategy":
                    data.get(
                        "intervention_strategy",
                        ""
                    )

            }


        except Exception as e:


            print(
                f"失败 {index} 第{retry+1}次:",
                str(e)[:100]
            )


            time.sleep(
                3
            )



    return {

        "post_id":index,

        "text":text,

        "severity_label":label,

        "phq9_evidence":"ERROR",

        "symptom_mapping":"ERROR",

        "severity_reasoning":"ERROR",

        "classification_rationale":"ERROR",

        "intervention_strategy":"ERROR"

    }



# ==================================================
# 主程序
# ==================================================

def main():


    df = pd.read_csv(
        INPUT_CSV,
        encoding="utf-8"
    )


    print(
        "数据量:",
        len(df)
    )


    results=[]


    start_index=0


    if OUTPUT_CSV.exists():

        old = pd.read_csv(
            OUTPUT_CSV
        )

        results = old.to_dict(
            "records"
        )

        start_index=len(results)


        print(
            "继续:",
            start_index
        )



    rows=list(
        df.iloc[start_index:].iterrows()
    )



    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:


        futures=[]


        for idx,row in rows:


            futures.append(

                executor.submit(
                    process_one,
                    idx,
                    row
                )

            )



        for count,future in enumerate(
            as_completed(futures),
            start=1
        ):


            result=future.result()


            results.append(
                result
            )


            if count % SAVE_INTERVAL ==0:


                pd.DataFrame(
                    results
                ).to_csv(
                    OUTPUT_CSV,
                    index=False,
                    encoding="utf-8-sig"
                )


                print(
                    "已保存:",
                    len(results)
                )



    pd.DataFrame(
        results
    ).to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )


    print(
        "全部完成:",
        len(results)
    )



if __name__=="__main__":

    main()