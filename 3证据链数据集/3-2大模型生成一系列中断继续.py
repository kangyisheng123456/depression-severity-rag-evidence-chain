# API keys removed before publishing. Add your own API key locally or use environment variables.
from __future__ import annotations

import json
import time
import re
import pandas as pd

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI



# ==================================================
# 路径
# ==================================================

INPUT_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag"
    r"\2自制训练数据\3证据链数据集"
    r"\1-1dataset_split\train.csv"
)


PHQ_FILE = Path(
    r"D:\3_python_project\2new_computer\26minirag"
    r"\2自制训练数据\3证据链数据集"
    r"\rag知识库\PHQ9_four_level_depression_labels_knowledge_base_EN.txt"
)


OUTPUT_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag"
    r"\2自制训练数据\3证据链数据集"
    r"\Depression_RAG_Knowledge.csv"
)


FAILED_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag"
    r"\2自制训练数据\3证据链数据集"
    r"\Depression_RAG_failed.csv"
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

MAX_WORKERS = 20

SAVE_INTERVAL = 20

MAX_RETRIES = 5



# ==================================================
# PHQ知识
# ==================================================

PHQ_CONTEXT = PHQ_FILE.read_text(
    encoding="utf-8"
)



# ==================================================
# Client池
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
# JSON解析
# ==================================================

def parse_json(content):

    if not content:

        raise ValueError(
            "GPT返回为空"
        )


    content = content.strip()


    content = re.sub(
        r"```json",
        "",
        content
    )


    content = re.sub(
        r"```",
        "",
        content
    )


    start = content.find("{")

    end = content.rfind("}")


    if start == -1 or end == -1:

        raise ValueError(
            content[:200]
        )


    content = content[
        start:end+1
    ]


    return json.loads(
        content
    )



# ==================================================
# Prompt
# ==================================================

def build_prompt(text,label):


    prompt = f"""

You are an expert in mental health knowledge extraction.

Use PHQ-9 knowledge base as the guideline.

PHQ-9 Knowledge Base:

{PHQ_CONTEXT}


Original Reddit text:

{text}


Known severity label:

{label}


Create a structured RAG knowledge record.


Requirements:

1. Extract only symptoms supported by the text.

2. Map evidence to PHQ-9 items.

3. Explain why this severity label is reasonable.

4. Do not invent symptoms.

5. Do not provide medical diagnosis.


Return JSON only.

No markdown.

Format:

{{
"phq9_evidence":"",
"symptom_mapping":"",
"severity_reasoning":"",
"classification_rationale":"",
"intervention_strategy":""
}}

"""


    return prompt



# ==================================================
# 单条处理
# ==================================================

def process_one(index,row):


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


            data = parse_json(
                content
            )



            return {

                "post_id": index,

                "text": text,

                "label": label,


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
                f"失败 {index} "
                f"第{retry+1}次:",
                str(e)[:120]
            )


            time.sleep(3)



    return {

        "post_id":index,

        "text":text,

        "label":label,

        "error":"generation failed"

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


    finished_ids=set()



    # ==========================
    # 读取已有结果
    # ==========================


    if OUTPUT_CSV.exists():


        old = pd.read_csv(
            OUTPUT_CSV
        )


        results = old.to_dict(
            "records"
        )


        finished_ids = set(
            old["post_id"]
            .astype(int)
            .tolist()
        )


        print(
            "已完成:",
            len(finished_ids)
        )



    # ==========================
    # 剩余任务
    # ==========================


    tasks=[]


    for idx,row in df.iterrows():


        if idx not in finished_ids:

            tasks.append(
                (idx,row)
            )



    print(
        "剩余:",
        len(tasks)
    )



    failed=[]



    try:


        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:


            futures=[]


            for idx,row in tasks:


                futures.append(

                    executor.submit(
                        process_one,
                        idx,
                        row
                    )

                )



            count=0


            for future in as_completed(
                futures
            ):


                count +=1


                result = future.result()



                if result:


                    if "error" in result:

                        failed.append(
                            result
                        )

                    else:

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
                        "保存:",
                        len(results)
                    )



    except KeyboardInterrupt:


        print(
            "检测到中断，保存..."
        )



    finally:


        pd.DataFrame(
            results
        ).to_csv(

            OUTPUT_CSV,

            index=False,

            encoding="utf-8-sig"

        )



        if failed:


            pd.DataFrame(
                failed
            ).to_csv(

                FAILED_CSV,

                index=False,

                encoding="utf-8-sig"

            )


        print(
            "当前完成:",
            len(results)
        )


        print(
            "失败:",
            len(failed)
        )



if __name__ == "__main__":

    main()