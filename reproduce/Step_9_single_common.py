# API keys removed before publishing. Add your own API key locally or use environment variables.
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


# ==============================
# 模型
# ==============================

MODEL = "deepseek-v4-flash"


# ==============================
# 数据
# ==============================

DATA_PATH = Path(
    r"D:\3_python_project\3codex程序\MiniRAG-main3\dataset\LiHua-World\data"
)


MAX_DOCUMENTS = 100


# ==============================
# API
# ==============================

API_BASE = "https://aicvw.com/v1"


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
    "YOUR_API_KEY_HERE"
]


# ==============================
# 参数
# ==============================

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


MODEL_CONTEXT_TOKENS = 32768

MAX_OUTPUT_TOKENS = 1200

CHUNK_TOKENS = 800

CHUNK_OVERLAP_TOKENS = 100

LLM_CONCURRENCY = 2

MAX_RETRIES = 6

TEMPERATURE = 0



# ==============================
# 路径
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


STEP0_SCRIPT = (
    Path(__file__).resolve().parent
    /
    "Step0_9.py"
)


GRAPH_ROOT = (
    PROJECT_ROOT
    /
    "experiment_graphs"
    /
    "step9"
)


RESULT_ROOT = (
    PROJECT_ROOT
    /
    "experiment_results"
    /
    "step9"
)



# ==============================
# API
# ==============================

def configure_api():

    os.environ[
        "AICVW_API_KEYS"
    ] = ",".join(API_KEYS)



# ==============================
# command
# ==============================

def build_command():


    return [

        sys.executable,

        str(STEP0_SCRIPT),


        "--model",
        MODEL,


        "--api-base",
        API_BASE,


        "--data-path",
        str(DATA_PATH),


        "--working-root",
        str(GRAPH_ROOT),


        "--run-name",
        f"{MODEL}_200",


        "--output-root",
        str(RESULT_ROOT),


        "--embedding-model",
        EMBEDDING_MODEL,


        "--model-context-tokens",
        str(MODEL_CONTEXT_TOKENS),


        "--max-output-tokens",
        str(MAX_OUTPUT_TOKENS),


        "--chunk-tokens",
        str(CHUNK_TOKENS),


        "--chunk-overlap-tokens",
        str(CHUNK_OVERLAP_TOKENS),


        "--llm-concurrency",
        str(LLM_CONCURRENCY),


        "--max-retries",
        str(MAX_RETRIES),


        "--temperature",
        str(TEMPERATURE),


        "--max-documents",
        str(MAX_DOCUMENTS),


        "--query-mode",
        "mini",


        "--skip-query"

    ]



# ==============================
# main
# ==============================

def main():

    configure_api()


    GRAPH_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )


    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )


    command = build_command()


    print("="*80)

    print(
        "Model:",
        MODEL
    )

    print(
        "Documents:",
        MAX_DOCUMENTS
    )

    print(
        "Graph:",
        GRAPH_ROOT
    )

    print("="*80)



    process = subprocess.Popen(

        command,

        cwd=str(PROJECT_ROOT),

        stdout=subprocess.PIPE,

        stderr=subprocess.STDOUT,

        text=True,

        encoding="utf-8",

        errors="replace"

    )


    for line in process.stdout:

        print(
            line,
            end=""
        )


    code = process.wait()


    if code != 0:

        raise RuntimeError(
            "MiniRAG failed"
        )


    print(
        "完成"
    )



if __name__ == "__main__":

    main()