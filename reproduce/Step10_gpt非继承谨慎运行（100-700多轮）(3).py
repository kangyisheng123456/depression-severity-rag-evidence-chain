# API keys removed before publishing. Add your own API key locally or use environment variables.
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


# =========================
# 模型
# =========================

MODEL_NAME = "gpt-4o-mini"


# =========================
# 数据
# =========================

DATA_ROOT  = Path(
    r"D:\3_python_project\3codex程序\MiniRAG-main3\dataset\LiHua-World\data"
)


# =========================
# 规模
# =========================

CHECKPOINTS = [
    100,
    200,
    300,
    400,
    500

]


# =========================
# API
# =========================

API_BASE = "https://aicvw.com/v1"


API_KEYS = [
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE"
]


# =========================
# 参数
# =========================

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


MODEL_CONTEXT_TOKENS = 32768

MAX_OUTPUT_TOKENS = 1200

CHUNK_TOKENS = 800

CHUNK_OVERLAP_TOKENS = 100

LLM_CONCURRENCY = 4

MAX_RETRIES = 6

TEMPERATURE = 0



# =========================
# 路径
# =========================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


STEP0_SCRIPT = (
    Path(__file__)
    .resolve()
    .parent
    /
    "Step0_9.py"
)


GRAPH_ROOT = (
    PROJECT_ROOT
    /
    "experiment_graphs"
    /
    "step10"
    /
    MODEL_NAME
)


RESULT_ROOT = (
    PROJECT_ROOT
    /
    "experiment_results"
    /
    "step10"
)


LOG_ROOT = (
    PROJECT_ROOT
    /
    "experiment_logs"
    /
    "step10"
    /
    MODEL_NAME
)



# =========================
# API
# =========================

def configure_api():

    os.environ[
        "AICVW_API_KEYS"
    ] = ",".join(API_KEYS)



# =========================
# command
# =========================

def build_command(
        size,
        graph_dir
):

    return [

        sys.executable,

        str(STEP0_SCRIPT),


        "--model",
        MODEL_NAME,


        "--api-base",
        API_BASE,

        "--data-path",
        str(DATA_ROOT/f"data_{size}"),

        "--working-root",
        str(graph_dir.parent.parent),


        "--run-name",
        f"checkpoint_{size}",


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
        str(size),


        "--query-mode",
        "mini",
        "--skip-query"

    ]

# =========================
# main
# =========================

def run():

    configure_api()

    GRAPH_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    LOG_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    for size in CHECKPOINTS:


        graph_dir = (
            GRAPH_ROOT
            /
            f"checkpoint_{size}"
        )


        if graph_dir.exists():

            print(
                "Skip existing:",
                graph_dir
            )

            continue



        print("="*80)

        print(
            "Build:",
            MODEL_NAME,
            size
        )

        print("="*80)



        graph_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        log_file = (
            LOG_ROOT
            /
            f"{size}.log"
        )
        command = build_command(
            size,
            graph_dir
        )

        with log_file.open(
            "w",
            encoding="utf-8"
        ) as log:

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

                log.write(line)
            code = process.wait()



        if code != 0:

            raise RuntimeError(
                f"{size} failed"
            )


        print(
            "Finished:",
            graph_dir
        )



if __name__ == "__main__":

    run()