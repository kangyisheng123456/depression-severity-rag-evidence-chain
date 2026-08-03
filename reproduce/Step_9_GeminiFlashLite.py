# API keys removed before publishing. Add your own API key locally or use environment variables.
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


MODEL_NAME = "gemini-3.5-flash-lite"

DATA_PATH = Path( r"D:\3_python_project\3codex程序\MiniRAG-main3\dataset\LiHua-World\data")

CHECKPOINTS = [100]

API_BASE = "https://aicvw.com/v1"

# 建议改为环境变量，不要明文保存
API_KEYS = [
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE"
]


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MODEL_CONTEXT_TOKENS = 32768
MAX_OUTPUT_TOKENS = 1200
CHUNK_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 100
LLM_CONCURRENCY = 4
MAX_RETRIES = 6
TEMPERATURE = 0


PROJECT_ROOT = Path(__file__).resolve().parent.parent

STEP0_SCRIPT = (
    Path(__file__).resolve().parent / "Step0_9_其他模型.py"
)

GRAPH_ROOT = (
    PROJECT_ROOT
    / "experiment_graphs"
    / "step10"
    / MODEL_NAME
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "experiment_results"
    / "step10"
)

LOG_ROOT = (
    PROJECT_ROOT
    / "experiment_logs"
    / "step10"
    / MODEL_NAME
)


def configure_api():
    os.environ["AICVW_API_KEYS"] = ",".join(API_KEYS)


def inherit_checkpoint(previous_dir, current_dir):

    if current_dir.exists():
        shutil.rmtree(current_dir)

    shutil.copytree(
        previous_dir,
        current_dir
    )


def build_command(size, graph_dir, start_document):

    return [
        sys.executable,
        str(STEP0_SCRIPT),

        "--model",
        MODEL_NAME,

        "--api-base",
        API_BASE,

        "--data-path",
        str(DATA_PATH),

        "--working-root",
        str(GRAPH_ROOT.parent),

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

        # 每轮只增加100条
        "--start-document",
        str(start_document),

        "--max-documents",
        "100",

        # 允许继承目录继续写入
        "--resume",

        "--query-mode",
        "mini",

        "--skip-query",
    ]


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

    previous_dir = None
    previous_size = 0


    for size in CHECKPOINTS:

        graph_dir = (
            GRAPH_ROOT /
            f"checkpoint_{size}"
        )

        print("=" * 80)
        print(
            "Build checkpoint:",
            size
        )
        print("=" * 80)


        if previous_dir is not None:

            print(
                "继承:",
                previous_dir,
                "->",
                graph_dir
            )

            inherit_checkpoint(
                previous_dir,
                graph_dir
            )

        else:

            graph_dir.mkdir(
                parents=True,
                exist_ok=True
            )


        log_file = (
            LOG_ROOT /
            f"{size}.log"
        )


        command = build_command(
            size,
            graph_dir,
            previous_size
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
                errors="replace",
            )

            for line in process.stdout:

                print(line, end="")
                log.write(line)


            code = process.wait()


        if code != 0:
            raise RuntimeError(
                f"checkpoint {size} failed"
            )


        print(
            "Finished:",
            graph_dir
        )


        previous_dir = graph_dir
        previous_size = size



if __name__ == "__main__":
    run()
