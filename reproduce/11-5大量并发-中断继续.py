# API keys removed before publishing. Add your own API key locally or use environment variables.
"""
Batch-evaluate the test set with concurrent MiniRAG instances.
Optimized: pre-loaded vector database + 10 concurrent tasks.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import os
import re
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import threading

PROJECT_ROOT = Path(__file__).resolve().parent.parent
project_root_str = str(PROJECT_ROOT)
while project_root_str in sys.path:
    sys.path.remove(project_root_str)
sys.path.insert(0, project_root_str)

from openai import AsyncOpenAI
from minirag import MiniRAG, QueryParam
from minirag.utils import EmbeddingFunc

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "deepseek-v4-flash"
API_BASE = "https://aicvw.com/v1"

TEST_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag\2自制训练数据"
    r"\3证据链数据集\1-1dataset_split\test.csv"
)
WORKING_DIR = (
        PROJECT_ROOT / "experiment_graphs" / "step10" / MODEL_NAME / "checkpoint_500"
)
OUTPUT_CSV = (
        PROJECT_ROOT
        / "experiment_results"
        / "step11_batch"
        / MODEL_NAME
        / "test_predictions.csv"
)

RAG_MODE = "mini"
MAX_OUTPUT_TOKENS = 2000
API_RETRIES = 3

# --- Concurrent settings ---
MAX_CONCURRENT = 10  # 10个并发
RECENT_TIMINGS = 20
PROGRESS_INTERVAL = 10

FIELDNAMES = [
    "source_index",
    "input_sha256",
    "text",
    "gold_label",
    "full_response",
    "status",
    "error",
    "attempts",
    "started_at",
    "finished_at",
    "elapsed_seconds",
    "model",
    "rag_mode",
]

_checkpoint_lock = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_api_keys() -> list[str]:
    raw = os.getenv("AICVW_API_KEYS", "").strip() or os.getenv("AICVW_API_KEY", "").strip()

    if raw:
        keys = [part.strip() for part in re.split(r"[,;\r\n]+", raw) if part.strip()]
    else:
        # 👇 在这里填写你的API keys
        keys = [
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
            "YOUR_API_KEY_HERE"
        ]

    keys = [k.strip() for k in keys if k and k.strip()]

    if not keys:
        raise RuntimeError("API Key is not configured.")
    return list(dict.fromkeys(keys))


class APIClientPool:
    def __init__(self, keys: list[str]) -> None:
        self._clients = [AsyncOpenAI(api_key=key, base_url=API_BASE, max_retries=0) for key in keys]
        self._index = 0
        self._lock = threading.Lock()

    def next(self) -> AsyncOpenAI:
        with self._lock:
            client = self._clients[self._index]
            self._index = (self._index + 1) % len(self._clients)
            return client


def read_test_rows() -> list[dict[str, str]]:
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Test CSV was not found: {TEST_CSV}")

    with TEST_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError("Test CSV must contain the columns: text,label")
        return [
            {"text": (row.get("text") or "").strip(), "gold_label": (row.get("label") or "").strip()}
            for row in reader
        ]


def load_checkpoints() -> dict[int, dict[str, str]]:
    if not OUTPUT_CSV.is_file():
        return {}

    with OUTPUT_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return {
            int(row["source_index"]): row
            for row in reader
            if row.get("source_index", "").isdigit()
        }


def save_checkpoints(results: dict[int, dict[str, str]]) -> None:
    """Thread-safe atomic checkpoint save."""
    with _checkpoint_lock:
        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        temporary = OUTPUT_CSV.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            for source_index in sorted(results):
                writer.writerow(results[source_index])
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, OUTPUT_CSV)


def create_embedding() -> EmbeddingFunc:
    from sentence_transformers import SentenceTransformer

    print("Loading embedding model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    async def embedding_func(texts: list[str]):
        return await asyncio.to_thread(
            model.encode,
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    return EmbeddingFunc(embedding_dim=384, max_token_size=1000, func=embedding_func)


def build_query(user_text: str) -> str:
    """直接使用用户文本作为查询"""
    return user_text


async def make_completion(
        pool: APIClientPool,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any
) -> str:
    messages = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if history_messages:
        messages.extend(history_messages)

    messages.append({"role": "user", "content": prompt})

    last_error: Exception | None = None
    for attempt in range(1, API_RETRIES + 1):
        try:
            response = await pool.next().chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0,
                max_tokens=MAX_OUTPUT_TOKENS,
            )

            if not response or not response.choices:
                raise RuntimeError("API response has no choices")

            answer = response.choices[0].message.content

            if not answer or not answer.strip():
                raise RuntimeError("Empty response from API")

            return answer.strip()

        except Exception as exc:
            last_error = exc
            if attempt < API_RETRIES:
                delay = min(2 ** (attempt - 1), 8)
                print(f"  API attempt {attempt}/{API_RETRIES} failed: {exc}", flush=True)
                print(f"  Retrying in {delay}s...", flush=True)
                await asyncio.sleep(delay)

    raise RuntimeError(f"API failed after {API_RETRIES} attempts: {last_error}")


async def process_single_item(
        semaphore: asyncio.Semaphore,
        pool: APIClientPool,
        shared_embedding_func: EmbeddingFunc,
        source_index: int,
        row: dict[str, str],
        results: dict[int, dict[str, str]],
        recent_times: deque[float],
        times_lock: threading.Lock,
) -> None:
    async with semaphore:
        started_at = utc_now()
        started = time.perf_counter()
        previous = results.get(source_index, {})
        attempts = int(previous.get("attempts", "0") or 0) + 1

        print(f"\n{'=' * 40}", flush=True)
        print(f"[{source_index}] Starting...", flush=True)
        print(f"Text: {row['text'][:80]}...", flush=True)

        try:
            if not row["text"]:
                raise ValueError("The input text is empty")

            async def llm_func(prompt, system_prompt=None, history_messages=None, **kwargs):
                return await make_completion(pool, prompt, system_prompt, history_messages, **kwargs)

            rag = MiniRAG(
                working_dir=str(WORKING_DIR),
                llm_model_func=llm_func,
                llm_model_max_token_size=MAX_OUTPUT_TOKENS,
                llm_model_name=MODEL_NAME,
                embedding_func=shared_embedding_func,
            )

            print(f"[{source_index}] Running RAG query...", flush=True)

            full_response = await rag.aquery(
                build_query(row["text"]),
                param=QueryParam(mode=RAG_MODE),
            )

            status = "success"
            error = ""
            print(f"[{source_index}] ✓ Done! Response: {len(full_response)} chars", flush=True)

        except Exception as exc:
            full_response = ""
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            print(f"[{source_index}] ✗ Failed: {error}", flush=True)

        elapsed = time.perf_counter() - started
        finished_at = utc_now()

        results[source_index] = {
            "source_index": str(source_index),
            "input_sha256": text_hash(row["text"]),
            "text": row["text"],
            "gold_label": row["gold_label"],
            "full_response": full_response,
            "status": status,
            "error": error,
            "attempts": str(attempts),
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": f"{elapsed:.3f}",
            "model": MODEL_NAME,
            "rag_mode": RAG_MODE,
        }
        save_checkpoints(results)

        if status == "success":
            with times_lock:
                recent_times.append(elapsed)

        print(f"[{source_index}] {status.upper()} - {format_duration(elapsed)}", flush=True)


async def run_batch() -> None:
    if not WORKING_DIR.is_dir():
        raise FileNotFoundError(f"MiniRAG graph directory was not found: {WORKING_DIR}")

    rows = read_test_rows()
    results = load_checkpoints()  # 加载已有的检查点，支持断点续传
    keys = load_api_keys()

    print(f"Test rows: {len(rows)}")
    print(f"Checkpoint entries: {len(results)}")
    print(f"API keys loaded: {len(keys)}")
    print(f"Concurrent limit: {MAX_CONCURRENT}")
    print(f"Model: {MODEL_NAME}")

    pool = APIClientPool(keys)
    shared_embedding_func = create_embedding()

    # ===== 预热向量数据库 =====
    print("\nPre-loading vector database (warmup)...")

    async def warmup_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
        return "warmup"

    warmup_rag = MiniRAG(
        working_dir=str(WORKING_DIR),
        llm_model_func=warmup_llm,
        llm_model_max_token_size=100,
        llm_model_name=MODEL_NAME,
        embedding_func=shared_embedding_func,
    )

    try:
        await warmup_rag.aquery("warmup", param=QueryParam(mode=RAG_MODE))
        print("✓ Vector database warmed up successfully!")
    except Exception as e:
        print(f"⚠ Warmup completed (errors ignored): {e}")

    print("=" * 60)
    # ===========================

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    times_lock = threading.Lock()

    # 筛选待处理的数据（跳过已成功且文本未变的）
    pending: list[tuple[int, dict[str, str]]] = []
    for source_index, row in enumerate(rows, 1):
        previous = results.get(source_index)
        unchanged_success = (
                previous
                and previous.get("status") == "success"
                and previous.get("input_sha256") == text_hash(row["text"])
        )
        if not unchanged_success:
            pending.append((source_index, row))

    skipped = len(rows) - len(pending)
    total_pending = len(pending)
    print(f"Already completed (skipped): {skipped}")
    print(f"Remaining: {total_pending}")

    recent_times: deque[float] = deque(maxlen=RECENT_TIMINGS)

    # 从已有结果中恢复时间统计
    for row in results.values():
        try:
            if row.get("status") == "success":
                recent_times.append(float(row.get("elapsed_seconds", "0")))
        except ValueError:
            pass

    start_time = time.perf_counter()

    # 创建并发任务
    tasks = []
    for source_index, row in pending:
        task = asyncio.create_task(
            process_single_item(
                semaphore, pool, shared_embedding_func,
                source_index, row, results, recent_times, times_lock
            )
        )
        tasks.append(task)

    # 进度报告
    async def progress_reporter():
        while not all(task.done() for task in tasks):
            completed = sum(1 for t in tasks if t.done())
            remaining = total_pending - completed
            elapsed_total = time.perf_counter() - start_time

            print(f"\n{'=' * 60}")
            print(
                f"Progress: {completed}/{total_pending} ({100 * completed // total_pending if total_pending else 0}%)")

            if recent_times and completed > 0:
                avg_time = sum(recent_times) / len(recent_times)
                eta = avg_time * remaining
                print(
                    f"Avg time: {format_duration(avg_time)} | Elapsed: {format_duration(elapsed_total)} | ETA: {format_duration(eta)}")

            successes = sum(1 for r in results.values() if r.get("status") == "success")
            failures = sum(1 for r in results.values() if r.get("status") == "failed")
            print(f"Success: {successes} | Failed: {failures}")
            print(f"{'=' * 60}\n", flush=True)

            await asyncio.sleep(PROGRESS_INTERVAL)

    reporter = asyncio.create_task(progress_reporter())

    print("\nStarting batch processing...\n")
    await asyncio.gather(*tasks, return_exceptions=True)
    reporter.cancel()

    # 最终统计
    total_time = time.perf_counter() - start_time
    successes = sum(1 for r in results.values() if r.get("status") == "success")
    failures = sum(1 for r in results.values() if r.get("status") == "failed")

    print(f"\n{'=' * 60}")
    print(f"COMPLETED")
    print(f"{'=' * 60}")
    print(f"Total time: {format_duration(total_time)}")
    print(f"Total: {len(rows)} | Success: {successes} | Failed: {failures}")
    print(f"Results: {OUTPUT_CSV}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    try:
        asyncio.run(run_batch())
    except KeyboardInterrupt:
        print("\n\nInterrupted safely. Completed items are saved.")
        print(f"Rerun to continue from: {OUTPUT_CSV}")
    except Exception as e:
        print(f"\n\nFatal error: {e}")