# API keys removed before publishing. Add your own API key locally or use environment variables.
"""
Direct API evaluation with GPT-4o-mini (no MiniRAG retrieval).
Batch process test set with concurrent API calls.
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

# ---------------------------------------------------------------------------
# Configuration - GPT-4o-mini
# ---------------------------------------------------------------------------

MODEL_NAME = "gpt-4o-mini"
API_BASE = "https://aicvw.com/v1"  # 或者使用代理地址


TEST_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag\2自制训练数据"
    r"\3证据链数据集\1-1dataset_split\test.csv"
)
OUTPUT_CSV = (
        PROJECT_ROOT
        / "experiment_results"
        / "step12_batch_direct"
        / MODEL_NAME
        / "test_predictions.csv"
)

MAX_OUTPUT_TOKENS = 1200
API_RETRIES = 6
MAX_CONCURRENT = 20  # 根据API限制调整
RECENT_TIMINGS = 20
PROGRESS_INTERVAL = 10

FIELDNAMES = [
    "source_index",
    "input_sha256",
    "text",
    "gold_label",
    "full_response",
    "predicted_label",  # 添加预测标签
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

# 标签提取模式
LABEL_PATTERNS = [
    re.compile(r"(?im)^\s*Category\s*:\s*(minimum|mild|moderate|severe)\b"),
    re.compile(r"(?i)severity[:\s]*(minimum|mild|moderate|severe)"),
    re.compile(r"(?i)category[:\s]*(minimum|mild|moderate|severe)"),
    re.compile(r"(?i)(minimum|mild|moderate|severe)\s+depression"),
]
LABEL_ORDER = ["minimum", "mild", "moderate", "severe"]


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


def extract_label(text: str) -> str:
    """从模型响应中提取标签"""
    if not text:
        return "unknown"
    for pattern in LABEL_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).lower()
    text_lower = text.lower()
    for label in LABEL_ORDER:
        if label in text_lower:
            return label
    return "unknown"


def load_api_keys() -> list[str]:
    """加载API密钥 - 支持多个密钥轮询"""
    raw = os.getenv("OPENAI_API_KEYS", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if raw:
        keys = [part.strip() for part in re.split(r"[,;\r\n]+", raw) if part.strip()]
    else:
        # 如果环境变量没有设置，在这里添加你的API密钥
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
            "YOUR_API_KEY_HERE",
        ]
    keys = [k.strip() for k in keys if k and k.strip()]
    if not keys:
        raise RuntimeError("API Key is not configured. Please set OPENAI_API_KEY environment variable.")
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
        # 检查必需的列
        required_cols = {"text", "label"}
        if not reader.fieldnames or not required_cols.issubset(reader.fieldnames):
            raise ValueError(f"Test CSV must contain the columns: {required_cols}")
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


def build_prompt(user_text: str) -> str:
    """直接分析的提示词（不使用RAG证据）"""
    return f"""You are a clinical psychologist specialized in depression severity assessment.
This is an auxiliary screening result, not a clinical diagnosis.

Based on the patient's description, classify the severity of depression.
Consider symptom combinations, duration, functional impairment, and suicide risk.

Return your analysis in this exact structure:

Depression Severity
Category: [minimum | mild | moderate | severe]

Assessment Report
Summary:
Severity Explanation:
Risk Assessment:
Confidence:
Limitations:

Patient Description:
{user_text}
"""


async def make_completion(pool: APIClientPool, prompt: str, **kwargs: Any) -> str:
    messages = [{"role": "user", "content": prompt}]

    last_error: Exception | None = None
    for attempt in range(1, API_RETRIES + 1):
        try:
            response = await pool.next().chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.1,  # 稍微增加一点温度让输出更稳定
                max_tokens=int(kwargs.get("max_tokens", MAX_OUTPUT_TOKENS)),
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
                print(f"  GPT-4o-mini API attempt {attempt}/{API_RETRIES} failed: {exc}", flush=True)
                await asyncio.sleep(delay)
    raise RuntimeError(f"GPT-4o-mini API failed after {API_RETRIES} attempts: {last_error}")


async def process_single_item(
        semaphore: asyncio.Semaphore,
        pool: APIClientPool,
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

        print(f"\n[{source_index}] GPT-4o-mini Direct...", flush=True)

        try:
            if not row["text"]:
                raise ValueError("The input text is empty")

            full_response = await make_completion(pool, build_prompt(row["text"]))

            # 提取预测标签
            predicted_label = extract_label(full_response)

            status = "success"
            error = ""
            print(f"[{source_index}] ✓ Done! Predicted: {predicted_label}, {len(full_response)} chars", flush=True)
        except Exception as exc:
            full_response = ""
            predicted_label = "unknown"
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
            "predicted_label": predicted_label,
            "status": status,
            "error": error,
            "attempts": str(attempts),
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": f"{elapsed:.3f}",
            "model": MODEL_NAME,
            "rag_mode": "direct",
        }
        save_checkpoints(results)

        if status == "success":
            with times_lock:
                recent_times.append(elapsed)

        print(f"[{source_index}] {status.upper()} - {format_duration(elapsed)}", flush=True)


async def run_batch() -> None:
    rows = read_test_rows()
    results = load_checkpoints()
    keys = load_api_keys()

    print(f"Model: {MODEL_NAME} (GPT-4o-mini - Direct API, no RAG)")
    print(f"Test rows: {len(rows)}")
    print(f"API keys loaded: {len(keys)}")
    print(f"Concurrent limit: {MAX_CONCURRENT}")
    print(f"Output: {OUTPUT_CSV}")

    pool = APIClientPool(keys)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    times_lock = threading.Lock()

    # 确定需要处理的样本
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
    print(f"Already completed: {skipped}, Remaining: {total_pending}")

    # 加载历史计时
    recent_times: deque[float] = deque(maxlen=RECENT_TIMINGS)
    for row in results.values():
        try:
            if row.get("status") == "success":
                recent_times.append(float(row.get("elapsed_seconds", "0")))
        except ValueError:
            pass

    start_time = time.perf_counter()

    # 创建任务
    tasks = []
    for source_index, row in pending:
        task = asyncio.create_task(
            process_single_item(semaphore, pool, source_index, row, results, recent_times, times_lock)
        )
        tasks.append(task)

    # 进度报告
    async def progress_reporter():
        while not all(task.done() for task in tasks):
            completed = sum(1 for t in tasks if t.done())
            remaining = total_pending - completed
            elapsed_total = time.perf_counter() - start_time
            print(f"\n{'=' * 60}")
            print(f"Progress: {completed}/{total_pending}")
            if recent_times and completed > 0:
                avg_time = sum(recent_times) / len(recent_times)
                eta = avg_time * remaining
                print(f"Avg: {format_duration(avg_time)} | ETA: {format_duration(eta)}")
            successes = sum(1 for r in results.values() if r.get("status") == "success")
            failures = sum(1 for r in results.values() if r.get("status") == "failed")
            print(f"Success: {successes} | Failed: {failures}")
            print(f"{'=' * 60}\n", flush=True)
            await asyncio.sleep(PROGRESS_INTERVAL)

    reporter = asyncio.create_task(progress_reporter())
    print("\nStarting...\n")
    await asyncio.gather(*tasks, return_exceptions=True)
    reporter.cancel()

    # 最终统计
    total_time = time.perf_counter() - start_time
    successes = sum(1 for r in results.values() if r.get("status") == "success")
    failures = sum(1 for r in results.values() if r.get("status") == "failed")

    # 统计预测标签分布
    label_counts = {}
    for r in results.values():
        if r.get("status") == "success":
            label = r.get("predicted_label", "unknown")
            label_counts[label] = label_counts.get(label, 0) + 1

    print(f"\n{'=' * 60}")
    print(f"COMPLETED - GPT-4o-mini Direct")
    print(f"Total: {len(rows)} | Success: {successes} | Failed: {failures}")
    print(f"Time: {format_duration(total_time)}")
    print(f"\nPredicted Label Distribution:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count} ({count / successes * 100:.1f}%)" if successes > 0 else f"  {label}: {count}")
    print(f"\nResults: {OUTPUT_CSV}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    try:
        asyncio.run(run_batch())
    except KeyboardInterrupt:
        print("\n\nInterrupted. Completed items saved.")
    except Exception as e:
        print(f"\n\nFatal error: {e}")