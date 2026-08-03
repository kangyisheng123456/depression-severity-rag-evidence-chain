"""Batch-evaluate the test set with one long-lived MiniRAG instance.

The script checkpoints an UTF-8-with-BOM CSV after every item. Re-running it
skips successful rows whose source text has not changed, so it is safe to stop
with Ctrl+C and continue later.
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

# Keep "mini" to use the existing MiniRAG graph. "naive" is cheaper, but does
# not use the graph retrieval pipeline.
RAG_MODE = "mini"
MAX_OUTPUT_TOKENS = 2000
API_RETRIES = 4

# Sequential execution is intentional: it keeps one shared MiniRAG instance,
# makes CSV checkpoints deterministic, and avoids overloading the API.
RECENT_TIMINGS = 20

FIELDNAMES = [
    "source_index",
    "input_sha256",
    "text",
    "gold_label",
    "predicted_label",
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
LABEL_PATTERN = re.compile(
    r"(?im)^\s*Category\s*:\s*(minimum|mild|moderate|severe)\b"
)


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
    raw = os.getenv("AICVW_API_KEYS", "").strip() or os.getenv(
        "AICVW_API_KEY", ""


    ).strip()
    keys = [part.strip() for part in re.split(r"[,;\r\n]+", raw) if part.strip()]
    if not keys:
        raise RuntimeError(
            "API Key is not configured. Set AICVW_API_KEY or AICVW_API_KEYS "
            "in the terminal/PyCharm environment; do not write a key into this file."
        )
    return list(dict.fromkeys(keys))


class APIClientPool:
    def __init__(self, keys: list[str]) -> None:
        self._clients = [AsyncOpenAI(api_key=key, base_url=API_BASE, max_retries=0) for key in keys]
        self._index = 0

    def next(self) -> AsyncOpenAI:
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
    """Atomically rewrite the small checkpoint file after every completed row."""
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

    print("Loading embedding model once...")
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
    return f"""You are an evidence-based mental-health screening assistant.
This is an auxiliary screening result, not a clinical diagnosis.

Analyze the following user text with the retrieved MiniRAG evidence. Return the
full report in exactly this structure:

Depression Severity
Category: minimum | mild | moderate | severe

Evidence Chain
Original Evidence:
Psychological Signal:
PHQ-9 Mapping:
Reasoning:

Assessment Report
Summary:
Severity Explanation:
Risk Assessment:
Confidence:
Limitations:

Consider symptom combinations, duration, functional impairment, and suicide
risk. Do not infer severity from one negative word alone.

User Text:
{user_text}
"""


async def make_completion(pool: APIClientPool, prompt: str, system_prompt: str | None = None, history_messages: list[dict[str, Any]] | None = None, **kwargs: Any) -> str:
    messages: list[dict[str, str]] = []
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
                max_tokens=int(kwargs.get("max_tokens", MAX_OUTPUT_TOKENS)),
            )
            answer = response.choices[0].message.content
            if not answer or not answer.strip():
                raise RuntimeError("The API returned an empty response")
            return answer.strip()
        except Exception as exc:
            last_error = exc
            if attempt < API_RETRIES:
                delay = min(2 ** (attempt - 1), 8)
                print(f"  API attempt {attempt}/{API_RETRIES} failed; retrying in {delay}s: {exc}")
                await asyncio.sleep(delay)
    raise RuntimeError(f"API failed after {API_RETRIES} attempts: {last_error}")


def extract_label(response: str) -> str:
    match = LABEL_PATTERN.search(response)
    return match.group(1).lower() if match else ""


async def run_batch() -> None:
    if not WORKING_DIR.is_dir():
        raise FileNotFoundError(f"MiniRAG graph directory was not found: {WORKING_DIR}")

    rows = read_test_rows()
    results = load_checkpoints()
    keys = load_api_keys()

    print(f"Test rows: {len(rows)}")
    print(f"Checkpoint: {OUTPUT_CSV}")
    print(f"Resume entries: {len(results)}")
    print(f"API keys loaded: {len(keys)}")

    pool = APIClientPool(keys)

    async def llm_func(prompt: str, system_prompt: str | None = None, history_messages: list[dict[str, Any]] | None = None, **kwargs: Any) -> str:
        return await make_completion(pool, prompt, system_prompt, history_messages, **kwargs)

    rag = MiniRAG(
        working_dir=str(WORKING_DIR),
        llm_model_func=llm_func,
        llm_model_max_token_size=MAX_OUTPUT_TOKENS,
        llm_model_name=MODEL_NAME,
        embedding_func=create_embedding(),
    )
    print("MiniRAG initialized once; starting/resuming sequential batch processing.")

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
    print(f"Already completed and skipped: {skipped}; remaining: {len(pending)}")
    recent_times: deque[float] = deque(maxlen=RECENT_TIMINGS)
    for row in results.values():
        try:
            if row.get("status") == "success":
                recent_times.append(float(row.get("elapsed_seconds", "0")))
        except ValueError:
            pass

    completed_this_run = 0
    for pending_position, (source_index, row) in enumerate(pending, 1):
        started_at = utc_now()
        started = time.perf_counter()
        previous = results.get(source_index, {})
        attempts = int(previous.get("attempts", "0") or 0) + 1
        print(f"[{pending_position}/{len(pending)}] source row {source_index} ...", flush=True)

        try:
            if not row["text"]:
                raise ValueError("The input text is empty")

            # This is one shared RAG object. Each distinct text still needs its
            # own retrieval; MiniRAG's mini mode performs its own keyword step.
            full_response = await rag.aquery(
                build_query(row["text"]),
                param=QueryParam(mode=RAG_MODE),
            )
            status = "success"
            error = ""
            predicted_label = extract_label(full_response)
        except Exception as exc:
            full_response = ""
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            predicted_label = ""

        elapsed = time.perf_counter() - started
        finished_at = utc_now()
        results[source_index] = {
            "source_index": str(source_index),
            "input_sha256": text_hash(row["text"]),
            "text": row["text"],
            "gold_label": row["gold_label"],
            "predicted_label": predicted_label,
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
            recent_times.append(elapsed)
        completed_this_run += 1
        remaining = len(pending) - pending_position
        average = sum(recent_times) / len(recent_times) if recent_times else elapsed
        eta = average * remaining
        print(
            f"  {status}; item={format_duration(elapsed)}; "
            f"remaining={remaining}; ETA≈{format_duration(eta)}; saved={OUTPUT_CSV}",
            flush=True,
        )

    successes = sum(row.get("status") == "success" for row in results.values())
    failures = sum(row.get("status") == "failed" for row in results.values())
    print(
        f"Finished. Newly processed: {completed_this_run}; "
        f"success: {successes}; failed (will retry next run): {failures}.\n"
        f"Results: {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    try:
        asyncio.run(run_batch())
    except KeyboardInterrupt:
        print("\nInterrupted safely. Completed rows are already saved; rerun the script to continue.")
