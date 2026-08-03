# API keys removed before publishing. Add your own API key locally or use environment variables.
"""
RAG + Different Reasoning Strategies (Direct vs CoT)
Batch process test set with concurrent API calls.
Run Direct and Chain-of-Thought strategies together.
Evidence Chain results already available.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
project_root_str = str(PROJECT_ROOT)
while project_root_str in sys.path:
    sys.path.remove(project_root_str)
sys.path.insert(0, project_root_str)

from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer
import faiss

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "deepseek-v4-flash"
API_BASE = "https://aicvw.com/v1"

# 同时运行两种策略
STRATEGIES = ["direct", "cot"]  # 两种策略一起跑

# 测试数据
TEST_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag\2自制训练数据"
    r"\3证据链数据集\1-1dataset_split\test.csv"
)

# ===== 知识库配置 =====
# 使用 LiHua-World/data 目录作为知识库
KNOWLEDGE_BASE_DIR = Path(
    r"D:\3_python_project\3codex程序\MiniRAG-main3"
    r"\dataset\LiHua-World"
    r"\data"
)

MAX_DOCUMENTS = 500  # 使用前500条

# 输出根目录
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiment_results"
    / "step15_strategy_comparison"
)

# ===== 并行参数 =====
MAX_CONCURRENT = 20
PARALLEL_LOAD_WORKERS = 8
BATCH_ENCODE_SIZE = 32

# RAG参数
TOP_K = 5
MAX_OUTPUT_TOKENS = 2000
API_RETRIES = 6
RECENT_TIMINGS = 20
PROGRESS_INTERVAL = 10

FIELDNAMES = [
    "source_index",
    "input_sha256",
    "text",
    "gold_label",
    "full_response",
    "predicted_label",
    "retrieved_chunks",
    "status",
    "error",
    "attempts",
    "started_at",
    "finished_at",
    "elapsed_seconds",
    "model",
    "rag_mode",
    "strategy",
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


def extract_label(text: str) -> str:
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


# ---------------------------------------------------------------------------
# 知识库检索器 - 从 LiHua-World/data 加载文档
# ---------------------------------------------------------------------------

class KnowledgeBaseRetriever:
    """从 LiHua-World/data 目录加载文档并构建向量索引"""

    def __init__(self, data_dir: Path, max_docs: int = 700, parallel_workers: int = 8, use_gpu: bool = True):
        self.data_dir = data_dir
        self.max_docs = max_docs
        self.parallel_workers = parallel_workers
        self.use_gpu = use_gpu
        self.embeddings = None
        self.texts = []
        self.index = None
        self.embedding_model = None
        self.doc_sources = []

        print(f"\n📚 Loading knowledge base from: {data_dir}")
        print(f"   Max documents: {max_docs}")
        print(f"   Parallel workers: {parallel_workers}")
        print(f"   GPU enabled: {use_gpu}")

        self._load_embedding_model()
        self._load_documents_parallel()

        print(f"✅ Knowledge base loaded: {len(self.texts)} documents\n")

    def _load_embedding_model(self):
        print("  Loading embedding model...")
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        if self.use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    self.embedding_model = self.embedding_model.to('cuda')
                    print(f"  ✅ Using GPU: {torch.cuda.get_device_name(0)}")
                else:
                    print("  ⚠️  CUDA not available, using CPU")
            except ImportError:
                print("  ⚠️  PyTorch not installed, using CPU")
        else:
            print("  Using CPU mode")

    def _load_documents_parallel(self):
        """并行加载文档"""
        doc_files = self._collect_documents()

        if not doc_files:
            raise ValueError(f"No documents found in {self.data_dir}")

        print(f"  Found {len(doc_files)} documents, loading first {self.max_docs}...")

        all_chunks = []
        all_sources = []

        with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
            futures = []
            for doc_file in doc_files[:self.max_docs]:
                future = executor.submit(self._read_and_chunk_document, doc_file)
                futures.append((doc_file, future))

            for doc_file, future in futures:
                try:
                    chunks = future.result(timeout=30)
                    if chunks:
                        all_chunks.extend(chunks)
                        all_sources.extend([doc_file.name] * len(chunks))
                except Exception as e:
                    print(f"    ⚠️  Error loading {doc_file.name}: {e}")

        if not all_chunks:
            raise ValueError(f"No valid content found in {self.data_dir}")

        print(f"  Loaded {len(all_chunks)} chunks from {len(set(all_sources))} documents")

        print(f"  Generating embeddings for {len(all_chunks)} chunks...")
        all_embeddings = self._batch_encode(all_chunks)

        self.embeddings = np.array(all_embeddings, dtype=np.float32)
        self.texts = all_chunks
        self.doc_sources = all_sources

        print(f"  Building FAISS index...")
        if self.use_gpu and faiss.get_num_gpus() > 0:
            print(f"  ✅ Building GPU index on {faiss.get_num_gpus()} GPU(s)")
            cpu_index = faiss.IndexFlatIP(self.embeddings.shape[1])
            gpu_res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(gpu_res, 0, cpu_index)
            self.index.add(self.embeddings)
        else:
            print("  Using CPU index")
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)

        print(f"  ✅ Index built with {len(self.texts)} vectors, dim: {self.embeddings.shape[1]}")

    def _collect_documents(self) -> list[Path]:
        doc_files = []
        extensions = ['*.txt', '*.json', '*.jsonl', '*.csv', '*.md', '*.html', '*.xml']

        for ext in extensions:
            doc_files.extend(self.data_dir.glob(ext))

        for subdir in self.data_dir.iterdir():
            if subdir.is_dir():
                for ext in extensions:
                    doc_files.extend(subdir.glob(ext))

        return sorted(set(doc_files))

    def _read_and_chunk_document(self, file_path: Path) -> list[str]:
        try:
            content = self._read_document(file_path)
            if content and len(content.strip()) > 50:
                chunks = self._chunk_text(content, chunk_size=500)
                return chunks
        except Exception as e:
            print(f"    ⚠️  Error reading {file_path.name}: {e}")
        return []

    def _read_document(self, file_path: Path) -> str:
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                with file_path.open("r", encoding=encoding, errors="ignore") as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        return ""

    def _chunk_text(self, text: str, chunk_size: int = 500) -> list[str]:
        sentences = re.split(r'[。！？.!?]+', text)
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            words = len(sentence.split())
            if current_length + words > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0
            if words > 0:
                current_chunk.append(sentence)
                current_length += words

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def _batch_encode(self, texts: list[str]) -> list:
        all_embeddings = []

        for i in range(0, len(texts), BATCH_ENCODE_SIZE):
            batch = texts[i:i + BATCH_ENCODE_SIZE]
            embeddings = self.embedding_model.encode(
                batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=BATCH_ENCODE_SIZE
            )
            all_embeddings.extend(embeddings)

        return all_embeddings

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """检索相似文档"""
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.texts):
                results.append((self.texts[idx], float(distances[0][i])))

        return results


# ---------------------------------------------------------------------------
# Prompt构建函数
# ---------------------------------------------------------------------------

def build_prompt_direct(user_text: str, retrieved_chunks: list[tuple[str, float]]) -> str:
    """Direct策略：只输出分类结果，不生成推理过程"""
    context_parts = []
    for i, (chunk, score) in enumerate(retrieved_chunks, 1):
        display_chunk = chunk[:300] + "..." if len(chunk) > 300 else chunk
        context_parts.append(f"[Relevance: {score:.3f}]\n{display_chunk}")

    context = "\n\n---\n\n".join(context_parts)

    return f"""You are a mental health expert. Based on the retrieved knowledge and the user text, classify the depression severity.

RETRIEVED KNOWLEDGE:
{context}

USER TEXT:
{user_text}

Output format (only):
Category: [minimum | mild | moderate | severe]
"""


def build_prompt_cot(user_text: str, retrieved_chunks: list[tuple[str, float]]) -> str:
    """CoT策略：要求逐步推理，但不强制知识映射"""
    context_parts = []
    for i, (chunk, score) in enumerate(retrieved_chunks, 1):
        display_chunk = chunk[:300] + "..." if len(chunk) > 300 else chunk
        context_parts.append(f"[Relevance: {score:.3f}]\n{display_chunk}")

    context = "\n\n---\n\n".join(context_parts)

    return f"""You are a mental health expert. Based on the retrieved knowledge and the user text, classify the depression severity.

RETRIEVED KNOWLEDGE:
{context}

USER TEXT:
{user_text}

Think step by step about the symptoms and severity level, then output your answer.

Output format:
Reasoning: [your step-by-step reasoning]
Category: [minimum | mild | moderate | severe]
"""


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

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


def load_checkpoints(output_csv: Path) -> dict[int, dict[str, str]]:
    if not output_csv.is_file():
        return {}
    with output_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return {
            int(row["source_index"]): row
            for row in reader
            if row.get("source_index", "").isdigit()
        }


def save_checkpoints(results: dict[int, dict[str, str]], output_csv: Path) -> None:
    with _checkpoint_lock:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_csv.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            for source_index in sorted(results):
                writer.writerow(results[source_index])
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, output_csv)


async def make_completion(pool: APIClientPool, prompt: str, **kwargs: Any) -> str:
    messages = [{"role": "user", "content": prompt}]

    last_error: Exception | None = None
    for attempt in range(1, API_RETRIES + 1):
        try:
            response = await pool.next().chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0,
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
                print(f"  API attempt {attempt}/{API_RETRIES} failed: {exc}", flush=True)
                await asyncio.sleep(delay)
    raise RuntimeError(f"API failed after {API_RETRIES} attempts: {last_error}")


# ============================================================
# 【核心】并行处理单个测试样本（单个策略）
# ============================================================

async def process_single_item(
        semaphore: asyncio.Semaphore,
        pool: APIClientPool,
        retriever: KnowledgeBaseRetriever,
        source_index: int,
        row: dict[str, str],
        results: dict[int, dict[str, str]],
        recent_times: deque[float],
        times_lock: threading.Lock,
        strategy: str,
        output_csv: Path,
) -> None:
    async with semaphore:
        started_at = utc_now()
        started = time.perf_counter()
        previous = results.get(source_index, {})
        attempts = int(previous.get("attempts", "0") or 0) + 1

        print(f"\n[{source_index:3d}] 🔄 {strategy.upper()} Strategy...", flush=True)

        try:
            if not row["text"]:
                raise ValueError("The input text is empty")

            # 1. 从知识库检索
            retrieved_chunks = retriever.retrieve(row["text"], top_k=TOP_K)

            retrieved_text = "\n".join([
                f"[Score: {score:.3f}] {chunk[:200]}..."
                for chunk, score in retrieved_chunks
            ])

            # 2. 根据策略选择Prompt
            if strategy == "direct":
                prompt = build_prompt_direct(row["text"], retrieved_chunks)
            else:  # cot
                prompt = build_prompt_cot(row["text"], retrieved_chunks)

            # 3. 调用LLM API
            full_response = await make_completion(pool, prompt)

            # 4. 提取标签
            predicted_label = extract_label(full_response)

            status = "success"
            error = ""
            print(f"[{source_index:3d}] ✅ Done! Predicted: {predicted_label}", flush=True)

        except Exception as exc:
            full_response = ""
            retrieved_text = ""
            predicted_label = "unknown"
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            print(f"[{source_index:3d}] ❌ Failed: {error}", flush=True)

        elapsed = time.perf_counter() - started
        finished_at = utc_now()

        results[source_index] = {
            "source_index": str(source_index),
            "input_sha256": text_hash(row["text"]),
            "text": row["text"],
            "gold_label": row["gold_label"],
            "full_response": full_response,
            "predicted_label": predicted_label,
            "retrieved_chunks": retrieved_text,
            "status": status,
            "error": error,
            "attempts": str(attempts),
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": f"{elapsed:.3f}",
            "model": MODEL_NAME,
            "rag_mode": "rag",
            "strategy": strategy,
        }
        save_checkpoints(results, output_csv)

        if status == "success":
            with times_lock:
                recent_times.append(elapsed)


# ============================================================
# 运行单个策略
# ============================================================

async def run_strategy(strategy: str) -> dict:
    """运行单个策略"""

    output_csv = OUTPUT_ROOT / strategy / "test_predictions.csv"

    print("\n" + "=" * 80)
    print(f"📌 Running Strategy: {strategy.upper()}")
    print("=" * 80)
    print(f"  Output: {output_csv}")
    print("=" * 80)

    rows = read_test_rows()
    results = load_checkpoints(output_csv)
    keys = load_api_keys()

    print(f"\n📊 配置信息:")
    print(f"  - Test rows: {len(rows)}")
    print(f"  - Already completed: {len(results)}")
    print(f"  - API keys: {len(keys)}")
    print(f"  - Top-K: {TOP_K}")
    print(f"  - Max concurrent: {MAX_CONCURRENT}")

    # 加载知识库（只加载一次）
    retriever = KnowledgeBaseRetriever(
        KNOWLEDGE_BASE_DIR,
        max_docs=MAX_DOCUMENTS,
        parallel_workers=PARALLEL_LOAD_WORKERS,
        use_gpu=True
    )

    pool = APIClientPool(keys)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    times_lock = threading.Lock()

    # 确定待处理样本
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
    print(f"\n📋 待处理: {total_pending} 个样本 (已跳过: {skipped})")

    if total_pending == 0:
        print(f"\n✅ 所有样本已处理完成！")
        return results

    recent_times: deque[float] = deque(maxlen=RECENT_TIMINGS)
    for row in results.values():
        try:
            if row.get("status") == "success":
                recent_times.append(float(row.get("elapsed_seconds", "0")))
        except ValueError:
            pass

    start_time = time.perf_counter()

    print(f"\n🚀 开始并行处理 {total_pending} 个样本...\n")

    tasks = []
    for source_index, row in pending:
        task = asyncio.create_task(
            process_single_item(
                semaphore, pool, retriever,
                source_index, row, results, recent_times, times_lock,
                strategy, output_csv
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
            print(f"📈 进度: {completed}/{total_pending} ({100 * completed // total_pending if total_pending else 0}%)")

            if recent_times and completed > 0:
                avg_time = sum(recent_times) / len(recent_times)
                eta = avg_time * remaining
                print(f"⏱️  平均耗时: {format_duration(avg_time)} | 剩余: {format_duration(eta)}")

            successes = sum(1 for r in results.values() if r.get("status") == "success")
            failures = sum(1 for r in results.values() if r.get("status") == "failed")
            print(f"✅ 成功: {successes} | ❌ 失败: {failures}")
            print(f"{'=' * 60}\n", flush=True)

            await asyncio.sleep(PROGRESS_INTERVAL)

    reporter = asyncio.create_task(progress_reporter())

    await asyncio.gather(*tasks, return_exceptions=True)
    reporter.cancel()

    # 最终统计
    total_time = time.perf_counter() - start_time
    successes = sum(1 for r in results.values() if r.get("status") == "success")
    failures = sum(1 for r in results.values() if r.get("status") == "failed")

    label_counts = {}
    for r in results.values():
        if r.get("status") == "success":
            label = r.get("predicted_label", "unknown")
            label_counts[label] = label_counts.get(label, 0) + 1

    print(f"\n{'=' * 60}")
    print(f"🎉 完成! - {strategy.upper()} Strategy")
    print(f"{'=' * 60}")
    print(f"📊 总样本: {len(rows)}")
    print(f"✅ 成功: {successes}")
    print(f"❌ 失败: {failures}")
    print(f"⏱️  总耗时: {format_duration(total_time)}")
    print(f"\n📈 预测标签分布:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")
    print(f"\n📁 结果保存至: {output_csv}")
    print(f"{'=' * 60}")

    return results


# ============================================================
# 主函数 - 依次运行所有策略
# ============================================================

async def run_all_strategies() -> None:
    print("=" * 80)
    print("RAG + Multiple Reasoning Strategies - DeepSeek-v4-flash")
    print("=" * 80)
    print(f"📌 策略列表: {STRATEGIES}")
    print(f"📌 模型: {MODEL_NAME}")
    print(f"📌 知识库: {KNOWLEDGE_BASE_DIR}")
    print("=" * 80)

    if not KNOWLEDGE_BASE_DIR.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {KNOWLEDGE_BASE_DIR}")

    all_results = {}

    for i, strategy in enumerate(STRATEGIES, 1):
        print(f"\n\n{'#' * 80}")
        print(f"# 策略 {i}/{len(STRATEGIES)}: {strategy.upper()}")
        print(f"{'#' * 80}")

        try:
            results = await run_strategy(strategy)
            all_results[strategy] = results
        except Exception as e:
            print(f"\n❌ 策略 {strategy} 运行失败: {e}")
            continue

    # 打印总结
    print("\n\n" + "=" * 80)
    print("📊 所有策略运行完成!")
    print("=" * 80)
    print(f"成功运行: {len(all_results)}/{len(STRATEGIES)} 个策略")
    for strategy in all_results.keys():
        results = all_results[strategy]
        successes = sum(1 for r in results.values() if r.get("status") == "success")
        failures = sum(1 for r in results.values() if r.get("status") == "failed")
        print(f"  ✅ {strategy.upper()}: {successes} 成功, {failures} 失败")
    print(f"\n📁 结果保存在: {OUTPUT_ROOT}")
    print("=" * 80)


if __name__ == "__main__":
    try:
        asyncio.run(run_all_strategies())
    except KeyboardInterrupt:
        print("\n\n⚠️ 中断! 已完成的结果已保存。")
        print("重新运行将从断点继续。")
    except Exception as e:
        print(f"\n\n❌ 致命错误: {e}")
