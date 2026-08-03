# API keys removed before publishing. Add your own API key locally or use environment variables.
"""
Multi-Model Vector RAG - Support multiple models in one script.
Run all models sequentially or in parallel.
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
# Configuration - 支持多个模型
# ---------------------------------------------------------------------------

# ===== 模型配置 =====
MODEL_CONFIGS = {
    "gpt-4o-mini": {
        "model_name": "gpt-4o-mini",
        "api_base": "https://aicvw.com/v1",
        "temperature": 0.1,
        "max_tokens": 2000
    },
    "gemini-3.5-flash-lite": {
        "model_name": "gemini-3.5-flash-lite",
        "api_base": "https://aicvw.com/v1",
        "temperature": 0,
        "max_tokens": 1200
    },
    "deepseek-v4-flash": {
        "model_name": "deepseek-v4-flash",
        "api_base": "https://aicvw.com/v1",
        "temperature": 0,
        "max_tokens": 1200
    },
    "qwen3.5-plus": {
        "model_name": "qwen3.5-plus",
        "api_base": "https://aicvw.com/v1",
        "temperature": 0,
        "max_tokens": 1200
    }
}

# ===== 选择要运行的模型 =====
# 方式1: 运行所有模型
# ACTIVE_MODELS = list(MODEL_CONFIGS.keys())

# 方式2: 只运行指定的模型（取消注释）
ACTIVE_MODELS = ["gemini-3.5-flash-lite", "deepseek-v4-flash", "qwen3.5-plus"]

# 方式3: 只运行单个模型
# ACTIVE_MODELS = ["gpt-4o-mini"]

# 测试数据（所有模型共用）
TEST_CSV = Path(
    r"D:\3_python_project\2new_computer\26minirag\2自制训练数据"
    r"\3证据链数据集\1-1dataset_split\test.csv"
)

# ===== 知识库配置（所有模型共用） =====
KNOWLEDGE_BASE_DIR = Path(
    r"D:\3_python_project\3codex程序\MiniRAG-main3"
    r"\dataset\LiHua-World"
    r"\data"
)
MAX_DOCUMENTS = 500

# ===== 并行参数 =====
MAX_CONCURRENT = 20
PARALLEL_LOAD_WORKERS = 8
BATCH_ENCODE_SIZE = 32

# RAG参数（所有模型共用）
TOP_K = 5
API_RETRIES = 6
RECENT_TIMINGS = 20
PROGRESS_INTERVAL = 5

# 输出根目录
OUTPUT_ROOT = PROJECT_ROOT / "experiment_results" / "step14_rag"

# 字段定义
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
# 知识库检索器（所有模型共用）
# ---------------------------------------------------------------------------

class KnowledgeBaseRetriever:
    """从 LiHua-World/data 目录加载文档并构建向量索引"""

    def __init__(self, data_dir: Path, max_docs: int = 500, parallel_workers: int = 8, use_gpu: bool = True):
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
        """检索相似文档（单次查询）"""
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
        ]
    keys = [k.strip() for k in keys if k and k.strip()]
    if not keys:
        raise RuntimeError("API Key is not configured.")
    return list(dict.fromkeys(keys))


class APIClientPool:
    def __init__(self, keys: list[str], api_base: str) -> None:
        self._clients = [AsyncOpenAI(api_key=key, base_url=api_base, max_retries=0) for key in keys]
        self._index = 0
        self._lock = threading.Lock()

    def next(self) -> AsyncOpenAI:
        with self._lock:
            client = self._clients[self._index]
            self._index = (self._index + 1) % len(self._clients)
            return client


def read_test_rows(test_csv: Path) -> list[dict[str, str]]:
    if not test_csv.is_file():
        raise FileNotFoundError(f"Test CSV was not found: {test_csv}")
    with test_csv.open("r", encoding="utf-8-sig", newline="") as file:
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


def build_prompt(user_text: str, retrieved_chunks: list[tuple[str, float]]) -> str:
    context_parts = []
    for i, (chunk, score) in enumerate(retrieved_chunks, 1):
        display_chunk = chunk[:300] + "..." if len(chunk) > 300 else chunk
        context_parts.append(f"[Relevance: {score:.3f}]\n{display_chunk}")

    context = "\n\n---\n\n".join(context_parts)

    return f"""You are a clinical psychologist specialized in depression severity assessment.

Based on the patient's description AND the relevant medical knowledge retrieved below,
classify the severity of depression.

RETRIEVED KNOWLEDGE (from medical database):
{context}

PATIENT DESCRIPTION:
{user_text}

Task:
1. Analyze the patient's symptoms in relation to the retrieved knowledge
2. Classify depression severity as: minimum, mild, moderate, or severe
3. Provide a brief justification

Output format (exactly):
Category: [minimum | mild | moderate | severe]
Explanation: [your reasoning based on evidence]
"""


async def make_completion(pool: APIClientPool, prompt: str, model_name: str, **kwargs: Any) -> str:
    messages = [{"role": "user", "content": prompt}]

    last_error: Exception | None = None
    for attempt in range(1, API_RETRIES + 1):
        try:
            response = await pool.next().chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=kwargs.get("temperature", 0.1),
                max_tokens=int(kwargs.get("max_tokens", 2000)),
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
# 【核心】并行处理单个测试样本（支持多模型）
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
        output_csv: Path,
        model_name: str,
        temperature: float,
        max_tokens: int,
) -> None:
    """处理单个测试样本 - 支持高并发和多模型"""
    async with semaphore:
        started_at = utc_now()
        started = time.perf_counter()
        previous = results.get(source_index, {})
        attempts = int(previous.get("attempts", "0") or 0) + 1

        print(f"\n[{source_index:3d}] 🔄 Processing with {model_name}...", flush=True)

        try:
            if not row["text"]:
                raise ValueError("The input text is empty")

            # 1. 从知识库检索
            retrieved_chunks = retriever.retrieve(row["text"], top_k=TOP_K)

            retrieved_text = "\n".join([
                f"[Score: {score:.3f}] {chunk[:200]}..."
                for chunk, score in retrieved_chunks
            ])

            # 2. 构建RAG提示词
            prompt = build_prompt(row["text"], retrieved_chunks)

            # 3. 调用LLM API
            full_response = await make_completion(
                pool, prompt, model_name,
                temperature=temperature,
                max_tokens=max_tokens
            )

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
            "model": model_name,
            "rag_mode": "knowledge_base_rag",
        }
        save_checkpoints(results, output_csv)

        if status == "success":
            with times_lock:
                recent_times.append(elapsed)


# ============================================================
# 单模型运行函数
# ============================================================

async def run_single_model(
        model_key: str,
        model_config: dict,
        test_csv: Path,
        knowledge_base_dir: Path,
        output_root: Path,
        max_documents: int = 500,
        max_concurrent: int = 20,
) -> dict:
    """运行单个模型的RAG处理"""

    model_name = model_config["model_name"]
    api_base = model_config["api_base"]
    temperature = model_config.get("temperature", 0.1)
    max_tokens = model_config.get("max_tokens", 2000)

    output_csv = output_root / model_name / "test_predictions.csv"

    print("\n" + "=" * 80)
    print(f"🚀 RUNNING MODEL: {model_name}")
    print("=" * 80)
    print(f"  API Base: {api_base}")
    print(f"  Temperature: {temperature}")
    print(f"  Max Tokens: {max_tokens}")
    print(f"  Output: {output_csv}")
    print("=" * 80)

    rows = read_test_rows(test_csv)
    results = load_checkpoints(output_csv)
    keys = load_api_keys()

    print(f"\n📊 配置信息:")
    print(f"  - Test rows: {len(rows)}")
    print(f"  - Already completed: {len(results)}")
    print(f"  - API keys: {len(keys)}")
    print(f"  - Max concurrent: {max_concurrent}")

    # 加载知识库（只加载一次，所有模型共用）
    retriever = KnowledgeBaseRetriever(
        knowledge_base_dir,
        max_documents,
        PARALLEL_LOAD_WORKERS,
        use_gpu=True
    )

    pool = APIClientPool(keys, api_base)
    semaphore = asyncio.Semaphore(max_concurrent)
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

    recent_times: deque[float] = deque(maxlen=RECENT_TIMINGS)
    for row in results.values():
        try:
            if row.get("status") == "success":
                recent_times.append(float(row.get("elapsed_seconds", "0")))
        except ValueError:
            pass

    if total_pending == 0:
        print(f"\n✅ 所有样本已处理完成！")
        return results

    start_time = time.perf_counter()

    # 创建所有任务
    print(f"\n🚀 开始并行处理 {total_pending} 个样本...\n")

    tasks = []
    for source_index, row in pending:
        task = asyncio.create_task(
            process_single_item(
                semaphore, pool, retriever,
                source_index, row, results, recent_times, times_lock,
                output_csv, model_name, temperature, max_tokens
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

    # 等待所有任务完成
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
    print(f"🎉 完成! - {model_name}")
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
# 主函数 - 运行所有模型
# ============================================================

async def run_all_models():
    """运行所有配置的模型"""

    print("=" * 80)
    print("🔥 MULTI-MODEL VECTOR RAG")
    print("=" * 80)
    print(f"📌 将运行 {len(ACTIVE_MODELS)} 个模型:")
    for model in ACTIVE_MODELS:
        print(f"   - {model}")
    print("=" * 80)

    # 检查知识库目录
    if not KNOWLEDGE_BASE_DIR.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {KNOWLEDGE_BASE_DIR}")

    all_results = {}

    # 依次运行每个模型
    for i, model_key in enumerate(ACTIVE_MODELS, 1):
        print(f"\n\n{'#' * 80}")
        print(f"# 模型 {i}/{len(ACTIVE_MODELS)}: {model_key}")
        print(f"{'#' * 80}")

        model_config = MODEL_CONFIGS[model_key]

        try:
            results = await run_single_model(
                model_key=model_key,
                model_config=model_config,
                test_csv=TEST_CSV,
                knowledge_base_dir=KNOWLEDGE_BASE_DIR,
                output_root=OUTPUT_ROOT,
                max_documents=MAX_DOCUMENTS,
                max_concurrent=MAX_CONCURRENT,
            )
            all_results[model_key] = results
        except Exception as e:
            print(f"\n❌ 模型 {model_key} 运行失败: {e}")
            continue

    # 打印总结
    print("\n\n" + "=" * 80)
    print("📊 所有模型运行完成!")
    print("=" * 80)
    print(f"成功运行: {len(all_results)}/{len(ACTIVE_MODELS)} 个模型")
    for model_key in all_results.keys():
        results = all_results[model_key]
        successes = sum(1 for r in results.values() if r.get("status") == "success")
        failures = sum(1 for r in results.values() if r.get("status") == "failed")
        print(f"  ✅ {model_key}: {successes} 成功, {failures} 失败")
    print(f"\n📁 结果保存在: {OUTPUT_ROOT}")
    print("=" * 80)


if __name__ == "__main__":
    try:
        asyncio.run(run_all_models())
    except KeyboardInterrupt:
        print("\n\n⚠️ 中断! 已完成的结果已保存。")
        print("重新运行将从断点继续。")
    except Exception as e:
        print(f"\n\n❌ 致命错误: {e}")
