"""
MiniRAG Step0-9: use an OpenAI-compatible API to build an isolated index.

Important design choices:
1. API keys come from environment variables, never from source code.
2. Every model/run uses its own working directory.
3. Knowledge-set files are parsed into individual posts before insertion.
4. The LLM callback is asynchronous and preserves system/history messages.
5. MiniRAG's own document status and LLM cache are used; no external pickle
   cache is used.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_BASE_URL = "https://aicvw.com/v1"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

MODEL_CHOICES = (
    "gpt-4o-mini",
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "gpt-3.5-turbo",
    "deepseek-v4-flash",
    "qwen3.5-plus",
    "gemini-3.5-flash-lite"
)

POST_PATTERN = re.compile(
    r"(?ms)^={20,}\s*\r?\n"
    r"Post ID:\s*(\d+)\s*\r?\n"
    r"Label:\s*([^\r\n]+)\s*\r?\n"
    r"^={20,}\s*\r?\n"
    r"(.*?)"
    r"(?=^={20,}\s*\r?\nPost ID:|\Z)"
)


@dataclass(frozen=True)
class KnowledgeDocument:
    source: str
    document_id: str
    content: str


class APIKeyManager:
    """Thread-safe round-robin API key selector."""

    def __init__(self, api_keys: list[str]):
        if not api_keys:
            raise ValueError("No API keys were provided")
        self._keys = api_keys
        self._disabled: set[str] = set()
        self._index = 0
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        return len(self._keys)

    def next_key(self) -> str:
        with self._lock:
            for _ in range(len(self._keys)):
                key = self._keys[self._index]
                self._index = (self._index + 1) % len(self._keys)
                if key not in self._disabled:
                    return key

            raise RuntimeError("All API keys have been disabled by authentication errors")

    def disable(self, key: str) -> None:
        with self._lock:
            self._disabled.add(key)


def load_api_keys() -> list[str]:
    """Read one or more keys from AICVW_API_KEYS or AICVW_API_KEY."""

    raw = os.getenv("AICVW_API_KEYS", "").strip()
    if not raw:
        raw = os.getenv("AICVW_API_KEY", "").strip()

    keys = [item.strip() for item in re.split(r"[,;\r\n]+", raw) if item.strip()]
    return list(dict.fromkeys(keys))


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "unnamed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_txt_files(data_path: Path) -> list[Path]:
    return sorted(path for path in data_path.rglob("*.txt") if path.is_file())


def parse_knowledge_file(path: Path, data_root: Path) -> list[KnowledgeDocument]:
    """Parse a knowledge-set TXT into posts; keep ordinary TXT as one document."""

    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []

    relative_source = path.relative_to(data_root).as_posix()
    matches = list(POST_PATTERN.finditer(text))

    if not matches:
        return [
            KnowledgeDocument(
                source=relative_source,
                document_id=f"file:{relative_source}",
                content=f"Source: {relative_source}\n\n{text}",
            )
        ]

    documents: list[KnowledgeDocument] = []
    for match in matches:
        post_id = match.group(1).strip()
        label = match.group(2).strip()
        body = match.group(3).strip()
        if not body:
            continue

        documents.append(
            KnowledgeDocument(
                source=relative_source,
                document_id=f"{relative_source}#post-{post_id}",
                content=(
                    f"Source: {relative_source}\n"
                    f"Post ID: {post_id}\n"
                    f"Label: {label}\n\n"
                    f"{body}"
                ),
            )
        )

    return documents


def load_documents(data_path: Path) -> tuple[list[Path], list[KnowledgeDocument]]:
    txt_files = find_txt_files(data_path)
    documents: list[KnowledgeDocument] = []

    for path in txt_files:
        documents.extend(parse_knowledge_file(path, data_path))

    return txt_files, documents


def corpus_manifest(data_path: Path, txt_files: list[Path]) -> dict[str, Any]:
    files = [
        {
            "path": path.relative_to(data_path).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in txt_files
    ]
    serialized = json.dumps(files, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {
        "data_path": str(data_path.resolve()),
        "files": files,
        "corpus_sha256": hashlib.sha256(serialized).hexdigest(),
    }


def prepare_run_directory(
    working_dir: Path,
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Prevent accidental reuse with another corpus or model configuration."""

    metadata_path = working_dir / "step0_9_run.json"
    working_dir.mkdir(parents=True, exist_ok=True)

    expected = {
        "manifest": manifest,
        "config": config,
    }

    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing.get("manifest", {}).get("corpus_sha256") != manifest["corpus_sha256"]:
            raise RuntimeError(
                "The working directory belongs to a different corpus. "
                "Use a new --run-name or --working-root; do not mix indexes."
            )
        if existing.get("config") != config:
            raise RuntimeError(
                "The working directory was created with different model/chunk settings. "
                "Use a new --run-name or --working-root."
            )
        return

    existing_items = [item for item in working_dir.iterdir() if item.name != metadata_path.name]
    if existing_items:
        raise RuntimeError(
            f"Working directory is not empty and has no Step0-9 metadata: {working_dir}. "
            "Use an empty directory or a new --run-name."
        )

    expected["created_at"] = datetime.now().astimezone().isoformat()
    metadata_path.write_text(
        json.dumps(expected, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build an isolated MiniRAG index with an OpenAI-compatible API"
    )
    parser.add_argument("--model", choices=MODEL_CHOICES, default="gpt-4o-mini")
    parser.add_argument("--api-base", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "LiHua-World" / "data",
    )
    parser.add_argument(
        "--working-root",
        type=Path,
        default=PROJECT_ROOT / "working_dir_step0_9",
    )
    parser.add_argument("--run-name", default="full")
    parser.add_argument(
        "--query-path",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "LiHua-World" / "qa" / "query_set.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results_step0_9",
    )
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-max-tokens", type=int, default=1000)
    parser.add_argument("--model-context-tokens", type=int, default=32768)
    parser.add_argument("--max-output-tokens", type=int, default=1200)
    parser.add_argument("--chunk-tokens", type=int, default=800)
    parser.add_argument("--chunk-overlap-tokens", type=int, default=100)
    parser.add_argument("--llm-concurrency", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--max-documents",
        type=int,
        default=0,
        help="0 means all documents; use 10 or 100 for a smoke test",
    )
    parser.add_argument(
        "--start-document",
        type=int,
        default=0,
        help="Start index for incremental document building",
    )
    parser.add_argument("--query-mode", choices=["mini", "light", "naive"], default="mini")

    parser.add_argument(
        "--skip-query",
        action="store_true"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Allow incremental resume on inherited checkpoint"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only check configuration without running MiniRAG"
    )

    return parser


def main() -> None:
    args = build_argument_parser().parse_args()

    data_path = args.data_path.resolve()
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {data_path}")

    txt_files, documents = load_documents(data_path)
    if not txt_files:
        raise FileNotFoundError(f"No TXT files were found under: {data_path}")
    if not documents:
        raise RuntimeError("TXT files were found, but no non-empty documents were parsed")

    if args.max_documents < 0:
        raise ValueError("--max-documents cannot be negative")
    if args.start_document < 0:
        raise ValueError("--start-document cannot be negative")

    if args.max_documents:
        documents = documents[
            args.start_document:
            args.start_document + args.max_documents
        ]

    model_dir_name = safe_name(args.model)
    run_dir_name = safe_name(args.run_name)
    working_dir = (args.working_root / model_dir_name / run_dir_name).resolve()
    output_path = (
        args.output_root / f"{model_dir_name}__{run_dir_name}__{args.query_mode}.csv"
    ).resolve()

    manifest = corpus_manifest(data_path, txt_files)
    config = {
        "model": args.model,
        "api_base": args.api_base,
        "embedding_model": args.embedding_model,
        "embedding_max_tokens": args.embedding_max_tokens,
        "model_context_tokens": args.model_context_tokens,
        "max_output_tokens": args.max_output_tokens,
        "chunk_tokens": args.chunk_tokens,
        "chunk_overlap_tokens": args.chunk_overlap_tokens,
        "llm_concurrency": args.llm_concurrency,
        "temperature": args.temperature,
    }

    print("=" * 72)
    print("MiniRAG Step0-9")
    print(f"Model:          {args.model}")
    print(f"Data path:      {data_path}")
    print(f"TXT files:      {len(txt_files)}")
    print(f"Parsed docs:    {len(documents)}")
    print(f"Working dir:    {working_dir}")
    print(f"Query mode:     {args.query_mode}")
    print(f"LLM concurrency:{args.llm_concurrency}")
    print("=" * 72)

    if args.dry_run:
        print("Dry run complete; no model or API was loaded.")
        return

    try:
        import pandas as pd
        from openai import AsyncOpenAI
        from tqdm import tqdm
        from transformers import AutoModel, AutoTokenizer

        from minirag import MiniRAG
        from minirag.base import QueryParam
        from minirag.llm import hf_embed
        from minirag.utils import EmbeddingFunc
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Missing Python dependency: {exc.name}. "
            "Run this script with the PyCharm interpreter where MiniRAG dependencies are installed."
        ) from exc

    api_keys = load_api_keys()
    if not api_keys:
        raise RuntimeError(
            "Set AICVW_API_KEYS (comma-separated) or AICVW_API_KEY before running."
        )

    if args.resume:

        print(
            "Resume mode: using inherited MiniRAG index"
        )

        if not working_dir.exists():
            raise RuntimeError(
                "Resume directory does not exist"
            )

    else:

        prepare_run_directory(
            working_dir,
            manifest,
            config
        )


    api_key_manager = APIKeyManager(api_keys)

    async def api_complete(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        max_tokens = int(kwargs.get("max_tokens", args.max_output_tokens))
        last_error: Exception | None = None

        for attempt in range(args.max_retries):
            api_key = api_key_manager.next_key()
            try:
                client = AsyncOpenAI(
                    api_key=api_key,
                    base_url=args.api_base,
                    timeout=120.0,
                    max_retries=0,
                )
                response = await client.chat.completions.create(
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature,
                    max_tokens=max_tokens,

                    extra_body={
                        "enable_thinking": False
                    }
                )

                message = response.choices[0].message

                content = message.content

                if not content:
                    content = getattr(
                        message,
                        "reasoning_content",
                        ""
                    )

                if not content or not content.strip():
                    raise RuntimeError(
                        "API returned empty content"
                    )
                if not content or not content.strip():
                    raise RuntimeError("API returned empty content")
                return content
            except Exception as exc:
                last_error = exc
                error_text = str(exc)
                lowered = error_text.lower()
                if "401" in error_text or "403" in error_text or "invalid_api_key" in lowered:
                    api_key_manager.disable(api_key)

                if attempt + 1 < args.max_retries:
                    delay = min(2**attempt, 16)
                    print(
                        f"API attempt {attempt + 1}/{args.max_retries} failed; "
                        f"retrying in {delay}s: {error_text[:120]}"
                    )
                    await asyncio.sleep(delay)

        raise RuntimeError(f"API failed after {args.max_retries} attempts: {last_error}")

    async def test_api() -> None:
        result = await api_complete("Reply with exactly: OK", max_tokens=8)
        print(f"API test succeeded: {result[:40]!r}; keys loaded: {api_key_manager.count}")

    asyncio.run(test_api())

    print(f"Loading embedding model: {args.embedding_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.embedding_model)
    embed_model = AutoModel.from_pretrained(args.embedding_model)
    embed_model.eval()

    rag = MiniRAG(
        working_dir=str(working_dir),
        llm_model_func=api_complete,
        llm_model_name=args.model,
        llm_model_max_token_size=args.model_context_tokens,
        llm_model_max_async=args.llm_concurrency,
        chunk_token_size=args.chunk_tokens,
        chunk_overlap_token_size=args.chunk_overlap_tokens,
        enable_llm_cache=True,
        embedding_func=EmbeddingFunc(
            embedding_dim=384,
            max_token_size=args.embedding_max_tokens,
            func=lambda texts: hf_embed(
                texts,
                tokenizer=tokenizer,
                embed_model=embed_model,
            ),
        ),
    )

    failures: list[dict[str, str]] = []
    for document in tqdm(documents, desc="Indexing documents"):
        try:
            # MiniRAG returns None on success. Success is defined as no exception.
            rag.insert(document.content)
        except Exception as exc:
            failures.append(
                {
                    "document_id": document.document_id,
                    "source": document.source,
                    "error": str(exc),
                }
            )
            print(f"\nFailed: {document.document_id}: {str(exc)[:160]}")

    failure_path = working_dir / "step0_9_failures.json"
    failure_path.write_text(
        json.dumps(failures, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    success_count = len(documents) - len(failures)
    print(f"Indexing finished: {success_count}/{len(documents)} succeeded")
    if failures:
        print(f"Failure report: {failure_path}")

    if args.skip_query:
        print("Query stage skipped.")
        return

    query_path = args.query_path.resolve()
    if not query_path.is_file():
        print(f"Query file not found; query stage skipped: {query_path}")
        return

    query_df = pd.read_csv(query_path, encoding="utf-8-sig")
    query_column = next(
        (name for name in ("query", "question", "text", "问题", "Question") if name in query_df.columns),
        None,
    )
    if query_column is None:
        raise ValueError(
            f"No query column found. Available columns: {query_df.columns.tolist()}"
        )

    answers: list[str] = []
    errors: list[str] = []
    query_param = QueryParam(mode=args.query_mode)

    for value in tqdm(query_df[query_column], desc="Running queries"):
        query = "" if pd.isna(value) else str(value).strip()
        if not query:
            answers.append("")
            errors.append("empty query")
            continue

        try:
            answers.append(rag.query(query, param=query_param))
            errors.append("")
        except Exception as exc:
            answers.append("")
            errors.append(str(exc))

    result_df = query_df.copy()
    result_df["model"] = args.model
    result_df["rag_mode"] = args.query_mode
    result_df["answer"] = answers
    result_df["error"] = errors

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Query results saved to: {output_path}")


if __name__ == "__main__":
    main()
