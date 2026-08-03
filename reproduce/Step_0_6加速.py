"""
MiniRAG 索引脚本 - 完整优化版 (修复参数兼容问题)
"""

import sys
import os
import time
import pickle
import asyncio
from tqdm import tqdm
import aiohttp
import requests
import argparse
import pandas as pd

# ===== 添加 Hugging Face 镜像 =====
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minirag import MiniRAG
from minirag.llm import hf_embed
from minirag.utils import EmbeddingFunc
from transformers import AutoModel, AutoTokenizer

# ===== Ollama 配置 =====
OLLAMA_MODEL = "qwen2.5:latest"
OLLAMA_URL = "http://localhost:11434"

# ===== 默认配置 =====
DEFAULT_CONFIG = {
    "batch_size": 10,
    "batch_delay": 0.5,
    "max_retries": 3,
    "retry_delay": 2.0,
    "max_tokens": 300,
    "embedding_dim": 384,
    "max_embed_token": 500,
    "enable_cache": True,
    "cache_dir": "./cache",
    "parallel_workers": 1,
    "skip_query": False,
    "mode": "fast",
}


async def ollama_complete(prompt, **kwargs):
    """异步调用 Ollama API"""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    f"{OLLAMA_URL}/api/generate",
                    json={
                        "model": OLLAMA_MODEL,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "num_predict": kwargs.get("max_tokens", 500),
                            "temperature": 0.7
                        }
                    },
                    timeout=aiohttp.ClientTimeout(total=120)
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    return result.get("response", "")
                return f"错误: {response.status}"
    except Exception as e:
        return f"失败: {e}"


def get_args():
    parser = argparse.ArgumentParser(description="MiniRAG 索引脚本 - 优化版")

    # 路径参数
    parser.add_argument("--outputpath", type=str, default="./results.csv")
    parser.add_argument("--workingdir", type=str, default="./LiHua-World")
    parser.add_argument("--datapath", type=str,
                        default=r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\data")
    parser.add_argument("--querypath", type=str,
                        default=r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\qa\metadata.csv")

    # 性能参数
    parser.add_argument("--batch_size", type=int, default=10,
                        help="每批处理的文件数")
    parser.add_argument("--batch_delay", type=float, default=0.5,
                        help="批次间延迟秒数")
    parser.add_argument("--max_retries", type=int, default=3,
                        help="失败重试次数")

    # RAG参数
    parser.add_argument("--max_tokens", type=int, default=300,
                        help="LLM最大生成token数")

    # 功能开关
    parser.add_argument("--enable_cache", action="store_true", default=True,
                        help="启用缓存")
    parser.add_argument("--skip_query", action="store_true",
                        help="跳过查询")

    # 模式选择
    parser.add_argument("--mode", type=str, default="fast",
                        choices=["fast", "balanced", "accurate"],
                        help="运行模式: fast(快速), balanced(平衡), accurate(精确)")

    args = parser.parse_args()
    return args


def get_mode_config(mode):
    """根据模式返回配置"""
    if mode == "fast":
        return {
            "max_tokens": 100,
            "max_embed_token": 200,
            "batch_size": 20,
            "batch_delay": 0.2,
        }
    elif mode == "balanced":
        return {
            "max_tokens": 300,
            "max_embed_token": 500,
            "batch_size": 10,
            "batch_delay": 0.5,
        }
    else:  # accurate
        return {
            "max_tokens": 500,
            "max_embed_token": 1000,
            "batch_size": 5,
            "batch_delay": 1.0,
        }


def find_txt_files(root_path):
    """查找所有txt文件"""
    txt_files = []
    if not os.path.exists(root_path):
        print(f"❌ 路径不存在: {root_path}")
        return txt_files

    for root, dirs, files in os.walk(root_path):
        for file in files:
            if file.endswith(".txt"):
                txt_files.append(os.path.join(root, file))

    return sorted(txt_files)


def get_file_hash(filepath):
    """获取文件哈希用于缓存"""
    import hashlib
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()[:16]


def process_file_with_cache(rag, filepath, cache_dir, enable_cache=True):
    """带缓存的文档处理"""
    if not enable_cache:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        if content.strip():
            return rag.insert(content)
        return None

    os.makedirs(cache_dir, exist_ok=True)
    file_hash = get_file_hash(filepath)
    filename = os.path.basename(filepath)
    cache_file = os.path.join(cache_dir, f"{filename}_{file_hash}.pkl")

    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except:
            pass

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        if content.strip():
            result = rag.insert(content)
            with open(cache_file, 'wb') as f:
                pickle.dump(result, f)
            return result
    except Exception as e:
        print(f"  处理失败: {e}")
        return None


def process_batch(rag, batch_files, config):
    """处理一批文件"""
    success = 0
    failed = []

    for filepath in batch_files:
        filename = os.path.basename(filepath)

        for attempt in range(config["max_retries"]):
            try:
                result = process_file_with_cache(
                    rag,
                    filepath,
                    config["cache_dir"],
                    config["enable_cache"]
                )
                if result is not None:
                    success += 1
                    break
            except Exception as e:
                if attempt < config["max_retries"] - 1:
                    print(f"  ⚠️ 重试 {attempt + 1}: {filename}")
                    time.sleep(config["retry_delay"])
                else:
                    print(f"  ❌ {filename}: {e}")
                    failed.append(filename)

    return success, failed


def init_rag(config, WORKING_DIR, tokenizer, embed_model):
    """初始化RAG实例（兼容版本）"""
    print("\n🔄 初始化 MiniRAG...")

    max_tokens = config.get("max_tokens", 300)
    max_embed_token = config.get("max_embed_token", 500)

    # 使用基础参数（兼容所有版本）
    rag = MiniRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_complete,
        llm_model_max_token_size=max_tokens,
        llm_model_name=OLLAMA_MODEL,
        embedding_func=EmbeddingFunc(
            embedding_dim=384,
            max_token_size=max_embed_token,
            func=lambda texts: hf_embed(
                texts,
                tokenizer=tokenizer,
                embed_model=embed_model,
            ),
        ),
    )
    print(f"✅ RAG 初始化成功 (模式: {config.get('mode', 'custom')})")

    return rag


def run_queries(rag, query_path, output_path, config):
    """执行查询"""
    if not os.path.exists(query_path):
        print(f"⚠️ 跳过查询（未找到: {query_path}）")
        return

    print(f"\n🔍 执行查询...")

    try:
        df = pd.read_csv(query_path)
        print(f"📋 加载 {len(df)} 个问题")

        query_col = None
        for col in ['query', 'question', '问题', 'Question']:
            if col in df.columns:
                query_col = col
                break

        if query_col is None:
            query_col = df.columns[0]

        print(f"📝 使用列: {query_col}")

        results = []
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="查询进度"):
            question = str(row[query_col]) if not pd.isna(row[query_col]) else ""

            if not question.strip():
                results.append({'query': question, 'answer': '空问题'})
                continue

            for attempt in range(config["max_retries"]):
                try:
                    answer = rag.query(question)
                    results.append({'query': question, 'answer': answer})
                    break
                except Exception as e:
                    if attempt < config["max_retries"] - 1:
                        time.sleep(config["retry_delay"])
                    else:
                        results.append({'query': question, 'answer': f"错误: {e}"})

        pd.DataFrame(results).to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"✅ 结果保存: {output_path}")

    except Exception as e:
        print(f"❌ 查询失败: {e}")


def main():
    # ===== 解析参数 =====
    args = get_args()

    # ===== 应用模式配置 =====
    mode_config = get_mode_config(args.mode)

    config = {
        "batch_size": args.batch_size if args.batch_size != 10 else mode_config.get("batch_size", 10),
        "batch_delay": args.batch_delay if args.batch_delay != 0.5 else mode_config.get("batch_delay", 0.5),
        "max_retries": args.max_retries,
        "retry_delay": 2.0,
        "max_tokens": args.max_tokens if args.max_tokens != 300 else mode_config.get("max_tokens", 300),
        "max_embed_token": mode_config.get("max_embed_token", 500),
        "enable_cache": args.enable_cache,
        "cache_dir": "./cache",
        "skip_query": args.skip_query,
        "mode": args.mode,
    }

    # ===== 显示配置 =====
    print("=" * 80)
    print("🚀 MiniRAG 索引脚本 - 优化版")
    print("=" * 80)
    print(f"📂 数据路径: {args.datapath}")
    print(f"📂 工作目录: {args.workingdir}")
    print(f"📂 输出路径: {args.outputpath}")
    print(f"🤖 Ollama 模型: {OLLAMA_MODEL}")
    print(f"📊 运行模式: {args.mode}")
    print("-" * 80)
    print(f"📦 批次大小: {config['batch_size']}")
    print(f"⏱️  批次延迟: {config['batch_delay']}s")
    print(f"🔄 最大重试: {config['max_retries']}")
    print(f"🎯 最大tokens: {config['max_tokens']}")
    print(f"💾 缓存: {'✅' if config['enable_cache'] else '❌'}")
    print("=" * 80)

    # ===== 检查 Ollama =====
    print("\n🔍 检查 Ollama 服务...")
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            models = [m['name'] for m in response.json().get('models', [])]
            if any(OLLAMA_MODEL in m for m in models):
                print(f"✅ Ollama 正常，模型 {OLLAMA_MODEL} 已安装")
            else:
                print(f"❌ 模型 {OLLAMA_MODEL} 未安装")
                print(f"💡 请运行: ollama pull {OLLAMA_MODEL}")
                return
        else:
            print("❌ Ollama 服务异常")
            return
    except Exception as e:
        print(f"❌ 无法连接 Ollama: {e}")
        print("💡 请确保 Ollama 已启动: ollama serve")
        return

    # ===== 检查数据路径 =====
    if not os.path.exists(args.datapath):
        print(f"❌ 数据路径不存在: {args.datapath}")
        return

    # ===== 创建目录 =====
    os.makedirs(args.workingdir, exist_ok=True)
    os.makedirs(config["cache_dir"], exist_ok=True)

    # ===== 加载嵌入模型 =====
    print("\n📥 加载嵌入模型...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        embed_model = AutoModel.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        print("✅ 嵌入模型加载成功")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    # ===== 初始化 RAG =====
    rag = init_rag(config, args.workingdir, tokenizer, embed_model)

    # ===== 扫描文档 =====
    print("\n📂 扫描文档...")
    txt_files = find_txt_files(args.datapath)

    if not txt_files:
        print(f"❌ 未找到任何 .txt 文件: {args.datapath}")
        return

    print(f"📄 找到 {len(txt_files)} 个文件")

    # ===== 分批索引 =====
    total_batches = (len(txt_files) + config["batch_size"] - 1) // config["batch_size"]
    print(f"📦 分为 {total_batches} 批处理")

    print("\n📥 开始索引文档...")
    start_time = time.time()
    total_success = 0
    all_failed = []

    for batch_num in range(total_batches):
        start_idx = batch_num * config["batch_size"]
        end_idx = min(start_idx + config["batch_size"], len(txt_files))
        batch_files = txt_files[start_idx:end_idx]

        print(f"\n📦 批次 {batch_num + 1}/{total_batches} ({len(batch_files)} 个文件)")

        success, failed = process_batch(rag, batch_files, config)
        total_success += success
        all_failed.extend(failed)

        progress = (batch_num + 1) / total_batches * 100
        print(f"  进度: {progress:.1f}% | 成功: {total_success}/{len(txt_files)}")

        if batch_num < total_batches - 1 and config["batch_delay"] > 0:
            time.sleep(config["batch_delay"])

    elapsed_time = time.time() - start_time

    # ===== 统计结果 =====
    print("\n" + "=" * 80)
    print("📊 索引完成统计")
    print("=" * 80)
    print(f"✅ 成功: {total_success}/{len(txt_files)} 个文件")
    print(f"❌ 失败: {len(all_failed)} 个文件")
    print(f"⏱️  耗时: {elapsed_time:.2f} 秒")

    if all_failed:
        print(f"\n失败文件 (前10个):")
        for f in all_failed[:10]:
            print(f"  - {f}")

    # ===== 执行查询 =====
    if not config["skip_query"] and os.path.exists(args.querypath):
        run_queries(rag, args.querypath, args.outputpath, config)
    else:
        print(f"\n⚠️ 跳过查询")

    print("\n" + "=" * 80)
    print("🎉 完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()