# API keys removed before publishing. Add your own API key locally or use environment variables.
"""
MiniRAG 索引脚本 - API版本 (使用云端LLM)
"""

import sys
import os
import time
import pickle
import asyncio
from tqdm import tqdm
import requests
import argparse
import pandas as pd
from openai import OpenAI
from typing import Optional

# ===== 添加 Hugging Face 镜像 =====
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minirag import MiniRAG
from minirag.llm import hf_embed
from minirag.utils import EmbeddingFunc
from transformers import AutoModel, AutoTokenizer

# ===== API 配置 =====
API_KEYS = [
    "YOUR_API_KEY_HERE",#不可用
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
]

BASE_URL = "https://aicvw.com/v1"
MODEL_NAME = "gpt-4o-mini"  # 或 "gpt-4" 等minirag是使用4o-mini gpt-4o-mini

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


# ===== API密钥管理器 =====
class APIKeyManager:
    """管理多个API密钥，支持自动切换和轮询"""

    def __init__(self, api_keys: list, base_url: str):
        self.api_keys = api_keys
        self.base_url = base_url
        self.current_index = 0
        self.key_status = {key: True for key in api_keys}  # True表示可用
        self.lock = asyncio.Lock() if asyncio.get_event_loop().is_running() else None

    def get_next_key(self) -> str:
        """获取下一个可用的API密钥（轮询方式）"""
        start_index = self.current_index
        attempts = 0

        while attempts < len(self.api_keys):
            key = self.api_keys[self.current_index]
            if self.key_status.get(key, True):
                self.current_index = (self.current_index + 1) % len(self.api_keys)
                return key

            self.current_index = (self.current_index + 1) % len(self.api_keys)
            attempts += 1

        # 如果没有可用密钥，重置所有状态并返回第一个
        self.key_status = {key: True for key in self.api_keys}
        return self.api_keys[0]

    def mark_key_failed(self, key: str):
        """标记一个密钥为失败"""
        self.key_status[key] = False
        print(f"⚠️ 密钥 {key[:20]}... 已被标记为不可用")

    def mark_key_success(self, key: str):
        """标记一个密钥为成功"""
        self.key_status[key] = True


# ===== 全局API管理器 =====
api_manager = APIKeyManager(API_KEYS, BASE_URL)


def api_complete_sync(prompt: str, **kwargs) -> str:
    """
    同步调用API（MiniRAG需要的同步函数）
    支持自动切换密钥和重试
    """
    max_tokens = kwargs.get("max_tokens", 500)
    temperature = kwargs.get("temperature", 0.7)
    max_retries = kwargs.get("max_retries", 3)

    last_error = None

    for attempt in range(max_retries):
        # 获取一个可用的API密钥
        api_key = api_manager.get_next_key()

        try:
            client = OpenAI(
                api_key=api_key,
                base_url=BASE_URL,
                timeout=60.0
            )

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            content = response.choices[0].message.content

            # 标记密钥为成功
            api_manager.mark_key_success(api_key)

            return content

        except Exception as e:
            error_msg = str(e)
            last_error = error_msg

            # 标记密钥为失败
            api_manager.mark_key_failed(api_key)

            # 判断是否为限流错误
            if "rate_limit" in error_msg.lower() or "429" in error_msg:
                wait_time = 2 ** attempt  # 指数退避
                print(f"⏳ 遇到限流，等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            elif attempt < max_retries - 1:
                print(f"⚠️ API调用失败，切换密钥重试... ({error_msg[:50]})")
                time.sleep(1)
            else:
                print(f"❌ 所有密钥尝试失败: {error_msg[:100]}")

    return f"API调用失败: {last_error}"


def get_args():
    parser = argparse.ArgumentParser(description="MiniRAG 索引脚本 - API版本")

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
            "batch_size": 20,  #一共是20个批次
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
    """初始化RAG实例（使用API）"""
    print("\n🔄 初始化 MiniRAG (API版本)...")

    max_tokens = config.get("max_tokens", 300)
    max_embed_token = config.get("max_embed_token", 500)

    # 使用API调用函数（带自动密钥切换）
    rag = MiniRAG(
        working_dir=WORKING_DIR,
        llm_model_func=api_complete_sync,  # 使用API函数
        llm_model_max_token_size=max_tokens,
        llm_model_name=MODEL_NAME,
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
    print(f"🤖 使用模型: {MODEL_NAME}")
    print(f"🔑 可用密钥数量: {len(API_KEYS)}")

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


def test_api_keys():
    """测试API密钥是否可用"""
    print("\n🔍 测试API密钥...")

    working_count = 0
    for i, key in enumerate(API_KEYS[:3], 1):  # 只测试前3个加快速度
        try:
            client = OpenAI(api_key=key, base_url=BASE_URL, timeout=10.0)
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=5,
            )
            print(f"  ✅ 密钥 {i} 可用")
            working_count += 1
        except Exception as e:
            print(f"  ❌ 密钥 {i} 失败: {str(e)[:50]}")

    if working_count == 0:
        print("⚠️ 警告: 没有可用的API密钥，程序可能无法正常工作")
    else:
        print(f"✅ {working_count} 个密钥可用")

    return working_count > 0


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
    print("🚀 MiniRAG 索引脚本 - API版本")
    print("=" * 80)
    print(f"📂 数据路径: {args.datapath}")
    print(f"📂 工作目录: {args.workingdir}")
    print(f"📂 输出路径: {args.outputpath}")
    print(f"🤖 API模型: {MODEL_NAME}")
    print(f"🔗 API地址: {BASE_URL}")
    print(f"🔑 API密钥数: {len(API_KEYS)}")
    print(f"📊 运行模式: {args.mode}")
    print("-" * 80)
    print(f"📦 批次大小: {config['batch_size']}")
    print(f"⏱️  批次延迟: {config['batch_delay']}s")
    print(f"🔄 最大重试: {config['max_retries']}")
    print(f"🎯 最大tokens: {config['max_tokens']}")
    print(f"💾 缓存: {'✅' if config['enable_cache'] else '❌'}")
    print("=" * 80)

    # ===== 测试API =====
    if not test_api_keys():
        print("\n⚠️ 继续运行，但API调用可能失败...")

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