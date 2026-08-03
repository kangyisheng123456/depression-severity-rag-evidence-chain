# API keys removed before publishing. Add your own API key locally or use environment variables.
"""
MiniRAG 索引脚本 - 直接运行版（使用API）
"""

import sys
import os
import time
import pickle
from tqdm import tqdm
import argparse
import pandas as pd
from openai import OpenAI

# ===== 添加项目路径 =====
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minirag import MiniRAG
from minirag.llm import hf_embed
from minirag.utils import EmbeddingFunc
from transformers import AutoModel, AutoTokenizer

# ===== API 配置（使用你提供的密钥） =====
API_KEYS = [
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

BASE_URL = "https://aicvw.com/v1"
MODEL_NAME = "gpt-4o-mini"  # 可以改成 gpt-4, 等 gpt-4o-mini gpt-5.6-sol  gemini-3.5-flash-lite qwen3.5-plus deepseek-v4-flash

#gpt-5.6-luna gpt-5.6-terra

# ===== 嵌入模型配置 =====
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ===== API密钥管理器（支持自动切换） =====
class APIKeyManager:
    def __init__(self, api_keys: list, base_url: str):
        self.api_keys = api_keys
        self.base_url = base_url
        self.current_index = 0
        self.key_status = {key: True for key in api_keys}

    def get_next_key(self) -> str:
        """获取下一个可用的API密钥"""
        start_index = self.current_index
        attempts = 0

        while attempts < len(self.api_keys):
            key = self.api_keys[self.current_index]
            if self.key_status.get(key, True):
                self.current_index = (self.current_index + 1) % len(self.api_keys)
                return key

            self.current_index = (self.current_index + 1) % len(self.api_keys)
            attempts += 1

        # 如果没有可用密钥，重置所有状态
        self.key_status = {key: True for key in self.api_keys}
        return self.api_keys[0]

    def mark_key_failed(self, key: str):
        self.key_status[key] = False
        print(f"⚠️ 密钥 {key[:20]}... 已被标记为不可用")

    def mark_key_success(self, key: str):
        self.key_status[key] = True


# ===== 全局API管理器 =====
api_manager = APIKeyManager(API_KEYS, BASE_URL)


def api_complete(prompt: str, **kwargs) -> str:
    """
    调用API（带自动密钥切换和重试）
    """
    max_tokens = kwargs.get("max_tokens", 500)
    temperature = kwargs.get("temperature", 0.7)
    max_retries = kwargs.get("max_retries", 3)

    last_error = None

    for attempt in range(max_retries):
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
            api_manager.mark_key_success(api_key)
            return content

        except Exception as e:
            error_msg = str(e)
            last_error = error_msg
            api_manager.mark_key_failed(api_key)

            if "rate_limit" in error_msg.lower() or "429" in error_msg:
                wait_time = 2 ** attempt
                print(f"⏳ 限流，等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            elif attempt < max_retries - 1:
                print(f"⚠️ API调用失败，切换密钥重试... ({error_msg[:50]})")
                time.sleep(1)

    return f"API调用失败: {last_error}"


def get_args():
    parser = argparse.ArgumentParser(description="MiniRAG 索引脚本 - API版")

    # 路径参数
    parser.add_argument("--outputpath", type=str, default="./results.csv",
                        help="输出结果路径")
    parser.add_argument("--workingdir", type=str, default="./LiHua-World",
                        help="工作目录")
    parser.add_argument("--datapath", type=str,
                        default="./dataset/LiHua-World/data/",
                        help="数据路径")
    parser.add_argument("--querypath", type=str,
                        default="./dataset/LiHua-World/qa/query_set.csv",
                        help="查询文件路径")

    # 模型参数
    parser.add_argument("--model", type=str, default="gpt-3.5-turbo",
                        choices=["gpt-3.5-turbo", "gpt-4", "glm-4", "deepseek-chat"],
                        help="使用的模型名称")

    # 性能参数
    parser.add_argument("--max_tokens", type=int, default=300,
                        help="最大生成token数")
    parser.add_argument("--batch_size", type=int, default=10,
                        help="批次大小")
    parser.add_argument("--enable_cache", action="store_true", default=True,
                        help="启用缓存")
    parser.add_argument("--skip_query", action="store_true",
                        help="跳过查询")
    parser.add_argument("--mode", type=str, default="balanced",
                        choices=["fast", "balanced", "accurate"],
                        help="运行模式")

    args = parser.parse_args()
    return args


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

        try:
            result = process_file_with_cache(
                rag,
                filepath,
                config["cache_dir"],
                config["enable_cache"]
            )
            if result is not None:
                success += 1
        except Exception as e:
            print(f"  ❌ {filename}: {e}")
            failed.append(filename)

    return success, failed


def run_queries(rag, query_path, output_path):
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

            try:
                answer = rag.query(question)
                results.append({'query': question, 'answer': answer})
            except Exception as e:
                results.append({'query': question, 'answer': f"错误: {e}"})

        pd.DataFrame(results).to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"✅ 结果保存: {output_path}")

    except Exception as e:
        print(f"❌ 查询失败: {e}")


def test_api():
    """测试API是否可用"""
    print("\n🔍 测试API连接...")
    try:
        client = OpenAI(
            api_key=API_KEYS[0],
            base_url=BASE_URL,
            timeout=10.0
        )
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=5,
        )
        print(f"✅ API连接成功！使用模型: {MODEL_NAME}")
        return True
    except Exception as e:
        print(f"❌ API连接失败: {e}")
        return False


def main():
    # ===== 解析参数 =====
    args = get_args()

    # ===== 设置全局模型名 =====
    global MODEL_NAME
    MODEL_NAME = args.model

    # ===== 显示配置 =====
    print("=" * 80)
    print("🚀 MiniRAG 索引脚本 - API版本")
    print("=" * 80)
    print(f"📂 数据路径: {args.datapath}")
    print(f"📂 工作目录: {args.workingdir}")
    print(f"📂 输出路径: {args.outputpath}")
    print(f"🤖 使用模型: {MODEL_NAME}")
    print(f"🔗 API地址: {BASE_URL}")
    print(f"🔑 API密钥数: {len(API_KEYS)}")
    print(f"📊 运行模式: {args.mode}")
    print(f"🎯 最大tokens: {args.max_tokens}")
    print(f"💾 缓存: {'✅' if args.enable_cache else '❌'}")
    print("=" * 80)

    # ===== 测试API =====
    if not test_api():
        print("\n⚠️ API测试失败，程序将继续运行但可能出错")

    # ===== 检查数据路径 =====
    if not os.path.exists(args.datapath):
        print(f"❌ 数据路径不存在: {args.datapath}")
        return

    # ===== 创建目录 =====
    os.makedirs(args.workingdir, exist_ok=True)
    os.makedirs("./cache", exist_ok=True)

    # ===== 加载嵌入模型 =====
    print("\n📥 加载嵌入模型...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
        embed_model = AutoModel.from_pretrained(EMBEDDING_MODEL)
        print("✅ 嵌入模型加载成功")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    # ===== 初始化 RAG =====
    print("\n🔄 初始化 MiniRAG...")
    rag = MiniRAG(
        working_dir=args.workingdir,
        llm_model_func=api_complete,  # 使用API函数
        llm_model_max_token_size=args.max_tokens,
        llm_model_name=MODEL_NAME,
        embedding_func=EmbeddingFunc(
            embedding_dim=384,
            max_token_size=1000,
            func=lambda texts: hf_embed(
                texts,
                tokenizer=tokenizer,
                embed_model=embed_model,
            ),
        ),
    )
    print(f"✅ RAG 初始化成功")

    # ===== 扫描文档 =====
    print("\n📂 扫描文档...")
    txt_files = find_txt_files(args.datapath)

    if not txt_files:
        print(f"❌ 未找到任何 .txt 文件: {args.datapath}")
        return

    print(f"📄 找到 {len(txt_files)} 个文件")

    # ===== 索引文档 =====
    print("\n📥 开始索引文档...")
    start_time = time.time()
    total_success = 0
    all_failed = []

    config = {
        "cache_dir": "./cache",
        "enable_cache": args.enable_cache,
    }

    # 分批处理
    batch_size = args.batch_size
    total_batches = (len(txt_files) + batch_size - 1) // batch_size

    for batch_num in range(total_batches):
        start_idx = batch_num * batch_size
        end_idx = min(start_idx + batch_size, len(txt_files))
        batch_files = txt_files[start_idx:end_idx]

        print(f"\n📦 批次 {batch_num + 1}/{total_batches} ({len(batch_files)} 个文件)")

        success, failed = process_batch(rag, batch_files, config)
        total_success += success
        all_failed.extend(failed)

        progress = (batch_num + 1) / total_batches * 100
        print(f"  进度: {progress:.1f}% | 成功: {total_success}/{len(txt_files)}")

        # 批次间延迟，避免API限流
        if batch_num < total_batches - 1:
            time.sleep(0.5)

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
    if not args.skip_query:
        run_queries(rag, args.querypath, args.outputpath)
    else:
        print(f"\n⚠️ 跳过查询")

    print("\n" + "=" * 80)
    print("🎉 完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()