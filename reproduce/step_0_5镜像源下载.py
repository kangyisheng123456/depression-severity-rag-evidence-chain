"""
MiniRAG 索引脚本 - 使用 Ollama (异步修复版 + 镜像)
"""

import sys
import os

# ===== 添加 Hugging Face 镜像 =====
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minirag import MiniRAG
from minirag.llm import hf_embed
from minirag.utils import EmbeddingFunc
from transformers import AutoModel, AutoTokenizer
import aiohttp
import requests
import argparse

# ===== Ollama 配置 =====
OLLAMA_MODEL = "qwen2.5:latest"
OLLAMA_URL = "http://localhost:11434"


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


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_args():
    parser = argparse.ArgumentParser(description="MiniRAG")
    parser.add_argument("--outputpath", type=str, default="./results.csv")
    parser.add_argument("--workingdir", type=str, default="./LiHua-World")
    parser.add_argument(
        "--datapath",
        type=str,
        default=r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\data"
    )
    parser.add_argument(
        "--querypath",
        type=str,
        default=r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\qa\metadata.csv"
    )
    args = parser.parse_args()
    return args


def find_txt_files(root_path):
    txt_files = []
    if not os.path.exists(root_path):
        print(f"警告: 路径不存在 {root_path}")
        return txt_files
    for root, dirs, files in os.walk(root_path):
        for file in files:
            if file.endswith(".txt"):
                txt_files.append(os.path.join(root, file))
    return txt_files


def main():
    args = get_args()

    WORKING_DIR = args.workingdir
    DATA_PATH = args.datapath
    QUERY_PATH = args.querypath
    OUTPUT_PATH = args.outputpath

    print("=" * 70)
    print("MiniRAG 索引脚本 (Ollama - 异步修复)")
    print("=" * 70)
    print(f"Ollama 模型: {OLLAMA_MODEL}")
    print(f"嵌入模型: {EMBEDDING_MODEL}")
    print(f"数据路径: {DATA_PATH}")
    print(f"工作目录: {WORKING_DIR}")
    print(f"HF 镜像: {os.environ.get('HF_ENDPOINT', '默认')}")
    print("=" * 70)

    # 检查 Ollama
    print("\n检查 Ollama 服务...")
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            models = [m['name'] for m in response.json().get('models', [])]
            if any(OLLAMA_MODEL in m for m in models):
                print(f"✅ Ollama 正常，模型 {OLLAMA_MODEL} 已安装")
            else:
                print(f"❌ 模型 {OLLAMA_MODEL} 未安装")
                print(f"请运行: ollama pull {OLLAMA_MODEL}")
                return
        else:
            print("❌ Ollama 服务异常")
            return
    except Exception as e:
        print(f"❌ 无法连接 Ollama: {e}")
        print("请确保 Ollama 已启动: ollama serve")
        return

    # 检查数据路径
    if not os.path.exists(DATA_PATH):
        print(f"❌ 数据路径不存在: {DATA_PATH}")
        return

    # 创建目录
    os.makedirs(WORKING_DIR, exist_ok=True)

    # 加载嵌入模型
    print("\n加载嵌入模型...")
    try:
        # 设置代理（如果有需要）
        # os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
        # os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'

        tokenizer = AutoTokenizer.from_pretrained(
            EMBEDDING_MODEL,
            trust_remote_code=True
        )
        embed_model = AutoModel.from_pretrained(
            EMBEDDING_MODEL,
            trust_remote_code=True
        )
        print("✅ 嵌入模型加载成功")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        print("\n💡 尝试手动下载模型:")
        print(f"   pip install -U huggingface_hub")
        print(f"   huggingface-cli download {EMBEDDING_MODEL} --local-dir ./models/{EMBEDDING_MODEL}")
        print(f"   然后使用本地路径: EMBEDDING_MODEL = './models/{EMBEDDING_MODEL}'")
        return

    # 初始化 RAG
    print("\n初始化 MiniRAG...")
    try:
        rag = MiniRAG(
            working_dir=WORKING_DIR,
            llm_model_func=ollama_complete,
            llm_model_max_token_size=500,
            llm_model_name=OLLAMA_MODEL,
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
        print("✅ RAG 初始化成功")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 索引文档
    print("\n扫描文档...")
    txt_files = find_txt_files(DATA_PATH)

    if not txt_files:
        print(f"❌ 未找到任何 .txt 文件: {DATA_PATH}")
        return

    print(f"找到 {len(txt_files)} 个文件")

    print("\n开始索引文档...")
    success = 0
    for idx, filepath in enumerate(txt_files, 1):
        filename = os.path.basename(filepath)
        print(f"[{idx}/{len(txt_files)}] {filename}")

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                if content.strip():
                    rag.insert(content)
                    success += 1
        except UnicodeDecodeError:
            try:
                with open(filepath, 'r', encoding='gbk') as f:
                    content = f.read()
                    if content.strip():
                        rag.insert(content)
                        success += 1
            except Exception as e:
                print(f"  编码错误: {e}")
        except Exception as e:
            print(f"  错误: {e}")

    print(f"\n✅ 索引完成！成功: {success}/{len(txt_files)} 个文件")

    # 执行查询
    if os.path.exists(QUERY_PATH):
        print(f"\n执行查询...")
        try:
            import pandas as pd

            df = pd.read_csv(QUERY_PATH)
            print(f"加载 {len(df)} 个问题")

            query_col = None
            for col in ['query', 'question', '问题', 'Question']:
                if col in df.columns:
                    query_col = col
                    break
            if query_col is None:
                query_col = df.columns[0]
                print(f"使用列: {query_col}")

            results = []
            for idx, row in df.iterrows():
                question = str(row[query_col]) if not pd.isna(row[query_col]) else ""
                print(f"[{idx + 1}/{len(df)}] {question[:40]}...")

                if not question.strip():
                    results.append({'query': question, 'answer': '空问题'})
                    continue

                try:
                    answer = rag.query(question)
                    results.append({'query': question, 'answer': answer})
                except Exception as e:
                    results.append({'query': question, 'answer': f"错误: {e}"})

            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
            print(f"\n✅ 结果保存: {OUTPUT_PATH}")

        except Exception as e:
            print(f"❌ 查询失败: {e}")
    else:
        print(f"\n⚠️  跳过查询（未找到: {QUERY_PATH}）")

    print("\n" + "=" * 70)
    print("完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()