import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minirag import MiniRAG
from minirag.llm import (
    hf_embed,
)
from minirag.utils import EmbeddingFunc
from transformers import AutoModel, AutoTokenizer
import requests

# ============ 配置区 ============
# Ollama 配置
OLLAMA_MODEL = "qwen2.5:latest"
OLLAMA_URL = "http://localhost:11434"

DATA_PATH = r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\data"
QUERY_PATH = r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\qa\query_set.csv"
WORKING_DIR = "./my_working_dir_ollama"
OUTPUT_PATH = "./results_ollama.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# 性能参数
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 50
LLM_MAX_TOKEN = 500
# ================================

print("=" * 70)
print("🚀 MiniRAG - Ollama 加速版")
print("=" * 70)
print(f"🤖 Ollama 模型: {OLLAMA_MODEL}")
print(f"📊 嵌入模型: {EMBEDDING_MODEL}")
print(f"📁 数据路径: {DATA_PATH}")
print("=" * 70)

# ===== 检查 Ollama =====
print("\n🔍 检查 Ollama 服务...")
try:
    response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    if response.status_code == 200:
        models = [m['name'] for m in response.json().get('models', [])]
        if any(OLLAMA_MODEL in m for m in models):
            print(f"✅ Ollama 正常，模型 '{OLLAMA_MODEL}' 已安装")
        else:
            print(f"❌ 模型 '{OLLAMA_MODEL}' 未安装")
            print(f"   请运行: ollama pull {OLLAMA_MODEL}")
            sys.exit(1)
    else:
        print(f"❌ Ollama 服务异常")
        sys.exit(1)
except Exception as e:
    print(f"❌ 无法连接 Ollama: {e}")
    print("   请确保 Ollama 已启动: ollama serve")
    sys.exit(1)


# ===== Ollama 调用函数 =====
def ollama_complete(prompt, **kwargs):
    """调用 Ollama API"""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": kwargs.get("max_tokens", LLM_MAX_TOKEN),
                    "temperature": 0.7
                }
            },
            timeout=120
        )
        if response.status_code == 200:
            return response.json().get("response", "")
        return f"错误: {response.status_code}"
    except requests.exceptions.Timeout:
        return "超时，请检查 Ollama 服务"
    except Exception as e:
        return f"失败: {e}"


# ===== 创建工作目录 =====
os.makedirs(WORKING_DIR, exist_ok=True)

# ===== 加载嵌入模型（只有 80MB） =====
print("\n📥 加载嵌入模型...")
start_time = time.time()

tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
embed_model = AutoModel.from_pretrained(EMBEDDING_MODEL)

print(f"✅ 加载完成 (耗时: {time.time() - start_time:.2f}秒)")

# ===== 初始化 RAG（使用 Ollama） =====
print("\n🔄 初始化 MiniRAG...")
start_time = time.time()

rag = MiniRAG(
    working_dir=WORKING_DIR,
    llm_model_func=ollama_complete,
    llm_model_max_token_size=LLM_MAX_TOKEN,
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
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

print(f"✅ RAG 初始化完成 (耗时: {time.time() - start_time:.2f}秒)")


# ===== 索引文档 =====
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


print("\n📂 扫描文档...")
txt_files = find_txt_files(DATA_PATH)

if not txt_files:
    print(f"错误: 在 {DATA_PATH} 中未找到任何 .txt 文件")
    sys.exit(1)

print(f"✅ 找到 {len(txt_files)} 个文件")

# 批量索引
print("\n📥 开始索引文档...")
index_start = time.time()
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
        # 尝试其他编码
        try:
            with open(filepath, 'r', encoding='gbk') as f:
                content = f.read()
                if content.strip():
                    rag.insert(content)
                    success += 1
        except Exception as e:
            print(f"  ❌ 编码错误: {e}")
    except Exception as e:
        print(f"  ❌ {e}")

index_time = time.time() - index_start
print(f"\n✅ 索引完成！")
print(f"   成功: {success}/{len(txt_files)} 个文件")
print(f"   耗时: {index_time:.2f} 秒")

# ===== 运行查询 =====
if os.path.exists(QUERY_PATH):
    print(f"\n🔍 执行查询...")
    import pandas as pd

    df = pd.read_csv(QUERY_PATH)
    print(f"加载 {len(df)} 个问题")

    # 自动检测查询列
    query_col = None
    for col in ['query', 'question', '问题', 'Question']:
        if col in df.columns:
            query_col = col
            break
    if query_col is None:
        query_col = df.columns[0]
        print(f"⚠️  使用列: '{query_col}'")

    results = []
    query_start = time.time()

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
            results.append({'query': question, 'answer': f"ERROR: {e}"})

    query_time = time.time() - query_start

    # 保存结果
    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')

    print(f"\n✅ 查询完成！")
    print(f"   问题数: {len(results)}")
    print(f"   耗时: {query_time:.2f} 秒")
    print(f"   平均: {query_time / len(results):.2f} 秒/问题")
    print(f"   结果保存: {OUTPUT_PATH}")
else:
    print(f"\n⏭️  跳过查询（未找到: {QUERY_PATH}）")

print("\n" + "=" * 70)
print("🎉 完成！")
print("=" * 70)