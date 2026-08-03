# ====================================================================
# 第一步：设置环境变量（必须在所有 import 之前）
# ====================================================================
import os

# 设置模型缓存到当前文件夹
os.environ['HF_HOME'] = './hf_cache'
os.environ['TRANSFORMERS_CACHE'] = './hf_cache/models'
os.environ['HUGGINGFACE_HUB_CACHE'] = './hf_cache/hub'

# 禁用 symlink 警告（Windows）
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

# ====================================================================
# 第二步：导入依赖
# ====================================================================
import sys
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from transformers import AutoModel, AutoTokenizer
from minirag import MiniRAG
from minirag.llm import hf_embed
from minirag.utils import EmbeddingFunc

# ====================================================================
# 第三步：配置区（根据你的需求修改）
# ====================================================================
# ⭐ Ollama 配置
OLLAMA_MODEL = "qwen2.5:latest"  # 可选: qwen:7b, llama2, mistral, qwen:4b， qwen2.5:latest
OLLAMA_URL = "http://localhost:11434"

# 数据路径
DATA_PATH = r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\data"
QUERY_PATH = r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\qa\query_set.csv"

# 工作目录
WORKING_DIR = "./my_working_dir"
OUTPUT_PATH = "./results.csv"

# 嵌入模型（只需要下载这个小模型，约 80MB）
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
MAX_TOKEN_SIZE = 1000

# LLM 参数
LLM_MAX_TOKEN = 500


# ====================================================================

# ====================================================================
# 第四步：Ollama 调用函数
# ====================================================================
def ollama_complete(prompt, **kwargs):
    """调用 Ollama API 生成回答"""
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
            return response.json()["response"]
        else:
            return f"Ollama 错误: {response.status_code}"
    except requests.exceptions.ConnectionError:
        return f"❌ 无法连接 Ollama，请确保已启动: ollama serve"
    except Exception as e:
        return f"调用失败: {e}"


# ====================================================================
# 第五步：打印配置信息
# ====================================================================
print("=" * 70)
print("MiniRAG 配置信息 (Ollama)")
print("=" * 70)
print(f"Ollama 模型:     {OLLAMA_MODEL}")
print(f"Ollama 地址:     {OLLAMA_URL}")
print(f"嵌入模型:        {EMBEDDING_MODEL}")
print(f"数据路径:        {DATA_PATH}")
print(f"查询路径:        {QUERY_PATH}")
print(f"工作目录:        {WORKING_DIR}")
print(f"输出路径:        {OUTPUT_PATH}")
print("=" * 70)

# ====================================================================
# 第六步：检查 Ollama 服务
# ====================================================================
print("\n🔍 检查 Ollama 服务...")

try:
    response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    if response.status_code == 200:
        models = response.json().get('models', [])
        model_names = [m['name'] for m in models]

        # 检查模型是否已安装
        if any(OLLAMA_MODEL in m for m in model_names):
            print(f"✅ Ollama 服务正常，模型 '{OLLAMA_MODEL}' 已安装")
        else:
            print(f"❌ 模型 '{OLLAMA_MODEL}' 未安装")
            print(f"   请运行: ollama pull {OLLAMA_MODEL}")
            print(f"   当前已安装: {', '.join(model_names) if model_names else '无'}")
            sys.exit(1)
    else:
        print(f"❌ Ollama 服务异常: {response.status_code}")
        sys.exit(1)
except requests.exceptions.ConnectionError:
    print("❌ 无法连接 Ollama 服务")
    print("   请确保 Ollama 已启动: ollama serve")
    print("   下载地址: https://ollama.com/download")
    sys.exit(1)
except Exception as e:
    print(f"❌ 检查失败: {e}")
    sys.exit(1)

# ====================================================================
# 第七步：创建必要目录
# ====================================================================
os.makedirs(WORKING_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_PATH) if os.path.dirname(OUTPUT_PATH) else '.', exist_ok=True)

# 检查数据目录
if not os.path.exists(DATA_PATH):
    print(f"\n❌ 错误: 数据目录不存在")
    print(f"   路径: {DATA_PATH}")
    sys.exit(1)

# 检查查询文件
if QUERY_PATH and not os.path.exists(QUERY_PATH):
    print(f"\n⚠️  警告: 查询文件不存在: {QUERY_PATH}")
    print(f"   将跳过查询阶段")
    QUERY_PATH = None

# ====================================================================
# 第八步：初始化 RAG（使用 Ollama）
# ====================================================================
print("\n🔄 正在初始化 MiniRAG...")
print(f"   (嵌入模型首次运行会自动下载到 ./hf_cache/)")

try:
    rag = MiniRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_complete,
        llm_model_max_token_size=LLM_MAX_TOKEN,
        llm_model_name=OLLAMA_MODEL,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            max_token_size=MAX_TOKEN_SIZE,
            func=lambda texts: hf_embed(
                texts,
                tokenizer=AutoTokenizer.from_pretrained(EMBEDDING_MODEL),
                embed_model=AutoModel.from_pretrained(EMBEDDING_MODEL),
            ),
        ),
        # ⚠️ 删除 enable_entity_extraction 参数（版本不支持）
    )
    print("✅ MiniRAG 初始化成功")
except Exception as e:
    print(f"❌ 初始化失败: {e}")
    sys.exit(1)


# ====================================================================
# 第九步：查找文档
# ====================================================================
def find_txt_files(root_path):
    """递归查找所有 .txt 文件"""
    txt_files = []
    if not os.path.exists(root_path):
        return txt_files
    for root, dirs, files in os.walk(root_path):
        for file in files:
            if file.endswith(".txt"):
                txt_files.append(os.path.join(root, file))
    return txt_files


print("\n📂 正在扫描文档...")
txt_files = find_txt_files(DATA_PATH)

if not txt_files:
    print(f"❌ 错误: 在 {DATA_PATH} 中未找到任何 .txt 文件")
    sys.exit(1)

print(f"✅ 找到 {len(txt_files)} 个文档文件")

# 显示文档列表（最多10个）
print("\n文档列表:")
for i, f in enumerate(txt_files[:10]):
    rel_path = os.path.relpath(f, DATA_PATH)
    file_size = os.path.getsize(f)
    print(f"  {i + 1:3d}. {rel_path} ({file_size} 字节)")
if len(txt_files) > 10:
    print(f"  ... 还有 {len(txt_files) - 10} 个文件")

# ====================================================================
# 第十步：索引文档
# ====================================================================
print("\n📥 开始索引文档...")
print("-" * 70)

success_count = 0
error_count = 0
total_chars = 0

for idx, filepath in enumerate(txt_files, 1):
    rel_path = os.path.relpath(filepath, DATA_PATH)
    print(f"[{idx:3d}/{len(txt_files)}] {rel_path[:60]:<60}", end=" ")

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        if content.strip():
            rag.insert(content)
            char_count = len(content)
            total_chars += char_count
            success_count += 1
            print(f"✅ {char_count} 字符")
        else:
            error_count += 1
            print(f"⚠️  空文件，跳过")

    except Exception as e:
        error_count += 1
        print(f"❌ {str(e)[:30]}...")

print("-" * 70)
print(f"✅ 索引完成！")
print(f"   成功: {success_count} 个文件")
print(f"   失败: {error_count} 个文件")
print(f"   总字符数: {total_chars:,}")

# ====================================================================
# 第十一步：执行查询
# ====================================================================
if QUERY_PATH and os.path.exists(QUERY_PATH):
    print("\n" + "=" * 70)
    print("🔍 开始执行查询")
    print("=" * 70)

    try:
        df = pd.read_csv(QUERY_PATH)
        print(f"✅ 加载查询文件: {len(df)} 个问题")

        # 检查列名
        query_column = None
        for col in df.columns:
            if col.lower() in ['query', 'question', '问题']:
                query_column = col
                break

        if query_column is None:
            print(f"❌ 错误: CSV 文件没有查询列")
            print(f"   当前列: {df.columns.tolist()}")
            print(f"   请确保包含 'query' 列")
            sys.exit(1)

        print(f"   使用列: '{query_column}'")
        print("-" * 70)

        results = []
        for idx, row in df.iterrows():
            question = row[query_column]
            if pd.isna(question):
                question = ""

            print(f"\n问题 {idx + 1}/{len(df)}: {question[:80]}{'...' if len(question) > 80 else ''}")
            print("-" * 40)

            try:
                answer = rag.query(str(question))
                print(f"回答: {answer[:200]}{'...' if len(answer) > 200 else ''}")
                results.append({
                    'query': question,
                    'answer': answer
                })
            except Exception as e:
                error_msg = f"查询失败: {str(e)}"
                print(f"❌ {error_msg}")
                results.append({
                    'query': question,
                    'answer': error_msg
                })

        # 保存结果
        result_df = pd.DataFrame(results)
        result_df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')

        print("\n" + "=" * 70)
        print(f"✅ 查询完成！")
        print(f"   成功: {len([r for r in results if not r['answer'].startswith('查询失败')])} 个")
        print(f"   失败: {len([r for r in results if r['answer'].startswith('查询失败')])} 个")
        print(f"   结果已保存到: {OUTPUT_PATH}")

    except Exception as e:
        print(f"❌ 查询阶段失败: {e}")
else:
    print(f"\n⚠️  跳过查询阶段（未找到查询文件）")

# ====================================================================
# 第十二步：完成
# ====================================================================
print("\n" + "=" * 70)
print("🎉 全部完成！")
print("=" * 70)
print(f"📁 工作目录:     {WORKING_DIR}")
print(f"📊 结果文件:     {OUTPUT_PATH}")
print(f"💾 模型缓存:     ./hf_cache/")
print(f"🤖 Ollama 模型:  {OLLAMA_MODEL}")
print("=" * 70)