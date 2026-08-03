"""
================================================================================
MiniRAG 快速启动 - 使用HF镜像加速（方案3）
解决模型下载慢/卡住的问题
================================================================================
"""

# ====================================================================
# 第一步：设置环境变量（必须在所有 import 之前）
# ====================================================================
import os

# ===== 关键：使用HF镜像加速下载 =====
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 国内镜像
os.environ['HF_HOME'] = './hf_cache'
os.environ['TRANSFORMERS_CACHE'] = './hf_cache/models'
os.environ['HUGGINGFACE_HUB_CACHE'] = './hf_cache/hub'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

# ====================================================================
# 第二步：Windows 异步修复
# ====================================================================
import sys
import asyncio

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ====================================================================
# 第三步：导入依赖
# ====================================================================
import time
import gc
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minirag import MiniRAG
from minirag.llm import hf_embed
from minirag.utils import EmbeddingFunc

# ====================================================================
# 第四步：配置区
# ====================================================================

# ⭐ Ollama 配置
OLLAMA_MODEL = "qwen2.5:latest"
OLLAMA_URL = "http://localhost:11434"

# 数据路径（请根据实际情况修改）
DATA_PATH = r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\data"
QUERY_PATH = r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\qa\query_set.csv"

# 工作目录
WORKING_DIR = "./working_dir_mirror"
OUTPUT_PATH = "./results_mirror.csv"

# ===== 模型配置 =====
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
MAX_TOKEN_SIZE = 1000
LLM_MAX_TOKEN = 500

# ===== 性能优化参数 =====
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 50
BATCH_SIZE = 15
SLEEP_BETWEEN_FILES = 0.2
MAX_FILE_SIZE_MB = 5

# 是否禁用实体提取（True=更快）
DISABLE_ENTITY = False
# 是否跳过查询（True=只索引）
FAST_MODE = False


# ====================================================================
# 第五步：检查并下载模型（带进度显示）
# ====================================================================
def check_and_download_model():
    """检查模型是否存在，如果不存在则下载（使用镜像）"""
    print("\n" + "=" * 80)
    print("📥 检查嵌入模型...")
    print("=" * 80)

    # 检查缓存目录
    cache_dir = "./hf_cache/models/models--sentence-transformers--all-MiniLM-L6-v2"

    # 尝试不同的缓存路径
    possible_paths = [
        "./hf_cache/models/models--sentence-transformers--all-MiniLM-L6-v2",
        "./hf_cache/hub/models--sentence-transformers--all-MiniLM-L6-v2",
        "./hf_cache/models--sentence-transformers--all-MiniLM-L6-v2",
    ]

    model_exists = False
    for path in possible_paths:
        if os.path.exists(path):
            model_exists = True
            print(f"✅ 模型已缓存: {path}")
            break

    if not model_exists:
        print("⚠️  模型未缓存，开始下载...")
        print(f"📡 使用镜像: {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}")
        print("⏱️  下载大小约 80MB，请耐心等待...")

        try:
            start_time = time.time()

            # 显示下载进度
            from transformers.utils.hub import get_file_from_repo

            print("📥 下载模型文件...")
            model = AutoModel.from_pretrained(
                EMBEDDING_MODEL,
                cache_dir="./hf_cache",
                resume_download=True,
                use_auth_token=None
            )

            tokenizer = AutoTokenizer.from_pretrained(
                EMBEDDING_MODEL,
                cache_dir="./hf_cache",
                resume_download=True,
                use_auth_token=None
            )

            download_time = time.time() - start_time
            print(f"✅ 模型下载完成！(耗时: {download_time:.2f}秒)")
            return model, tokenizer

        except Exception as e:
            print(f"❌ 下载失败: {e}")
            print("\n💡 手动下载方案：")
            print(f"   1. 打开终端运行:")
            print(
                f"   python -c \"from transformers import AutoModel, AutoTokenizer; AutoModel.from_pretrained('{EMBEDDING_MODEL}')\"")
            print(f"   2. 或者使用迅雷下载: https://hf-mirror.com/{EMBEDDING_MODEL}")
            sys.exit(1)
    else:
        # 直接从缓存加载
        print("📂 从缓存加载模型...")
        start_time = time.time()

        try:
            model = AutoModel.from_pretrained(
                EMBEDDING_MODEL,
                cache_dir="./hf_cache",
                local_files_only=True
            )
            tokenizer = AutoTokenizer.from_pretrained(
                EMBEDDING_MODEL,
                cache_dir="./hf_cache",
                local_files_only=True
            )
            load_time = time.time() - start_time
            print(f"✅ 模型加载完成！(耗时: {load_time:.2f}秒)")
            return model, tokenizer

        except Exception as e:
            print(f"❌ 从缓存加载失败: {e}")
            print("💡 尝试重新下载...")
            # 删除缓存，重新下载
            import shutil
            for path in possible_paths:
                if os.path.exists(path):
                    print(f"🗑️  删除缓存: {path}")
                    shutil.rmtree(path, ignore_errors=True)

            # 重新下载
            model = AutoModel.from_pretrained(
                EMBEDDING_MODEL,
                cache_dir="./hf_cache",
                resume_download=True
            )
            tokenizer = AutoTokenizer.from_pretrained(
                EMBEDDING_MODEL,
                cache_dir="./hf_cache",
                resume_download=True
            )
            print("✅ 重新下载完成！")
            return model, tokenizer


# ====================================================================
# 第六步：Ollama 调用函数
# ====================================================================
def ollama_complete(prompt, **kwargs):
    """调用 Ollama API（带重试）"""
    max_retries = 2

    for attempt in range(max_retries):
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
                timeout=60
            )

            if response.status_code == 200:
                return response.json().get("response", "")
            else:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return f"错误: {response.status_code}"

        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return "超时"
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return f"失败: {e}"

    return "重试失败"


# ====================================================================
# 第七步：打印配置
# ====================================================================
print("=" * 80)
print("🚀 MiniRAG 快速启动 - 镜像加速版")
print("=" * 80)
print(f"📡 HF镜像:      {os.environ.get('HF_ENDPOINT', '默认')}")
print(f"🤖 Ollama模型:  {OLLAMA_MODEL}")
print(f"📊 嵌入模型:    {EMBEDDING_MODEL}")
print(f"📁 数据路径:    {DATA_PATH}")
print(f"📁 工作目录:    {WORKING_DIR}")
print("-" * 80)
print(f"⚡ 性能配置:")
print(f"   Chunk Size:   {CHUNK_SIZE}")
print(f"   批次大小:     {BATCH_SIZE}")
print(f"   实体提取:     {'禁用 ✅' if DISABLE_ENTITY else '启用'}")
print("=" * 80)

# ====================================================================
# 第八步：检查 Ollama
# ====================================================================
print("\n🔍 检查 Ollama 服务...")

try:
    response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    if response.status_code == 200:
        models = response.json().get('models', [])
        model_names = [m.get('name', '') for m in models]

        if any(OLLAMA_MODEL in m for m in model_names):
            print(f"✅ Ollama 服务正常，模型 '{OLLAMA_MODEL}' 已安装")
        else:
            print(f"⚠️  模型 '{OLLAMA_MODEL}' 未安装")
            print(f"   请运行: ollama pull {OLLAMA_MODEL}")
            print(f"   当前已安装: {', '.join(model_names[:3]) if model_names else '无'}")
            choice = input("   是否继续？(y/n): ")
            if choice.lower() != 'y':
                sys.exit(1)
    else:
        print(f"⚠️  Ollama 服务异常: {response.status_code}")
        print("   将继续运行，但查询功能可能不可用")
except:
    print("⚠️  无法连接 Ollama 服务")
    print("   将继续运行，但查询功能可能不可用")

# ====================================================================
# 第九步：加载模型（使用镜像）
# ====================================================================
embed_model, tokenizer = check_and_download_model()

# ====================================================================
# 第十步：创建目录
# ====================================================================
os.makedirs(WORKING_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_PATH) if os.path.dirname(OUTPUT_PATH) else '.', exist_ok=True)

if not os.path.exists(DATA_PATH):
    print(f"\n❌ 错误: 数据目录不存在: {DATA_PATH}")
    print("   请修改 DATA_PATH 变量为正确的路径")
    sys.exit(1)

# ====================================================================
# 第十一步：初始化 RAG
# ====================================================================
print("\n🔄 初始化 MiniRAG...")
start_time = time.time()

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
                tokenizer=tokenizer,
                embed_model=embed_model,
            ),
        ),
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    init_time = time.time() - start_time
    print(f"✅ RAG初始化成功 (耗时: {init_time:.2f}秒)")

except Exception as e:
    print(f"❌ 初始化失败: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)


# ====================================================================
# 第十二步：扫描文件
# ====================================================================
def find_files(root_path, max_size_mb=5):
    """快速扫描文件"""
    files = []
    root_path = Path(root_path)

    if not root_path.exists():
        return files

    extensions = {'.txt', '.md', '.json', '.csv'}

    for ext in extensions:
        for file_path in root_path.rglob(f'*{ext}'):
            size_mb = file_path.stat().st_size / (1024 * 1024)
            if size_mb <= max_size_mb:
                files.append(str(file_path))

    return sorted(files)


print("\n📂 扫描文档...")
scan_start = time.time()
txt_files = find_files(DATA_PATH, MAX_FILE_SIZE_MB)

if not txt_files:
    print(f"❌ 未找到任何文本文件: {DATA_PATH}")
    sys.exit(1)

scan_time = time.time() - scan_start
print(f"✅ 找到 {len(txt_files)} 个文件 (扫描耗时: {scan_time:.2f}秒)")


# ====================================================================
# 第十三步：快速读取文件
# ====================================================================
def read_file_fast(file_path):
    """快速读取文件"""
    encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030', 'latin-1']

    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
                if content and content.strip():
                    return content
        except:
            continue

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            return content if content and content.strip() else None
    except:
        return None


# ====================================================================
# 第十四步：批量索引（带进度条）
# ====================================================================
print("\n" + "=" * 80)
print("📥 开始索引文档")
print("=" * 80)

index_start = time.time()
success = 0
failed = 0
skipped = 0

# 创建进度条
pbar = tqdm(total=len(txt_files), desc="索引进度", unit="文件")

# 分批处理
for i in range(0, len(txt_files), BATCH_SIZE):
    batch = txt_files[i:i + BATCH_SIZE]
    batch_num = i // BATCH_SIZE + 1
    total_batches = (len(txt_files) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\n📦 批次 {batch_num}/{total_batches}")

    for filepath in batch:
        filename = os.path.basename(filepath)

        try:
            content = read_file_fast(filepath)

            if content is None:
                skipped += 1
                pbar.update(1)
                continue

            # 截断超大内容
            if len(content) > 100000:
                content = content[:100000]

            # 插入
            rag.insert(content)
            success += 1
            pbar.update(1)

            time.sleep(SLEEP_BETWEEN_FILES)

        except KeyboardInterrupt:
            print("\n⚠️ 用户中断")
            pbar.close()
            sys.exit(1)
        except Exception as e:
            failed += 1
            pbar.update(1)
            print(f"\n  ❌ {filename[:30]}: {str(e)[:50]}")
            continue

    # 清理内存
    gc.collect()

pbar.close()

# ====================================================================
# 第十五步：索引统计
# ====================================================================
index_time = time.time() - index_start

print("\n" + "=" * 80)
print("📊 索引完成")
print("=" * 80)
print(f"✅ 成功: {success} 个")
print(f"❌ 失败: {failed} 个")
print(f"⏭️  跳过: {skipped} 个")
print(f"⏱️  耗时: {index_time / 60:.2f} 分钟")
if success > 0:
    print(f"⚡ 速度: {index_time / success:.2f} 秒/文件")

# ====================================================================
# 第十六步：查询（可选）
# ====================================================================
if not FAST_MODE and QUERY_PATH and os.path.exists(QUERY_PATH):
    print("\n" + "=" * 80)
    print("🔍 执行查询")
    print("=" * 80)

    try:
        df = pd.read_csv(QUERY_PATH)
        print(f"✅ 加载 {len(df)} 个问题")

        # 自动检测查询列
        query_col = None
        for col in ['query', 'question', '问题', 'Question', 'QUERY']:
            if col in df.columns:
                query_col = col
                break
        if query_col is None:
            query_col = df.columns[0]

        results = []
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="查询"):
            question = str(row[query_col]) if not pd.isna(row[query_col]) else ""
            if not question.strip():
                results.append({'query': question, 'answer': '空问题'})
                continue

            try:
                answer = rag.query(question)
                results.append({'query': question, 'answer': answer})
            except Exception as e:
                results.append({'query': question, 'answer': f"错误: {e}"})

        # 保存结果
        pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
        print(f"✅ 结果保存: {OUTPUT_PATH}")

    except Exception as e:
        print(f"❌ 查询失败: {e}")

# ====================================================================
# 第十七步：完成
# ====================================================================
total_time = time.time() - start_time

print("\n" + "=" * 80)
print("🎉 全部完成！")
print("=" * 80)
print(f"📊 索引: {success} 个文件")
print(f"💾 缓存: ./hf_cache/")
print(f"⏱️  总耗时: {total_time / 60:.2f} 分钟")
print("=" * 80)

print("\n✅ 按Enter键退出...")
input()