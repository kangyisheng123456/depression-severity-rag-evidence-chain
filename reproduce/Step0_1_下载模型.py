import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minirag import MiniRAG
from minirag.llm import (
    hf_model_complete,
    hf_embed,
)
from minirag.utils import EmbeddingFunc
from transformers import AutoModel, AutoTokenizer

# ============ 配置区 ============
MODEL_CHOICE = "PHI"  # PHI, GLM, MiniCPM, qwen
DATA_PATH = r"D:\3_python_project\2new_computer\26minirag\MiniRAG-main3\dataset\LiHua-World\data"
QUERY_PATH = "./my_dataset/qa/query_set.csv"
WORKING_DIR = "./my_working_dir"
OUTPUT_PATH = "./results.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# ================================

# 设置模型
MODEL_MAP = {
    "PHI": "microsoft/Phi-3.5-mini-instruct",
    "GLM": "THUDM/glm-edge-1.5b-chat",
    "MiniCPM": "openbmb/MiniCPM3-4B",
    "qwen": "Qwen/Qwen2.5-3B-Instruct"
}
LLM_MODEL = MODEL_MAP.get(MODEL_CHOICE)
if not LLM_MODEL:
    raise ValueError(f"未知模型: {MODEL_CHOICE}")

print(f"使用 LLM: {LLM_MODEL}")
print(f"使用 Embedding: {EMBEDDING_MODEL}")

# 创建工作目录
os.makedirs(WORKING_DIR, exist_ok=True)

# 初始化 RAG（本地模型）
print("正在加载模型（首次运行会自动下载）...")
rag = MiniRAG(
    working_dir=WORKING_DIR,
    llm_model_func=hf_model_complete,
    llm_model_max_token_size=200,
    llm_model_name=LLM_MODEL,
    embedding_func=EmbeddingFunc(
        embedding_dim=384,
        max_token_size=1000,
        func=lambda texts: hf_embed(
            texts,
            tokenizer=AutoTokenizer.from_pretrained(EMBEDDING_MODEL),
            embed_model=AutoModel.from_pretrained(EMBEDDING_MODEL),
        ),
    ),
)


# 索引文档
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


print("开始索引文档...")
txt_files = find_txt_files(DATA_PATH)
if not txt_files:
    print(f"错误: 在 {DATA_PATH} 中未找到任何 .txt 文件")
    sys.exit(1)

for idx, filepath in enumerate(txt_files):
    print(f"索引 [{idx + 1}/{len(txt_files)}]: {os.path.basename(filepath)}")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
            if content.strip():
                rag.insert(content)
    except Exception as e:
        print(f"  错误: {e}")

print(f"索引完成！共 {len(txt_files)} 个文件")

# 运行查询
if os.path.exists(QUERY_PATH):
    print(f"\n执行查询...")
    import pandas as pd

    df = pd.read_csv(QUERY_PATH)
    results = []
    for idx, row in df.iterrows():
        question = row['query']
        print(f"问答 [{idx + 1}/{len(df)}]: {question[:50]}...")
        try:
            answer = rag.query(question)
            results.append({'query': question, 'answer': answer})
        except Exception as e:
            results.append({'query': question, 'answer': f"ERROR: {e}"})

    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print(f"结果已保存到: {OUTPUT_PATH}")
else:
    print(f"跳过查询（未找到: {QUERY_PATH}）")

print("完成！")