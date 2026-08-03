from pathlib import Path

import pandas as pd


# =========================
# 配置
# =========================

# train.csv 路径
INPUT_CSV = Path(r"1-1dataset_split\train.csv")

# 7 个知识集的输出目录
OUTPUT_DIR = Path(r"1-2knowledge_sets")

# 知识集数量
NUM_KNOWLEDGE_SETS = 7

# 是否在划分前随机打乱数据
# True：随机打乱，且每次结果一致
# False：按照 train.csv 原始顺序划分
SHUFFLE = True

# 随机种子
RANDOM_SEED = 42

# 分隔线
SEPARATOR = "=" * 80


def format_post(post_id: int, label: str, text: str) -> str:
    """
    将一行数据转换成指定的知识文本格式。
    """
    return (
        f"{SEPARATOR}\n"
        f"Post ID: {post_id}\n"
        f"Label: {label}\n"
        f"{SEPARATOR}\n\n"
        f"{text.strip()}\n"
    )


def main() -> None:
    # 检查输入文件
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"没有找到输入文件：{INPUT_CSV.resolve()}"
        )

    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取 CSV
    # utf-8-sig 可以兼容带 BOM 的 UTF-8 CSV
    try:
        df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    except UnicodeDecodeError:
        # 某些 Windows CSV 可能采用 GBK 编码
        df = pd.read_csv(INPUT_CSV, encoding="gbk")

    print(f"原始数据数量：{len(df)}")
    print(f"列名：{df.columns.tolist()}")

    # 检查必需列
    required_columns = {"text", "label"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"CSV 缺少必需列：{sorted(missing_columns)}"
        )

    # 只保留需要的列，并复制，避免修改原始 DataFrame
    df = df[["text", "label"]].copy()

    # 删除 text 为空的数据
    before_drop = len(df)

    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].fillna("unknown").astype(str)

    df = df[df["text"].str.strip() != ""].reset_index(drop=True)

    removed_count = before_drop - len(df)
    if removed_count > 0:
        print(f"已删除空文本数据：{removed_count} 条")

    # 随机打乱
    if SHUFFLE:
        df = df.sample(
            frac=1,
            random_state=RANDOM_SEED
        ).reset_index(drop=True)

    # 添加全局 Post ID，从 1 开始
    # 即使划分到不同知识集，Post ID 也不会重复
    df.insert(0, "post_id", range(1, len(df) + 1))

    total_rows = len(df)

    if total_rows < NUM_KNOWLEDGE_SETS:
        raise ValueError(
            f"数据只有 {total_rows} 条，无法划分为 "
            f"{NUM_KNOWLEDGE_SETS} 个非空知识集。"
        )

    # 计算每个知识集的数据量
    base_size = total_rows // NUM_KNOWLEDGE_SETS
    remainder = total_rows % NUM_KNOWLEDGE_SETS

    print("\n开始划分知识集：")
    print(f"知识集数量：{NUM_KNOWLEDGE_SETS}")
    print(f"每个知识集基础数量：{base_size}")
    print(f"需要额外分配的数据：{remainder}")

    start_index = 0
    summary = []

    for set_number in range(1, NUM_KNOWLEDGE_SETS + 1):
        # 当前知识集的数据量
        # 如果不能整除，则将余数依次分给前面的知识集
        current_size = base_size + (1 if set_number <= remainder else 0)
        end_index = start_index + current_size

        current_df = df.iloc[start_index:end_index]

        output_file = OUTPUT_DIR / f"knowledge_set_{set_number}.txt"

        # 写入知识集文本
        with output_file.open(
            mode="w",
            encoding="utf-8",
            newline="\n"
        ) as file:
            for _, row in current_df.iterrows():
                post_text = format_post(
                    post_id=int(row["post_id"]),
                    label=row["label"],
                    text=row["text"]
                )

                file.write(post_text)
                file.write("\n")

        first_post_id = int(current_df.iloc[0]["post_id"])
        last_post_id = int(current_df.iloc[-1]["post_id"])

        summary.append(
            {
                "知识集": set_number,
                "数据量": len(current_df),
                "起始Post ID": first_post_id,
                "结束Post ID": last_post_id,
                "文件": str(output_file)
            }
        )

        print(
            f"知识集 {set_number}："
            f"{len(current_df)} 条，"
            f"已保存到 {output_file}"
        )

        start_index = end_index

    # 保存划分信息
    summary_df = pd.DataFrame(summary)
    summary_file = OUTPUT_DIR / "knowledge_sets_summary.csv"
    summary_df.to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n数据集划分完成。")
    print(f"总数据量：{total_rows}")
    print(f"已划分数据量：{sum(item['数据量'] for item in summary)}")
    print(f"输出目录：{OUTPUT_DIR.resolve()}")
    print(f"划分汇总：{summary_file}")


if __name__ == "__main__":
    main()