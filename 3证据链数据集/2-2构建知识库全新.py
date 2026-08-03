from pathlib import Path

import pandas as pd


# =========================
# 配置
# =========================

# 当前脚本所在目录下的 train.csv
INPUT_CSV = Path(r"1-1dataset_split\train.csv")

# 输出目录
OUTPUT_DIR = Path(r"1-2knowledge_sets")

# 知识集数量
NUM_KNOWLEDGE_SETS = 7

# 是否随机打乱
SHUFFLE = True

# 随机种子
RANDOM_SEED = 42

# 分隔线
SEPARATOR = "=" * 80


def format_post(post_id: int, label: str, text: str) -> str:
    """
    将一条数据转换成 TXT 知识格式。
    """

    return (
        f"{SEPARATOR}\n"
        f"Post ID: {post_id}\n"
        f"Label: {label}\n"
        f"{SEPARATOR}\n\n"
        f"{text.strip()}\n\n"
    )


def read_csv_with_fallback(file_path: Path) -> pd.DataFrame:
    """
    尝试使用多种编码读取 CSV。
    """

    encodings = [
        "utf-8-sig",
        "utf-8",
        "gb18030",
        "gbk",
    ]

    last_error = None

    for encoding in encodings:
        try:
            print(f"尝试使用 {encoding} 读取 CSV")
            return pd.read_csv(
                file_path,
                encoding=encoding,
            )
        except UnicodeDecodeError as error:
            last_error = error

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"无法读取文件，请检查 CSV 编码：{last_error}",
    )


def main() -> None:
    # =========================
    # 检查路径
    # =========================

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"没有找到输入文件：{INPUT_CSV.resolve()}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =========================
    # 读取 CSV
    # =========================

    df = read_csv_with_fallback(INPUT_CSV)

    print(f"\n原始数据数量：{len(df)}")
    print(f"原始列名：{df.columns.tolist()}")

    # 检查必需列
    required_columns = {"text", "label"}
    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"CSV 缺少必需列：{sorted(missing_columns)}"
        )

    # 只保留需要的列
    df = df[["text", "label"]].copy()

    # 处理空值
    df["text"] = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["label"] = (
        df["label"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
    )

    # 删除空文本
    before_count = len(df)

    df = df[
        df["text"] != ""
    ].reset_index(drop=True)

    removed_count = (
        before_count - len(df)
    )

    if removed_count > 0:
        print(f"删除空文本：{removed_count} 条")

    if len(df) == 0:
        raise ValueError("清洗后没有可用数据")

    # =========================
    # 随机打乱
    # =========================

    if SHUFFLE:
        df = df.sample(
            frac=1,
            random_state=RANDOM_SEED,
        ).reset_index(drop=True)

    # =========================
    # 生成 Post ID
    # =========================

    # 这是重新生成的全局 ID
    # 如果你希望保留 CSV 原有 ID，
    # 应该改成读取原 CSV 中的 ID 列
    df.insert(
        0,
        "post_id",
        range(1, len(df) + 1),
    )

    total_rows = len(df)

    if total_rows < NUM_KNOWLEDGE_SETS:
        raise ValueError(
            f"数据只有 {total_rows} 条，"
            f"无法划分为 {NUM_KNOWLEDGE_SETS} "
            f"个非空知识集"
        )

    # =========================
    # 计算每个知识集的数量
    # =========================

    base_size = (
        total_rows // NUM_KNOWLEDGE_SETS
    )

    remainder = (
        total_rows % NUM_KNOWLEDGE_SETS
    )

    print("\n开始划分知识集")
    print(f"知识集数量：{NUM_KNOWLEDGE_SETS}")
    print(f"总数据量：{total_rows}")
    print(f"每组基础数量：{base_size}")
    print(f"多出的数据量：{remainder}")

    summary = []
    start_index = 0

    # =========================
    # 写入 TXT 文件
    # =========================

    for set_number in range(
        1,
        NUM_KNOWLEDGE_SETS + 1,
    ):
        # 前 remainder 个知识集多分配一条
        current_size = (
            base_size
            + (
                1
                if set_number <= remainder
                else 0
            )
        )

        end_index = (
            start_index + current_size
        )

        current_df = df.iloc[
            start_index:end_index
        ]

        output_file = (
            OUTPUT_DIR
            / f"knowledge_set_{set_number}.txt"
        )

        with output_file.open(
            mode="w",
            encoding="utf-8",
            newline="\n",
        ) as file:
            for _, row in current_df.iterrows():
                content = format_post(
                    post_id=int(row["post_id"]),
                    label=str(row["label"]),
                    text=str(row["text"]),
                )

                file.write(content)

        first_post_id = int(
            current_df.iloc[0]["post_id"]
        )

        last_post_id = int(
            current_df.iloc[-1]["post_id"]
        )

        summary.append(
            {
                "知识集": set_number,
                "数据量": len(current_df),
                "起始Post ID": first_post_id,
                "结束Post ID": last_post_id,
                "文件": str(
                    output_file.resolve()
                ),
            }
        )

        print(
            f"知识集 {set_number}："
            f"{len(current_df)} 条，"
            f"已保存到：{output_file}"
        )

        start_index = end_index

    # =========================
    # 保存划分汇总
    # =========================

    summary_df = pd.DataFrame(summary)

    summary_file = (
        OUTPUT_DIR
        / "knowledge_sets_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n数据集划分完成")
    print(f"总数据量：{total_rows}")
    print(
        f"已划分数据量："
        f"{sum(item['数据量'] for item in summary)}"
    )
    print(
        f"输出目录："
        f"{OUTPUT_DIR.resolve()}"
    )
    print(
        f"划分汇总："
        f"{summary_file.resolve()}"
    )


if __name__ == "__main__":
    main()