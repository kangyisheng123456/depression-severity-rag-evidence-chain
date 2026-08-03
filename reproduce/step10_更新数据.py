from pathlib import Path
import shutil


SOURCE_ROOT = Path(
    r"D:\3_python_project\3codex程序\MiniRAG-main3\dataset\LiHua-World\data"
)


OUTPUT_DIR = Path(
    r"D:\3_python_project\3codex程序\MiniRAG-main3\dataset\LiHua-World\data_incremental"
)


CHECKPOINTS = [
    100,
    200,
    300,
    400,
    500
]


def main():

    if OUTPUT_DIR.exists():
        shutil.rmtree(
            OUTPUT_DIR
        )

    OUTPUT_DIR.mkdir(
        parents=True
    )


    all_files = []


    for checkpoint in CHECKPOINTS:

        folder = (
            SOURCE_ROOT /
            f"data_{checkpoint}"
        )

        print(
            "读取:",
            folder
        )


        files = sorted(
            folder.glob("*.txt")
        )


        print(
            "数量:",
            len(files)
        )


        all_files.extend(files)



    print(
        "总文件:",
        len(all_files)
    )



    # 去重
    unique_files = []

    seen = set()


    for f in all_files:

        content = f.read_text(
            encoding="utf-8"
        )


        if content not in seen:

            seen.add(content)

            unique_files.append(f)



    print(
        "去重后:",
        len(unique_files)
    )



    for idx,file in enumerate(
        unique_files,
        start=1
    ):

        target = (
            OUTPUT_DIR /
            f"doc_{idx:04d}.txt"
        )


        shutil.copy2(
            file,
            target
        )


    print(
        "完成:",
        OUTPUT_DIR
    )


if __name__=="__main__":
    main()