"""Step9 model-specific entry-point guide.

Run exactly one of the following scripts. This file intentionally does not
start API calls, so accidentally running Step_9.py cannot launch four models.
"""

from pathlib import Path


ALLOWED_MODELS = {

    "gpt-4o-mini",

    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",

    "gemini-3.5-flash-lite",

    "qwen3.5-plus",

    "deepseek-v4-flash",
}


def main() -> None:
    reproduce_dir = Path(__file__).resolve().parent
    print("Step9 has been split into four independent graph builders.")
    print("Run one model-specific script at a time:\n")
    for script_name in ENTRY_SCRIPTS:
        print(f"  {reproduce_dir / script_name}")
    print("\nEach script writes to its own graph, log, and summary paths.")


if __name__ == "__main__":
    main()
