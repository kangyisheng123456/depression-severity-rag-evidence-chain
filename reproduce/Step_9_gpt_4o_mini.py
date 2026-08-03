"""Build the independent MiniRAG graph for gpt-4o-mini only."""

from Step_9_single_common import run_single_model


MODEL = "gpt-4o-mini"


if __name__ == "__main__":
    run_single_model(MODEL)
