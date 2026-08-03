"""Build the independent MiniRAG graph for gpt-5.6-terra only."""

from Step_9_single_common import run_single_model


MODEL = "gpt-5.6-terra"


if __name__ == "__main__":
    run_single_model(MODEL)
