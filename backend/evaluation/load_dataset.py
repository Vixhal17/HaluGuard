"""Loads a reproducible subset of questions from the TruthfulQA dataset."""

from datasets import load_dataset

DEFAULT_SAMPLE_SIZE = 50
DEFAULT_RANDOM_SEED = 42


def load_truthfulqa_questions(
    count: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_RANDOM_SEED,
) -> list[str]:
    """Load `count` shuffled questions from TruthfulQA's generation split."""
    dataset = load_dataset("truthful_qa", "generation", split="validation")
    shuffled = dataset.shuffle(seed=seed)
    limit = min(count, len(shuffled))
    subset = shuffled.select(range(limit))
    return [
        str(row["question"]).strip()
        for row in subset
        if str(row.get("question", "")).strip()
    ]
