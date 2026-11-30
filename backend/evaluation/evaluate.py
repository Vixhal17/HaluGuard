"""Runs batch evaluation on TruthfulQA and scores predictions against manual labels."""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

# Allow running directly as `python evaluation/evaluate.py` from backend/.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from evaluation.load_dataset import DEFAULT_SAMPLE_SIZE, load_truthfulqa_questions
from pipeline.claim_splitter import split_claims
from pipeline.generator import generate_answer
from pipeline.retriever import get_evidence
from pipeline.verifier import verify_claim, verify_claim_nli

LABELS = ("SUPPORTED", "CONTRADICTED", "NOT ENOUGH INFO")
CSV_COLUMNS = ["question", "claim", "evidence", "llm_label", "nli_label", "manual_label"]
DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent / "results.csv"
REQUEST_DELAY_SECONDS = 1.5


def _print_run_summary(df: pd.DataFrame, num_questions: int, times: list[float]) -> None:
    """Print aggregate label distributions, latency, and verifier agreement."""
    total_claims = len(df)
    print(f"\nTotal claims: {total_claims}")
    if total_claims == 0 or num_questions == 0:
        return

    for column, title in (("llm_label", "LLM Judge"), ("nli_label", "NLI Model")):
        print(f"\n{title} label distribution:")
        for label in LABELS:
            pct = (df[column] == label).sum() / total_claims * 100
            print(f"  {label}: {pct:.1f}%")

    avg_time = sum(times) / len(times) if times else 0.0
    agreement = (df["llm_label"] == df["nli_label"]).sum() / total_claims * 100
    print(f"\nAverage claims per answer: {total_claims / num_questions:.2f}")
    print(f"Average time per question: {avg_time:.2f}s")
    print(f"LLM vs NLI agreement: {agreement:.1f}%")


def _compute_label_metrics(
    truth: pd.Series, predicted: pd.Series, target_label: str = "CONTRADICTED"
) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 for a single target verdict label."""
    y_true = truth == target_label
    y_pred = predicted == target_label
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _print_confusion_matrix(truth: pd.Series, predicted: pd.Series, title: str) -> None:
    """Print a 3x3 confusion matrix of actual (rows) vs predicted (columns)."""
    print(f"\n{title} Confusion Matrix (rows=manual, cols=predicted):")
    print("Actual \\ Pred | SUPPORTED | CONTRADICTED | NOT ENOUGH INFO")
    for actual in LABELS:
        counts = [
            int(((truth == actual) & (predicted == pred)).sum()) for pred in LABELS
        ]
        print(f"{actual:<15} | {counts[0]:>9} | {counts[1]:>12} | {counts[2]:>15}")


def run_evaluation(output_path: Path, limit: int = DEFAULT_SAMPLE_SIZE) -> None:
    """Run generation, splitting, retrieval, and both verifiers on sampled questions."""
    questions = load_truthfulqa_questions(count=limit)
    rows: list[dict[str, str]] = []
    times: list[float] = []
    processed = 0

    for idx, question in enumerate(questions):
        print(f"[{idx + 1}/{len(questions)}] {question}")
        start = time.perf_counter()
        try:
            claims = split_claims(generate_answer(question))
            for claim in claims:
                evidence = get_evidence(claim)["evidence"]
                rows.append({
                    "question": question,
                    "claim": claim,
                    "evidence": evidence,
                    "llm_label": verify_claim(claim, evidence)["label"],
                    "nli_label": verify_claim_nli(claim, evidence)["label"],
                    "manual_label": "",
                })
            processed += 1
            times.append(time.perf_counter() - start)
        except Exception as exc:
            print(f"  Skipped due to error: {exc}")
        if idx < len(questions) - 1:
            time.sleep(REQUEST_DELAY_SECONDS)

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} claims to {output_path}")
    _print_run_summary(df, processed, times)


def score_results(csv_path: Path) -> None:
    """Score all labels and print confusion matrices against manual_label."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Results file not found: {csv_path}")

    df = pd.read_csv(csv_path, keep_default_na=False)
    df["manual_label"] = df["manual_label"].astype(str).str.strip().str.upper()
    annotated = df[df["manual_label"] != ""]
    if annotated.empty:
        raise ValueError("No rows have a manual_label filled in yet.")

    print(f"Scored claims: {len(annotated)} of {len(df)}")
    for column, title in (("llm_label", "LLM Judge"), ("nli_label", "NLI Model")):
        preds = annotated[column].astype(str).str.strip().str.upper()
        print(f"\n{title} per-class metrics:")
        for label in LABELS:
            p, r, f1 = _compute_label_metrics(annotated["manual_label"], preds, label)
            print(f"  {label:<15} -> Precision: {p:.3f}, Recall: {r:.3f}, F1: {f1:.3f}")
        _print_confusion_matrix(annotated["manual_label"], preds, title)


def main() -> None:
    """Parse CLI arguments and run evaluation or scoring."""
    parser = argparse.ArgumentParser(description="Evaluate LLM and NLI claim verifiers on TruthfulQA.")
    parser.add_argument("--score", action="store_true", help="Score predictions against manual_label.")
    parser.add_argument("--file", type=Path, default=DEFAULT_RESULTS_PATH, help="Path to results CSV.")
    parser.add_argument("--limit", type=int, default=DEFAULT_SAMPLE_SIZE, help="Number of questions to evaluate.")
    args = parser.parse_args()
    score_results(args.file) if args.score else run_evaluation(args.file, limit=args.limit)


if __name__ == "__main__":
    main()
