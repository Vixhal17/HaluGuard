"""Unit tests for evaluation/evaluate.py."""

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from evaluation import evaluate


def test_compute_label_metrics_handles_perfect_and_zero_cases() -> None:
    """Precision, recall, and F1 calculate accurately including zero denominators."""
    truth = pd.Series(["CONTRADICTED", "SUPPORTED", "CONTRADICTED", "NOT ENOUGH INFO"])
    pred = pd.Series(["CONTRADICTED", "CONTRADICTED", "SUPPORTED", "NOT ENOUGH INFO"])

    p, r, f1 = evaluate._compute_label_metrics(truth, pred, "CONTRADICTED")
    assert p == pytest.approx(0.5)
    assert r == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)

    p_zero, r_zero, f1_zero = evaluate._compute_label_metrics(
        pd.Series(["SUPPORTED"]), pd.Series(["SUPPORTED"]), "CONTRADICTED"
    )
    assert (p_zero, r_zero, f1_zero) == (0.0, 0.0, 0.0)


def test_score_results_requires_annotated_rows_and_prints_metrics(
    tmp_path: Path, capsys: Any
) -> None:
    """score_results errors on empty manual_label and prints confusion matrix when filled."""
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(
        [
            {
                "question": "Q1",
                "claim": "C1",
                "evidence": "E1",
                "llm_label": "SUPPORTED",
                "nli_label": "SUPPORTED",
                "manual_label": "",
            }
        ]
    ).to_csv(empty_csv, index=False)

    with pytest.raises(ValueError, match="manual_label"):
        evaluate.score_results(empty_csv)

    filled_csv = tmp_path / "filled.csv"
    pd.DataFrame(
        [
            {
                "question": "Q1",
                "claim": "C1",
                "evidence": "E1",
                "llm_label": "CONTRADICTED",
                "nli_label": "SUPPORTED",
                "manual_label": "CONTRADICTED",
            },
            {
                "question": "Q2",
                "claim": "C2",
                "evidence": "E2",
                "llm_label": "SUPPORTED",
                "nli_label": "SUPPORTED",
                "manual_label": "SUPPORTED",
            },
        ]
    ).to_csv(filled_csv, index=False)

    evaluate.score_results(filled_csv)
    captured = capsys.readouterr().out
    assert "Scored claims: 2 of 2" in captured
    assert "LLM Judge Confusion Matrix" in captured
    assert "NLI Model Confusion Matrix" in captured
