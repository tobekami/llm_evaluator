"""
Module: test_main.py
Integration tests for the hybrid evaluation pipeline.
Ensures the routing logic correctly skips or triggers the OpenRouter API based on math scores.
"""

import os
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from main import evaluate_pipeline


@pytest.fixture
def mock_csv_paths(tmp_path):
    """Creates temporary input and output CSV paths for testing without cluttering the repo."""
    input_path = tmp_path / "test_cases.csv"
    output_path = tmp_path / "evaluation_report.csv"

    # Create a dummy dataset with two test cases
    df = pd.DataFrame({
        'test_id': [1, 2],
        'prompt': ["What is 2+2?", "Explain gravity."],
        'expected_output': ["4", "A force of attraction."],
        'actual_output': ["Four", "Gravity makes things fall."]
    })
    df.to_csv(input_path, index=False)

    return str(input_path), str(output_path)


@patch('main.LLMJudge')
@patch('main.LLMEvaluator')
def test_evaluate_pipeline_routing(MockEvaluator, MockJudge, mock_csv_paths):
    """
    Tests that the pipeline correctly routes high math scores to the fast-pass
    and low math scores to the AI Judge.
    """
    input_path, output_path = mock_csv_paths

    # 1. Setup the Math Mock
    mock_math_instance = MagicMock()
    # First call returns 0.99 (Should trigger Fast Pass and skip API)
    # Second call returns 0.40 (Should trigger API routing)
    mock_math_instance.calculate_similarity.side_effect = [0.99, 0.40]
    MockEvaluator.return_value = mock_math_instance

    # 2. Setup the AI Judge Mock
    mock_judge_instance = MagicMock()
    # The API should only be called once (for the second row)
    mock_judge_instance.evaluate_response.return_value = {"score": 3, "reasoning": "Partial."}
    MockJudge.return_value = mock_judge_instance

    # 3. Execute the pipeline
    evaluate_pipeline(input_path, output_path)

    # 4. Assertions to verify our routing logic
    assert os.path.exists(output_path), "Output CSV was not created."

    results_df = pd.read_csv(output_path)

    # Check Row 1: Fast Pass
    assert results_df.iloc[0]['final_score'] == 5.0
    assert "Math (TF-IDF)" in results_df.iloc[0]['evaluated_by']

    # Check Row 2: API Fallback
    assert results_df.iloc[1]['final_score'] == 3.0
    assert "AI Judge" in results_df.iloc[1]['evaluated_by']

    # Crucial cost-saving check: Ensure the API was strictly called only ONE time
    mock_judge_instance.evaluate_response.assert_called_once()