"""
Module: test_llm_judge.py
Unit tests for the LLMJudge class.
Utilizes mocking to simulate OpenRouter API responses, ensuring tests run
instantly and cost zero credits.
"""

import pytest
from unittest.mock import patch, MagicMock
from src.llm_judge import LLMJudge


# We patch the OpenAI client where it is imported inside llm_judge.py
@patch('src.llm_judge.OpenAI')
def test_evaluate_response_perfect_match(mock_openai_class):
    """
    Test that a perfectly logical match correctly parses the JSON return
    from the OpenRouter API.
    """
    # 1. Build the mock chain to simulate the API response structure
    mock_client_instance = MagicMock()
    mock_response = MagicMock()

    # Simulate the LLM returning a perfect score in raw JSON format
    mock_response.choices[0].message.content = '{"score": 5, "reasoning": "Perfect semantic match."}'

    # Wire the mock response to the completions.create method
    mock_client_instance.chat.completions.create.return_value = mock_response
    mock_openai_class.return_value = mock_client_instance

    # 2. Execute the evaluation
    judge = LLMJudge(model_name="meta-llama/llama-3-8b-instruct")
    result = judge.evaluate_response(
        prompt="What is a car?",
        expected="A vehicle.",
        actual="An automobile used for transport."
    )

    # 3. Assert our assumptions
    assert result["score"] == 5
    assert "Perfect" in result["reasoning"]

    # Ensure the API was actually "called" exactly once during the evaluation
    mock_client_instance.chat.completions.create.assert_called_once()


@patch('src.llm_judge.OpenAI')
def test_json_cleanup_markdown(mock_openai_class):
    """
    Test defensive parsing to ensure the system doesn't crash if the OpenRouter
    model ignores instructions and wraps the JSON in markdown backticks.
    """
    mock_client_instance = MagicMock()
    mock_response = MagicMock()

    # Simulate a messy, markdown-wrapped API response using a proper multiline string.
    # This replaces the broken syntax and provides the exact data the assertions expect.
    mock_response.choices[0].message.content = '''```json
    {"score": 3, "reasoning": "Missing context in the actual response."}
    ```'''

    # Wire up the mocked response
    mock_client_instance.chat.completions.create.return_value = mock_response
    mock_openai_class.return_value = mock_client_instance

    # Initialize the judge and run the evaluation
    judge = LLMJudge()
    result = judge.evaluate_response("Prompt", "Expected", "Actual")

    # The defensive strip logic in llm_judge.py should catch this, strip the markdown,
    # and parse the underlying JSON correctly.
    assert result["score"] == 3
    assert "context" in result["reasoning"]


# We DO NOT need to patch the API here because the function should catch the empty string
# and return an automatic 0 before the OpenRouter API is ever triggered.
def test_evaluate_empty_actual_output():
    """
    Test robustness and cost-saving measures when the actual output is missing.
    """
    # Initialize without needing mocked API keys since it shouldn't hit the network.
    # We bypass the initialization check by wrapping in a try-except block to catch
    # environment variable errors if OPENROUTER_API_KEY is missing locally.
    try:
        judge = LLMJudge()

        # Pass a string with only whitespace to trigger the early-exit condition
        result = judge.evaluate_response("What is the capital?", "Paris", "   ")

        # Verify that the system aborted the API call and returned the default failure state
        assert result["score"] == 0
        assert "empty" in result["reasoning"].lower()
    except Exception as e:
        pytest.fail(f"Initialization or evaluation failed on empty input: {e}")