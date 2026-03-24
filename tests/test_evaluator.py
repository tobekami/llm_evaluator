"""
Module: test_evaluator.py
Unit tests for the LLMEvaluator class.
"""

import pytest
from src.evaluator import LLMEvaluator

def test_exact_match():
    """Test that identical strings return a high similarity score."""
    evaluator = LLMEvaluator()
    score = evaluator.calculate_similarity("The sky is blue.", "The sky is blue.")
    assert score > 0.99  # Account for minor floating point differences

def test_different_meaning():
    """Test that completely different strings return a low score."""
    evaluator = LLMEvaluator()
    score = evaluator.calculate_similarity("The sky is blue.", "Apples are delicious.")
    assert score < 0.1

def test_empty_strings():
    """Test robustness against empty string inputs."""
    evaluator = LLMEvaluator()
    score = evaluator.calculate_similarity("", "Something")
    assert score == 0.0