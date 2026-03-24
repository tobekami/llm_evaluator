"""
Module: evaluator.py
Provides robust, modular classes for evaluating LLM text outputs against expected baseline answers.
"""

import logging
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


class LLMEvaluator:
    """
    A class to evaluate chatbot outputs using TF-IDF and Cosine Similarity.
    """

    def __init__(self):
        """Initializes the evaluator with a standard TF-IDF vectorizer."""
        # Stop words are removed to focus the vectorization on core semantic meaning
        self.vectorizer = TfidfVectorizer(stop_words='english')

    def calculate_similarity(self, expected: str, actual: str) -> float:
        """
        Calculates the cosine similarity between an expected and actual string.

        Parameters:
            expected (str): The ground truth expected answer.
            actual (str): The actual output from the LLM.

        Returns:
            float: A similarity score between 0.0 (no similarity) and 1.0 (exact match).
        """
        try:
            # Handle edge cases where inputs might be empty or null
            if not isinstance(expected, str) or not isinstance(actual, str):
                return 0.0
            if not expected.strip() or not actual.strip():
                return 0.0

            # Fit and transform the texts into TF-IDF vectors
            tfidf_matrix = self.vectorizer.fit_transform([expected, actual])

            # Compute cosine similarity between the two vectors
            similarity_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])

            return round(float(similarity_matrix[0][0]), 4)

        except Exception as e:
            logging.error(f"Error calculating similarity: {e}")
            return 0.0

    def evaluate_dataset(self, filepath: str) -> pd.DataFrame:
        """
        Loads a dataset and computes similarity scores for all test cases.

        Parameters:
            filepath (str): Path to the CSV file containing test cases.

        Returns:
            pd.DataFrame: The dataframe with an appended 'similarity_score' column.
        """
        try:
            df = pd.read_csv(filepath)

            # Ensure required columns exist to prevent runtime crashes
            required_cols = ['test_id', 'prompt', 'expected_output', 'actual_output']
            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(f"Missing required column: {col}")

            # Apply the similarity calculation row by row
            # For massive datasets, this could be optimized via batch vectorization
            df['similarity_score'] = df.apply(
                lambda row: self.calculate_similarity(row['expected_output'], row['actual_output']),
                axis=1
            )

            logging.info("Dataset evaluation complete.")
            return df

        except FileNotFoundError:
            logging.error(f"Dataset not found at path: {filepath}")
            return pd.DataFrame()
        except Exception as e:
            logging.error(f"Failed to evaluate dataset: {e}")
            return pd.DataFrame()