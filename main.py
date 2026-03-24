"""
Module: main.py
Entry point for the Hybrid LLM Evaluation Pipeline.
Routes outputs through a fast math-based filter before falling back
to an OpenRouter LLM judge for nuanced grading.
"""

import os
import time
import logging
import pandas as pd
from src.evaluator import LLMEvaluator
from src.llm_judge import LLMJudge

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# Constants for our pipeline thresholds
SIMILARITY_THRESHOLD = 0.85  # Above this, we skip the API and assume it's correct
MAX_RETRIES = 3  # API fallback retries
DELAY_BETWEEN_CALLS = 1  # Seconds to sleep between API calls to respect rate limits


def evaluate_pipeline(data_path: str, output_path: str):
    """
    Executes the hybrid evaluation on a dataset.
    """
    logging.info("--- Starting Hybrid LLM Evaluation Pipeline ---")

    # 1. Initialize our two tiers
    try:
        math_evaluator = LLMEvaluator()
        ai_judge = LLMJudge(model_name="meta-llama/llama-3-8b-instruct")  # Swap model as needed
    except Exception as e:
        logging.error(f"Failed to initialize evaluators. Exiting. Error: {e}")
        return

    # 2. Load the dataset
    try:
        df = pd.read_csv(data_path)
        required_cols = ['test_id', 'prompt', 'expected_output', 'actual_output']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
    except Exception as e:
        logging.error(f"Dataset error: {e}")
        return

    # Prepare lists to hold our final grades
    final_scores = []
    final_reasonings = []
    eval_methods = []  # Track which tier graded the row

    logging.info(f"Loaded {len(df)} test cases. Beginning evaluation...")

    # 3. Iterate through the rows and route them
    for index, row in df.iterrows():
        prompt = str(row['prompt'])
        expected = str(row['expected_output'])
        actual = str(row['actual_output'])
        test_id = row['test_id']

        # Tier 1: Fast Math Check
        similarity_score = math_evaluator.calculate_similarity(expected, actual)

        if similarity_score >= SIMILARITY_THRESHOLD:
            # Fast Pass: The semantic overlap is high enough. Save the API call.
            logging.info(f"[Test {test_id}] Math Score: {similarity_score:.2f} -> FAST PASS")
            final_scores.append(5)  # 5/5 perfect score
            final_reasonings.append(f"Passed Tier 1 math check (Similarity: {similarity_score:.2f})")
            eval_methods.append("Math (TF-IDF)")
            continue

        # Tier 2: LLM Judge
        logging.info(f"[Test {test_id}] Math Score: {similarity_score:.2f} -> Routing to AI Judge...")

        # Implement a basic retry mechanism for network stability
        for attempt in range(MAX_RETRIES):
            result = ai_judge.evaluate_response(prompt, expected, actual)
            if result["score"] != 0 or attempt == MAX_RETRIES - 1:
                break
            logging.warning(f"Retrying API call for Test {test_id}... ({attempt + 1}/{MAX_RETRIES})")
            time.sleep(2)  # Backoff before retry

        final_scores.append(result["score"])
        final_reasonings.append(result["reasoning"])
        eval_methods.append("AI Judge")

        # Respect OpenRouter rate limits
        time.sleep(DELAY_BETWEEN_CALLS)

    # 4. Compile the results and export
    df['final_score'] = final_scores
    df['reasoning'] = final_reasonings
    df['evaluated_by'] = eval_methods

    df.to_csv(output_path, index=False)

    # 5. Display a high-level statistical summary
    avg_score = df['final_score'].mean()
    math_count = eval_methods.count("Math (TF-IDF)")
    ai_count = eval_methods.count("AI Judge")

    print("\n" + "=" * 40)
    print("      EVALUATION SUMMARY")
    print("=" * 40)
    print(f"Total Test Cases: {len(df)}")
    print(f"Average Pipeline Score: {avg_score:.2f} / 5.0")
    print(f"Fast Passed (Math): {math_count}")
    print(f"API Evaluated (AI Judge): {ai_count}")
    print(f"Report saved to: {output_path}")
    print("=" * 40)


if __name__ == "__main__":
    # Ensure your environment variables (OPENROUTER_API_KEY) are set before running
    input_csv = os.path.join("data", "test_cases.csv")
    output_csv = os.path.join("data", "evaluation_report.csv")

    # Create mock data directory if it doesn't exist to prevent crashes on fresh clones
    os.makedirs("data", exist_ok=True)

    evaluate_pipeline(input_csv, output_csv)