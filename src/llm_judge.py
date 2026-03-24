"""
Module: llm_judge.py
Provides a robust LLM-as-a-Judge evaluator using OpenRouter's API.
Scores semantic and logical accuracy between an expected ground-truth
answer and an actual model output.
"""

import os
import json
import logging
from typing import Dict, Any
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# Configure basic logging for debugging and tracking
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


class LLMJudge:
    """
    Evaluates chatbot outputs by passing them to a Judge LLM via OpenRouter.
    Enforces a strict grading rubric and structured JSON outputs.
    """

    def __init__(self, model_name: str = "stepfun/step-3.5-flash:free"):
        """
        Initializes the judge with the specified OpenRouter model.

        Parameters:
            model_name (str): The specific LLM model to use as the judge.
                              Uses standard OpenRouter naming conventions.
        """
        try:
            # Initialize the client pointing to OpenRouter's endpoint
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY")
            )
            self.model = model_name

            # OpenRouter specific headers for analytics and routing
            self.extra_headers = {
                "HTTP-Referer": os.getenv("APP_URL", "http://localhost"),
                "X-Title": os.getenv("APP_NAME", "LLM_Evaluator")
            }
        except Exception as e:
            logging.error(f"Failed to initialize OpenRouter Client: {e}")
            raise

    def build_evaluation_prompt(self, prompt: str, expected: str, actual: str) -> str:
        """
        Constructs the strict rubric and context for the judge model.

        Parameters:
            prompt (str): The original question asked to the chatbot.
            expected (str): The ground truth answer.
            actual (str): The chatbot's actual response.

        Returns:
            str: The fully formatted prompt for the judge.
        """
        return f"""
        You are an impartial, expert evaluator of AI models.
        Your task is to grade the 'Actual Output' against the 'Expected Output' based on the original 'Prompt'.

        [Original Prompt]: {prompt}
        [Expected Output (Ground Truth)]: {expected}
        [Actual Output (To be evaluated)]: {actual}

        Evaluate the Actual Output on a scale of 0 to 5:
        5 - Perfect semantic match. Captures the exact meaning and nuance.
        4 - Highly accurate, but slightly verbose or missing minor, non-critical details.
        3 - Partially correct. Captures some truth but misses key elements.
        2 - Mostly incorrect, but touches on relevant keywords.
        1 - Completely incorrect or completely irrelevant.
        0 - Refusal to answer, catastrophic hallucination, or blank.

        You MUST return your evaluation strictly as a valid JSON object with exactly two keys:
        "score": (integer between 0 and 5)
        "reasoning": (a brief, 1-2 sentence explanation of the score)

        Do not include markdown blocks, just the raw JSON.
        """

    def evaluate_response(self, prompt: str, expected: str, actual: str) -> Dict[str, Any]:
        """
        Calls the OpenRouter API to evaluate the given inputs.

        Parameters:
            prompt (str): Original user prompt.
            expected (str): Ground truth expected answer.
            actual (str): The actual output from the chatbot.

        Returns:
            dict: A dictionary containing 'score' (int) and 'reasoning' (str).
        """
        # Edge case handling: Catch empty strings before burning API credits
        if not isinstance(actual, str) or not actual.strip():
            return {"score": 0, "reasoning": "Actual output was completely empty or invalid."}

        eval_prompt = self.build_evaluation_prompt(prompt, expected, actual)

        try:
            # We enforce JSON output directly from the API.
            # Note: Not all OpenRouter models support 'response_format'.
            # If using a model that doesn't, remove that parameter and rely on prompt engineering.
            response = self.client.chat.completions.create(
                model=self.model,
                extra_headers=self.extra_headers,
                messages=[
                    {"role": "system", "content": "You are a strict, JSON-only outputting grading API."},
                    {"role": "user", "content": eval_prompt}
                ],
                temperature=0.0  # Strict zero temperature for maximum determinism
            )

            # Extract the raw string returned by the LLM
            result_str = response.choices[0].message.content.strip()

            # Defensive parsing: some models wrap JSON in markdown blockticks despite instructions
            if result_str.startswith("```json"):
                result_str = result_str.replace("```json", "").replace("```", "").strip()

            result_json = json.loads(result_str)

            # Sanitize inputs to ensure the schema matches our expectations
            score = int(result_json.get("score", 0))
            reasoning = str(result_json.get("reasoning", "Failed to parse reasoning."))

            return {"score": score, "reasoning": reasoning}

        except json.JSONDecodeError as e:
            logging.error(f"Failed to parse JSON from LLM response: {e}. Raw output: {result_str}")
            return {"score": 0, "reasoning": "Judge returned malformed JSON."}
        except Exception as e:
            logging.error(f"OpenRouter API Error during evaluation: {e}")
            return {"score": 0, "reasoning": f"Evaluation failed due to exception: {str(e)}"}