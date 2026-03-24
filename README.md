***

# Hybrid LLM Evaluator

A lightweight, cost-optimized framework for evaluating the accuracy of Large Language Models (LLMs) and chatbots. 

This project uses a **Hybrid Evaluation Pipeline** to score actual LLM outputs against expected ground-truth answers. It routes responses through a blazingly fast mathematical filter (TF-IDF & Cosine Similarity) and only falls back to a deterministic "LLM-as-a-Judge" via OpenRouter for nuanced, complex grading.

## Key Features
* **Tier 1 (The Math):** Uses `scikit-learn` to instantly pass exact or highly similar structural matches, saving API costs and execution time.
* **Tier 2 (The AI Judge):** Integrates with OpenRouter to grade logic, nuance, and semantic meaning using a strict 0-5 JSON rubric.
* **Cost-Optimized Routing:** Only sends ambiguous or low-similarity answers to the API.
* **Resilient:** Includes robust error handling, defensive JSON parsing, and automatic API retries.
* **Test-Driven:** Fully covered by mocked unit tests and integration tests using `pytest`.

## Prerequisites
* Python 3.13+
* An [OpenRouter](https://openrouter.ai/) API Key

## Setup Instructions

**1. Clone the repository and navigate into it**
```bash
git clone https://github.com/tobekami/llm_evaluator.git
cd llm-evaluator
```

**2. Create and activate a virtual environment**
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Mac/Linux:
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure Environment Variables**
Copy the example environment file and add your actual API key:
```bash
cp .env.example .env
```
Open `.env` and set your `OPENROUTER_API_KEY`.

## Usage

**1. Prepare your Test Data**
Add your test cases to `data/test_cases.csv`. You must maintain the following headers exactly: 
`test_id`, `prompt`, `expected_output`, `actual_output`.

**2. Run the Pipeline**
Execute the main script to start grading:
```bash
python main.py
```

**3. View the Results**
The pipeline will output a statistical summary in your terminal and generate a detailed `data/evaluation_report.csv` containing the final scores and the AI's reasoning for each test case.

## Running Tests
To ensure the evaluator logic is sound and the routing thresholds are working, run the unit and integration test suite. *Note: These tests are fully mocked and will not consume OpenRouter credits.*

```bash
pytest -v
```

## Project Structure
* `main.py` - The hybrid routing pipeline and entry point.
* `src/evaluator.py` - The classical NLP math engine (TF-IDF/Cosine Similarity).
* `src/llm_judge.py` - The OpenRouter API integration and prompt rubric.
* `tests/` - Mocked unit and integration tests.
* `data/` - Directory for input datasets and output CSV reports.

***