# Mini-RAG Pipeline

## Setup

1. Install dependencies:
   pip install -r requirements.txt

2. Add your Gemini API key in pipeline.py and api.py:
   GEMINI_API_KEY = "YOUR_KEY_HERE"

## Run the pipeline

   python pipeline.py

This generates all artifacts in artifacts/

## Validate artifacts

   python validate.py

## Run the API (stretch goal)

   python api.py
   # Then POST to http://localhost:5000/answer
   # Body: {"question": "How long do bank withdrawals take?"}

## LLM usage

This pipeline uses Google Gemini (gemini-1.5-flash) for answer generation only.
Chunking, retrieval, and evaluation are all deterministic code — no LLM involved.
All LLM calls are logged to llm_calls.jsonl.
