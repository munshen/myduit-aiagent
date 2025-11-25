# test_pipeline.py

"""
Test runner for the full Gemini-driven financial analysis pipeline.

Run:
    $env:GOOGLE_API_KEY = "your-key"
    python test_pipeline.py
"""

import os
import json
from agents.analysis_agent import FullAnalysisAgent

def main():
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        print("ERROR: GOOGLE_API_KEY not set.")
        return

    agent = FullAnalysisAgent(google_api_key=key)

    ticker = "AAPL"
    start = "2023-01-01"
    end = "2024-01-01"

    print(f"Running pipeline for {ticker}...")

    result = agent.analyze(ticker, start, end)

    print("\n=== Final Assessment ===")
    print(result["final_assessment"])

    with open(f"analysis_{ticker}.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved: analysis_{ticker}.json")

if __name__ == "__main__":
    main()
