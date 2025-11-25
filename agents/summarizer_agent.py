# agents/summarizer_agent.py

import google.generativeai as genai
import json

class SummarizerAgent:
    """
    Summarizes events and text using Google Gemini LLM.
    """

    def __init__(self, api_key: str = None):
        if api_key:
            genai.configure(api_key=api_key)
        self.model = "models/gemini-2.0-flash-001"
    
    def summarize_text(self, text: str) -> str:
        """Simple text summarization"""
        try:
            model = genai.GenerativeModel(self.model)
            response = model.generate_content(
                f"Please summarize the following text concisely:\n\n{text}",
                generation_config=genai.types.GenerationConfig(
                    temperature=0.2,
                    max_output_tokens=1000
                )
            )
            return response.text
        except Exception as e:
            return f"Summary error: {str(e)}"

    def summarize_events(self, events: list):
        """Structured event categorization (your original method)"""
        if not events:
            return {}

        texts = "\n---\n".join(events)

        prompt = f"""
You are an expert financial historian.

Summarize the following company events into categories:

1. Major Breakthroughs
2. Innovations
3. Acquisitions & Strategy Shifts
4. Scandals, Fraud, Controversies
5. Legal & Regulatory Problems
6. Major Failures or Crises
7. Key Turning Points (positive or negative)

Events:
{texts}

Return a structured JSON output.
"""

        try:
            model = genai.GenerativeModel(self.model)
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.2,
                    max_output_tokens=1500
                )
            )
            return response.text
        except Exception as e:
            return {"error": str(e)}