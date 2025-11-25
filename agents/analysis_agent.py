# agents/analysis_agent.py

"""
FullAnalysisAgent orchestrates Phase1..3 pieces:
- fetch market, news, filings
- produce summaries (news + filings + fundamentals)
- embed summaries and save to FAISS (vector store)
- run simple sentiment aggregation
- ask Google Gemini LLM to produce a final judgement (Bullish / Bearish / Neutral) with short rationale

Requires environment variable:
GOOGLE_API_KEY

Uses your existing agents:
- agents.market_agent.MarketDataAgent
- agents.news_agent.NewsAgent
- agents.filings_agent.FilingsAgent
- agents.embedding_agent.EmbeddingAgent
- agents.vector_agent.VectorStoreAgent (or VectorAgent class name variant)
- agents.summarizer_agent.SummarizerAgent (if present; fallback available)
"""

import os
import json
import time
from typing import Dict, Any

import google.generativeai as genai

# Import your agents (assumes they exist in agents/)
from agents.market_agent import MarketDataAgent
from agents.news_agent import NewsAgent
from agents.filings_agent import FilingsAgent

# Phase 2 agents
from agents.embedding_agent import EmbeddingAgent
# The vector agent name in earlier code was VectorStoreAgent; be tolerant:
try:
    from agents.vector_agent import VectorStoreAgent
    _VectorStoreClass = VectorStoreAgent
except ImportError:
    try:
        from agents.vector_agent import VectorAgent
        _VectorStoreClass = VectorAgent  
    except ImportError:
        _VectorStoreClass = None

# Summarizer (optional)
try:
    from agents.summarizer_agent import SummarizerAgent
except Exception:
    SummarizerAgent = None

# ---------- Helper utils ----------
def safe_call_summarizer(summarizer, label: str, texts: list) -> str:
    if not texts:
        return f"No {label} found."

    result = ""
    if summarizer:
        if hasattr(summarizer, "summarize_events"):
            try:
                result = summarizer.summarize_events(texts)
            except Exception:
                result = ""
        elif hasattr(summarizer, "summarize_text"):
            try:
                result = summarizer.summarize_text("\n\n".join(texts))
            except Exception:
                result = ""

    # Ensure result is always a string
    if isinstance(result, dict):
        # convert dict to JSON string
        result = json.dumps(result, indent=2)
    elif not isinstance(result, str):
        result = str(result)

    if not result:
        joined = "\n\n".join(t for t in texts if t)
        result = joined[:4000] + ("..." if len(joined) > 4000 else "")

    return result

def clean_json_response(text):
    """Remove markdown code blocks from JSON response"""
    cleaned = text.strip()
    # Remove ```json and ``` markers
    if cleaned.startswith('```json'):
        cleaned = cleaned[7:].lstrip()
    elif cleaned.startswith('```'):
        cleaned = cleaned[3:].lstrip()
    if cleaned.endswith('```'):
        cleaned = cleaned[:-3].rstrip()
    return cleaned

# ---------- Main Orchestrator ----------
class FullAnalysisAgent:
    def __init__(self,
                 google_api_key: str = None,
                 vector_index_path: str = "vector_store/index.faiss",
                 vector_meta_path: str = "vector_store/meta.json",
                 embedding_model: str = "models/embedding-001",
                 llm_model: str = "models/gemini-2.0-flash-001",
                 embedding_agent_api_key: str = None
                 ):
        self.GOOGLE_KEY = google_api_key or os.getenv("GOOGLE_API_KEY")
        if not self.GOOGLE_KEY:
            raise ValueError("GOOGLE_API_KEY is not set. Set the environment variable and retry.")

        # Configure Google API
        genai.configure(api_key=self.GOOGLE_KEY)

        # Agents
        self.market_agent = MarketDataAgent()
        self.news_agent = NewsAgent()
        self.filings_agent = FilingsAgent()
        self.summarizer = SummarizerAgent(self.GOOGLE_KEY) if SummarizerAgent else None

        # Embedding agent
        try:
            self.embed_agent = EmbeddingAgent(api_key=self.GOOGLE_KEY)
        except TypeError:
            self.embed_agent = EmbeddingAgent(api_key=self.GOOGLE_KEY)

        # Vector store
        if _VectorStoreClass:
            self.vector_store = _VectorStoreClass(index_path=vector_index_path,
                                                  meta_path=vector_meta_path,
                                                  dim=3072)
        else:
            self.vector_store = None

        self.embedding_model = embedding_model
        self.llm_model = llm_model

    def analyze(self, ticker: str, start: str, end: str) -> Dict[str, Any]:
        out = {"ticker": ticker, "start": start, "end": end, "timestamp": time.time()}

        # ---------- Phase 1: data ingestion ----------
        market = self.market_agent.fetch(ticker, start, end)
        news = self.news_agent.fetch(f"{ticker} stock", start, end)
        filings = self.filings_agent.fetch(ticker, filing_type="10-K")

        out["market_rows"] = 0
        try:
            out["market_rows"] = len(market["ohlcv"])
        except Exception:
            try:
                out["market_rows"] = market["ohlcv"].shape[0]
            except Exception:
                out["market_rows"] = 0

        out["n_news"] = len(news) if news else 0
        out["n_filings"] = len(filings) if filings else 0

        # ---------- Phase 2: Summarize ----------
        news_texts = [a.get("text") or a.get("content") or a.get("title", "") for a in news] if news else []
        filings_texts = [f.get("text", "") for f in filings] if filings else []
        fundamentals_text = json.dumps(market.get("fundamentals", {}), default=str)[:4000]

        news_summary = safe_call_summarizer(self.summarizer, "news", news_texts)
        filings_summary = safe_call_summarizer(self.summarizer, "filings", filings_texts)
        fund_summary = safe_call_summarizer(self.summarizer, "fundamentals", [fundamentals_text])

        out["news_summary"] = news_summary
        out["filings_summary"] = filings_summary
        out["fund_summary"] = fund_summary

        # ---------- Embedding + Vector store ----------
        docs_for_index = [
            {"id": f"{ticker}_funds", "source": "fundamentals", "text": fund_summary},
            {"id": f"{ticker}_news", "source": "news", "text": news_summary},
            {"id": f"{ticker}_filings", "source": "filings", "text": filings_summary},
        ]
        embeddings_info = []
        for doc in docs_for_index:
            try:
                emb = self.embed_agent.embed(doc["text"][:5000])
            except Exception as e:
                emb = []  # fallback if embedding fails
                embeddings_info.append({"id": doc["id"], "embed_error": str(e)})

            embeddings_info.append({"id": doc["id"], "len": len(doc["text"])})
            if self.vector_store:
                try:
                    self.vector_store.add(emb, {"id": doc["id"], "source": doc["source"], "text_snippet": doc["text"][:2000]})
                except Exception as e:
                    embeddings_info[-1]["store_error"] = str(e)

        if self.vector_store:
            try:
                self.vector_store.save()
                embeddings_info.append({"saved_to": getattr(self.vector_store, "index_path", "unknown")})
            except Exception:
                pass

        out["embeddings_info"] = embeddings_info

        # ---------- Sentiment aggregation using Gemini ----------
        combined_text_for_sent = "\n\n".join([news_summary, filings_summary, fund_summary])
        sentiment_prompt = (
            "You are a helpful assistant that reads corporate summaries and returns a concise sentiment score and "
            "a few bullet points of reasons. Return ONLY valid JSON with these exact keys: sentiment (Bullish/Neutral/Bearish), "
            "score (-1.0..1.0), reasons (list of strings). Do not include any other text.\n\n"
            "Example format:\n"
            '{"sentiment": "Bullish", "score": 0.75, "reasons": ["Positive earnings", "Market leadership"]}'
            "\n\nText:\n" + combined_text_for_sent[:5000]
        )
        try:
            model = genai.GenerativeModel(self.llm_model)
            response = model.generate_content(
                sentiment_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.0,
                    max_output_tokens=400
                )
            )
            
            # Debug: Print the raw response
            print(f"[DEBUG] Sentiment raw response: {response.text}")
            
            # Clean the response BEFORE parsing
            cleaned_text = clean_json_response(response.text)
            print(f"[DEBUG] Sentiment cleaned text: {cleaned_text}")
            
            # Try to parse JSON
            sentiment_json = json.loads(cleaned_text)
            
        except json.JSONDecodeError as e:
            print(f"[ERROR] Sentiment JSON parsing failed: {e}")
            sentiment_json = {"error": f"JSON parsing failed: {str(e)}", "raw_response": response.text}
        except Exception as e:
            sentiment_json = {"error": str(e)}

        out["sentiment_assessment"] = sentiment_json

        # ---------- Final nuanced judgement using Gemini ----------
        final_prompt = f"""
You are a senior equity research analyst. Given the following company material, provide:

1) A one-line final judgement: Bullish / Bearish / Neutral
2) A confidence score between 0.0 and 1.0
3) Three bullet points with concise reasons (each 1-2 sentences)
4) Highlight any major risks or upcoming catalysts (1-2 lines)

Material:
--- Fundamentals ---
{fund_summary[:4000]}

--- News Summary ---
{news_summary[:4000]}

--- Filings Summary ---
{filings_summary[:4000]}

Return ONLY valid JSON with these exact keys: judgement, confidence, reasons, risks.
Do not include any other text or markdown formatting.

Example format:
{{
  "judgement": "Bullish",
  "confidence": 0.85,
  "reasons": [
    "Strong revenue growth in latest quarter",
    "Successful new product launches",
    "Healthy balance sheet with low debt"
  ],
  "risks": "Potential regulatory changes in key markets"
}}
"""
        try:
            model = genai.GenerativeModel(self.llm_model)
            response = model.generate_content(
                final_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.0,
                    max_output_tokens=400
                )
            )

            #Debug: Print the raw response
            print(f"[DEBUG] Final raw response: {response.text}")

            # Clean the response BEFORE parsing
            cleaned_text = clean_json_response(response.text)
            print(f"[DEBUG] Final cleaned text: {cleaned_text}")

            final_json = json.loads(cleaned_text)

        except json.JSONDecodeError as e:
            print(f"[ERROR] Final JSON parsing failed: {e}")
            final_json = {"error": f"JSON parsing failed: {str(e)}", "raw_response": response.text}
        except Exception as e:
            print(f"[ERROR] Other error: {e}")
            final_json = {"error": str(e)}

        out["final_assessment"] = final_json

        return out