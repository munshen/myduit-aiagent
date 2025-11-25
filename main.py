# main.py

from agents.market_agent import MarketDataAgent
from agents.news_agent import NewsAgent
from agents.filings_agent import FilingsAgent

from agents.summarizer_agent import SummarizerAgent
from agents.embedding_agent import EmbeddingAgent
from agents.vector_agent import VectorAgent

from agents.prediction_agent import PredictionAgent
import pandas as pd
import os

# Add API key to agents that need it
google_api_key = os.getenv("GOOGLE_API_KEY")

# Update agent initializations that need the API key
summarizer = SummarizerAgent(api_key=google_api_key)
embedder = EmbeddingAgent(api_key=google_api_key)

print("=== Phase 1: Data Ingestion Agents ===")

# === Market Agent ===
market_agent = MarketDataAgent()
market_data = market_agent.fetch("AAPL", "2023-01-01", "2024-01-01")

print("\n[MAIN] Market OHLCV head:")
print(market_data["ohlcv"].head())

print("\n[MAIN] MarketCap:")
print(market_data["fundamentals"].get("marketCap"))


# === News Agent ===
news_agent = NewsAgent()
news = news_agent.fetch("Apple stock", "01/01/2023", "01/01/2024")

print(f"\n[MAIN] Retrieved {len(news)} news articles")


# === Filings Agent ===
filings_agent = FilingsAgent()
filings = filings_agent.fetch("AAPL", "10-K")

print(f"\n[MAIN] Retrieved {len(filings)} filings")



# ================================================
# === Phase 2: Summaries + Embeddings + Vector DB
# ================================================

print("\n=== Phase 2: Text Analysis Agents ===")

summarizer = SummarizerAgent()
embedder = EmbeddingAgent()
vector_db = VectorAgent()


# --- Summaries ---

fund_summary = summarizer.summarize_text(
    f"Fundamentals for AAPL: {market_data['fundamentals']}"
)

print("\n[MAIN] Fundamentals Summary:")
print(fund_summary)


news_summary = summarizer.summarize_text(
    " ".join(n["text"] for n in news if n.get("text"))
)

print("\n[MAIN] News Summary:")
print(news_summary)


filing_text_combined = " ".join(f["text"] for f in filings)
filing_summary = summarizer.summarize_text(filing_text_combined)

print("\n[MAIN] Filings Summary:")
print(filing_summary)



# --- Vector Database (for retrieval later) ---

# Store summaries in vector DB
vector_db.add_document(
    "fundamentals_summary",
    fund_summary,
    embedder.embed(fund_summary)
)

vector_db.add_document(
    "news_summary",
    news_summary,
    embedder.embed(news_summary)
)

vector_db.add_document(
    "filings_summary",
    filing_summary,
    embedder.embed(filing_summary)
)

print("\n[MAIN] Vector DB now contains summaries for RAG.")


# Test retrieval
query = "Apple financial health and major risks?"
query_embed = embedder.embed(query)

results = vector_db.search(query_embed, top_k=2)

print("\n[MAIN] Vector Search Results:")
for r in results:
    print(f"- {r['id']} (score={r['score']:.4f})")

print("\n=== Phase 3: Prediction Agent ===")

pred_agent = PredictionAgent(horizon_days=5)  # predict direction over next 5 trading days

# prepare features
ohlcv = market_data["ohlcv"]
# ensure index is datetime and name Capitalized columns
if not pd.api.types.is_datetime64_any_dtype(ohlcv.index):
    ohlcv.index = pd.to_datetime(ohlcv.index)

# Build features
df_features, feature_cols = pred_agent.build_features(ohlcv, news, filings)

# Align X, y
X = df_features[feature_cols]
y = df_features["target_up"]

print(f"[PHASE3] Dataset shape: X={X.shape} y={y.shape}")

# Train & evaluate
metrics, (X_test, y_test, preds, probas) = pred_agent.train(X, y, test_size=0.2)

print("\n[PHASE3] Evaluation metrics:")
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"ROC AUC: {metrics['roc_auc']}")
print("Classification report:")
print(metrics["classification_report"])

# Backtest
bt = pred_agent.backtest_signal(df_features, feature_cols)
print("\n[PHASE3] Backtest results (cumulative returns):")
print(f"Strategy final cumulative return: {bt['cum_strat_final']:.4f}")
print(f"Buy-and-hold cumulative return: {bt['cum_bh_final']:.4f}")

# Latest signals
latest_signals = pred_agent.predict_latest(df_features, feature_cols, top_n=5)
print("\n[PHASE3] Latest predictions:")
for s in latest_signals:
    print(s)