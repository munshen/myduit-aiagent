# agents/market_agent.py
import yfinance as yf
import pandas as pd

class MarketDataAgent:
    def fetch(self, ticker: str, start: str, end: str):
        print(f"[MarketDataAgent] Fetching data for {ticker}...")
        
        # Historical OHLCV
        df = yf.download(ticker, start=start, end=end, progress=False)

        # Fundamentals snapshot
        info = yf.Ticker(ticker).info

        return {
            "ticker": ticker,
            "ohlcv": df,
            "fundamentals": info
        }
