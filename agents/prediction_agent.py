# agents/prediction_agent.py

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix
)

from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# ensure vader lexicon exists (safe to call repeatedly)
try:
    _ = SentimentIntensityAnalyzer()
except Exception:
    nltk.download("vader_lexicon")

class PredictionAgent:
    """
    Baseline prediction agent:
    - creates technical features from OHLCV
    - generates sentiment scores from news & filings using VADER
    - trains a RandomForestClassifier to predict direction (up/down)
    """

    def __init__(self, model=None, horizon_days=5, rf_params=None, random_state=42):
        self.horizon = horizon_days
        self.random_state = random_state
        self.model = model or RandomForestClassifier(n_estimators=200, random_state=random_state, **(rf_params or {}))
        self.sent_analyzer = SentimentIntensityAnalyzer()

    # -------------------------
    # Feature engineering
    # -------------------------
    @staticmethod
    def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Input: df with index datetime and columns: Open, High, Low, Close, Volume
        Output: DataFrame with technical features (returns, SMA, vol, momentum, RSI)
        """
        df = df.copy().sort_index()
        df["return_1"] = df["Close"].pct_change(1)
        df["return_5"] = df["Close"].pct_change(5)
        df["ma_5"] = df["Close"].rolling(5).mean()
        df["ma_10"] = df["Close"].rolling(10).mean()
        df["ma_20"] = df["Close"].rolling(20).mean()
        df["vol_10"] = df["return_1"].rolling(10).std()
        df["ma_ratio_5_20"] = df["ma_5"] / df["ma_20"]
        df["high_low_diff"] = (df["High"] - df["Low"]) / df["Close"]

        # RSI
        delta = df["Close"].diff()
        up = delta.clip(lower=0)
        down = -1 * delta.clip(upper=0)
        roll_up = up.rolling(14).mean()
        roll_down = down.rolling(14).mean()
        rs = roll_up / roll_down
        df["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

        # fillna
        df = df.fillna(0)
        return df

    # -------------------------
    # Sentiment features
    # -------------------------
    def aggregate_sentiment(self, articles: list) -> dict:
        """
        Aggregates sentiment across a list of article dicts:
        articles: [{'title':..., 'date':..., 'url':..., 'text':...}, ...]
        Returns dict with aggregated scores (mean, max, min) for compound, pos, neu, neg
        """
        if not articles:
            return {k: 0.0 for k in ["compound_mean", "pos_mean", "neu_mean", "neg_mean",
                                     "compound_max", "compound_min", "count"]}

        compounds = []
        pos_scores = []
        neu_scores = []
        neg_scores = []
        for a in articles:
            text = (a.get("title", "") or "") + ". " + (a.get("text", "") or "")
            if not text.strip():
                continue
            scores = self.sent_analyzer.polarity_scores(text)
            compounds.append(scores["compound"])
            pos_scores.append(scores["pos"])
            neu_scores.append(scores["neu"])
            neg_scores.append(scores["neg"])

        if not compounds:
            return {k: 0.0 for k in ["compound_mean", "pos_mean", "neu_mean", "neg_mean",
                                     "compound_max", "compound_min", "count"]}

        return {
            "compound_mean": float(np.mean(compounds)),
            "pos_mean": float(np.mean(pos_scores)),
            "neu_mean": float(np.mean(neu_scores)),
            "neg_mean": float(np.mean(neg_scores)),
            "compound_max": float(np.max(compounds)),
            "compound_min": float(np.min(compounds)),
            "count": len(compounds)
        }

    # -------------------------
    # Dataset builder
    # -------------------------
    def build_features(self, ohlcv: pd.DataFrame, news: list, filings: list) -> pd.DataFrame:
        """
        Assemble final DataFrame for modeling:
        - technical indicators per date
        - sentiment features (applied to date windows)
        - target: future return over horizon
        """
        df = ohlcv.copy().rename(columns={c: c.capitalize() for c in ohlcv.columns})
        # Ensure uses columns: Open, High, Low, Close, Volume
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col not in df.columns:
                raise ValueError(f"Missing column in OHLCV: {col}")

        df = self.compute_technical_features(df)

        # create target: whether future return after horizon is positive
        df["future_return_h"] = df["Close"].shift(-self.horizon) / df["Close"] - 1.0
        df["target_up"] = (df["future_return_h"] > 0).astype(int)

        # Aggregate sentiment per trading day:
        # convert article dates to pandas datetime and bucket by date
        news_by_date = {}
        for a in news:
            try:
                d = pd.to_datetime(a.get("date"))
            except Exception:
                # try to infer from string formats (GoogleNews often returns strings)
                try:
                    d = pd.to_datetime(a.get("datetime", a.get("date", None)))
                except:
                    continue
            key = d.normalize()
            news_by_date.setdefault(key, []).append(a)

        filings_by_date = {}
        for f in filings:
            try:
                d = pd.to_datetime(f.get("date"))
            except Exception:
                continue
            key = d.normalize()
            filings_by_date.setdefault(key, []).append(f)

        # For each row date, compute sentiment aggregated over a lookback window (e.g. last 7 days)
        lookback_days = 7
        sentiment_rows = []
        for ts in df.index:
            start_window = (pd.Timestamp(ts.normalize()) - pd.Timedelta(days=lookback_days)).normalize()
            # collect all news in window
            window_news = []
            for d, arr in news_by_date.items():
                if d >= start_window and d <= ts.normalize():
                    window_news.extend(arr)
            window_filings = []
            for d, arr in filings_by_date.items():
                if d >= start_window and d <= ts.normalize():
                    window_filings.extend(arr)

            news_sent = self.aggregate_sentiment(window_news)
            filing_sent = self.aggregate_sentiment(window_filings)

            # merge into row
            row = {
                "date": ts,
                # news sentiment keys prefixed
                **{("news_" + k): v for k, v in news_sent.items()},
                **{("filing_" + k): v for k, v in filing_sent.items()}
            }
            sentiment_rows.append(row)

        sent_df = pd.DataFrame(sentiment_rows).set_index("date")
        # join features
        df = df.join(sent_df, how="left").fillna(0)

        # drop rows where target is NaN (last horizon rows)
        df = df.dropna(subset=["future_return_h"])

        # select feature columns
        feature_cols = [c for c in df.columns if c not in ["future_return_h", "target_up"]]
        return df, feature_cols

    # -------------------------
    # Training / evaluation
    # -------------------------
    def train(self, X: pd.DataFrame, y: pd.Series, test_size=0.2):
        """
        Train the model and return evaluation metrics.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, shuffle=False
        )

        self.model.fit(X_train, y_train)

        preds = self.model.predict(X_test)
        probas = self.model.predict_proba(X_test)[:, 1] if hasattr(self.model, "predict_proba") else None

        acc = accuracy_score(y_test, preds)
        try:
            roc = roc_auc_score(y_test, probas) if probas is not None else None
        except Exception:
            roc = None

        report = classification_report(y_test, preds, output_dict=True)
        cm = confusion_matrix(y_test, preds)

        metrics = {
            "accuracy": acc,
            "roc_auc": roc,
            "classification_report": report,
            "confusion_matrix": cm.tolist()
        }
        return metrics, (X_test, y_test, preds, probas)

    # -------------------------
    # Predict latest signals
    # -------------------------
    def predict_latest(self, df_features: pd.DataFrame, feature_cols: list, top_n=5):
        """
        Given full feature df (with target column), return latest N signal probabilities and dates.
        """
        X_latest = df_features[feature_cols].iloc[-top_n:]
        if X_latest.empty:
            return []

        if not hasattr(self.model, "predict_proba"):
            probs = self.model.predict(X_latest)
            preds = self.model.predict(X_latest)
            prob_up = probs  # binary
        else:
            proba = self.model.predict_proba(X_latest)[:, 1]
            preds = (proba > 0.5).astype(int)
            prob_up = proba

        out = []
        for d, p, pr in zip(X_latest.index, preds, prob_up):
            out.append({"date": pd.Timestamp(d).isoformat(), "pred_up": int(p), "prob_up": float(pr)})

        return out

    # -------------------------
    # Backtest simple strategy
    # -------------------------
    def backtest_signal(self, df_features: pd.DataFrame, feature_cols: list):
        """
        Generate predictions across the dataset using the trained model and compute simple backtest:
        - long if model predicts up, flat otherwise
        - compute cumulative returns (buy-and-hold vs model)
        """
        X = df_features[feature_cols]
        y_true = df_features["future_return_h"]

        if not hasattr(self.model, "predict_proba"):
            preds = self.model.predict(X)
        else:
            preds = (self.model.predict_proba(X)[:, 1] > 0.5).astype(int)

        # Strategy returns: when signal=1, capture future_return_h, else 0
        strat_returns = preds * y_true
        cum_strat = (1 + strat_returns).cumprod() - 1
        cum_bh = (1 + y_true).cumprod() - 1

        results = {
            "cum_strat_final": float(cum_strat.iloc[-1]) if len(cum_strat) > 0 else 0.0,
            "cum_bh_final": float(cum_bh.iloc[-1]) if len(cum_bh) > 0 else 0.0,
            "strat_series": strat_returns.fillna(0).to_dict(),
            "bh_series": y_true.fillna(0).to_dict()
        }
        return results
