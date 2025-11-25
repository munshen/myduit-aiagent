# agents/news_agent.py

from GoogleNews import GoogleNews
from newspaper import Article
import pandas as pd
import datetime

class NewsAgent:
    def fetch(self, query: str, start: str, end: str):
        """
        Fetches news articles using Google News and scrapes the article text.
        """
        print(f"[NewsAgent] Fetching news for '{query}'...")

        googlenews = GoogleNews(lang='en')
        googlenews.set_time_range(start, end)
        googlenews.search(query)

        results = googlenews.results()

        articles = []

        for item in results:
            url = item.get("link")
            title = item.get("title")
            date = item.get("date")

            if not url or "http" not in url:
                continue

            try:
                article = Article(url)
                article.download()
                article.parse()
                text = article.text
            except Exception:
                continue

            articles.append({
                "title": title,
                "date": date,
                "url": url,
                "text": text
            })

        return articles
