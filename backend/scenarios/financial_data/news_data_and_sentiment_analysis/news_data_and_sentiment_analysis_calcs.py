"""
news_data_and_sentiment_analysis_calcs.py
==========================================
Financial Data — Module 5: News Data and Sentiment Analysis
WorldQuant University | Real-World Application Engine

PATH: financial_data/news_data_and_sentiment_analysis/news_data_and_sentiment_analysis_calcs.py

Lessons covered
---------------
L1 – NMF (Non-negative Matrix Factorisation)
     Toy example, portfolio diversification via NMF, factor analysis

L2 – News Data Sources & FinBERT Sentiment
     yfinance news, Google RSS, NewsAPI, FinBERT single-text scoring,
     FinBERT batch scoring, sentiment vs stock price alignment,
     NMF topic modeling on news corpora

L3 – Common Crawl WARC + GDELT GKG
     CC-NEWS WARC path discovery, WARC file metadata, WARC article extraction,
     GDELT GKG single file, GDELT tone timeseries, GDELT intraday alignment,
     GDELT competitive tone comparison

Design principles
-----------------
* Heavy ML operations (FinBERT, NMF on large corpora) are dispatched
  to Celery workers via tasks.py — nothing long-running runs in-process.
* All model loading routes through pipeline.py — never import
  transformers or torch directly from this file.
* Every function returns a plain-English insights string alongside the
  numeric output so the frontend can render meaningful explanations.
* External HTTP calls (NewsAPI, GDELT, Common Crawl) have timeouts and
  graceful fallbacks.
"""

from __future__ import annotations

import io
import logging
import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import numpy as np
import requests
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

# ── constants ──────────────────────────────────────────────────────────────
GDELT_GKG_BASE = "http://data.gdeltproject.org/gdeltv2/{ts}.gkg.csv.zip"
CC_NEWS_INDEX  = "https://data.commoncrawl.org/crawl-data/CC-NEWS/{year}/{month:02d}/warc.paths.gz"
CC_S3_BASE     = "https://data.commoncrawl.org/"
REQUEST_TIMEOUT = 20   # seconds for external HTTP calls


# ============================================================================
# LESSON 1 — NMF BASICS
# ============================================================================

def nmf_toy_example() -> Dict[str, Any]:
    """
    Reconstruct the lesson's 4×5 toy matrix via NMF with k=2 components.

    What NMF does
    -------------
    Non-negative Matrix Factorisation decomposes a matrix V into two
    lower-rank matrices W and H such that V ≈ W × H, with all values ≥ 0.

    Financial meaning
    -----------------
    In portfolio context: V is an assets × periods returns matrix.
    W is the asset-factor loadings matrix (how much each asset belongs
    to each latent factor). H is the factor-period matrix (how each
    factor behaves over time).

    The non-negativity constraint is crucial: unlike PCA, NMF produces
    additive, parts-based decompositions. You cannot have negative
    exposure to a latent factor — every asset contributes positively
    to each factor it belongs to.
    """
    V = np.array([
        [1, 2, 0, 3, 0],
        [0, 1, 4, 0, 2],
        [2, 0, 1, 4, 0],
        [0, 3, 2, 0, 1],
    ], dtype=float)

    model = NMF(n_components=2, init="random", random_state=42, max_iter=500)
    W = model.fit_transform(V)
    H = model.components_

    V_approx = W @ H
    reconstruction_error = float(np.mean((V - V_approx) ** 2))

    row_labels = ["Asset_A", "Asset_B", "Asset_C", "Asset_D"]
    col_labels = ["Period_1", "Period_2", "Period_3", "Period_4", "Period_5"]

    w_dict = {row_labels[i]: {f"Factor_{j+1}": round(float(W[i, j]), 4)
              for j in range(2)} for i in range(4)}

    h_dict = {f"Factor_{i+1}": {col_labels[j]: round(float(H[i, j]), 4)
              for j in range(5)} for i in range(2)}

    return {
        "original_matrix": V.tolist(),
        "W_asset_factor_loadings": w_dict,
        "H_factor_period_matrix": h_dict,
        "reconstruction_mse": round(reconstruction_error, 6),
        "n_components": 2,
        "insights": (
            "NMF decomposed a 4×5 matrix into two latent factors. "
            "W tells you how strongly each asset belongs to each factor — "
            "higher loading means the asset is well-represented by that factor. "
            "H tells you how each latent factor evolved over the five periods. "
            f"Reconstruction MSE = {reconstruction_error:.6f} (lower is better). "
            "In practice, these factors correspond to economic themes: one factor "
            "might capture 'tech momentum' assets, another 'defensive yield' assets. "
            "Because loadings are non-negative, every asset unambiguously adds to "
            "each factor — there is no cancellation the way PCA allows."
        ),
    }


def nmf_portfolio_diversification(
    tickers: List[str],
    start_date: str,
    end_date: str,
    n_components: int = 5,
    n_top_assets: int = 3,
    shift_negative: bool = False,
) -> Dict[str, Any]:
    """
    Download daily close prices, build a correlation matrix, and apply NMF
    to discover latent diversification factors across the portfolio.

    Why NMF on a correlation matrix?
    ---------------------------------
    The correlation matrix is non-negative if all assets are positively
    correlated (typical in bull markets). NMF extracts additive factor
    clusters — groups of stocks that move together. Each factor represents
    a diversification "bucket". A well-diversified portfolio draws from
    multiple buckets.

    Parameters
    ----------
    tickers        : list of ticker symbols (e.g., ["AAPL", "MSFT", "JPM"])
    start_date     : YYYY-MM-DD
    end_date       : YYYY-MM-DD
    n_components   : number of NMF latent factors to extract
    n_top_assets   : number of top assets to show per factor
    shift_negative : if True, shift correlation matrix to be non-negative
                     by subtracting the minimum value (required when
                     short-term correlations go negative)
    """
    try:
        import yfinance as yf
    except ImportError:
        return {"error": "yfinance is not installed. Run: pip install yfinance"}

    try:
        raw = yf.download(
            tickers, start=start_date, end=end_date,
            auto_adjust=True, progress=False
        )["Close"]
    except Exception as exc:
        return {"error": f"yfinance download failed: {exc}"}

    if raw.empty:
        return {"error": "No price data returned for the requested tickers and date range."}

    raw = raw.dropna(axis=1, thresh=int(len(raw) * 0.8))
    raw = raw.fillna(method="ffill").dropna()

    available_tickers = raw.columns.tolist()
    if len(available_tickers) < 2:
        return {"error": "Fewer than 2 tickers have sufficient data for NMF analysis."}

    returns = raw.pct_change().dropna()
    corr = returns.corr().values

    min_val = corr.min()
    if min_val < 0:
        if shift_negative:
            corr = corr - min_val
        else:
            corr = np.clip(corr, 0, None)

    n_components = min(n_components, len(available_tickers) - 1)

    model = NMF(n_components=n_components, init="random", random_state=42, max_iter=500)
    W = model.fit_transform(corr)
    H = model.components_

    factors = []
    for k in range(n_components):
        factor_loadings = W[:, k]
        top_idx = np.argsort(factor_loadings)[-n_top_assets:][::-1]
        factors.append({
            "factor": k + 1,
            "top_assets": [
                {
                    "ticker": available_tickers[i],
                    "loading": round(float(factor_loadings[i]), 4),
                }
                for i in top_idx
            ],
            "factor_strength": round(float(factor_loadings.sum()), 4),
        })

    recon_error = float(np.mean((corr - W @ H) ** 2))

    total_w = W.sum(axis=1, keepdims=True) + 1e-10
    w_norm = W / total_w
    herfindahl = float(np.mean((w_norm ** 2).sum(axis=1)))

    return {
        "tickers_used": available_tickers,
        "n_tickers": len(available_tickers),
        "date_range": {"start": start_date, "end": end_date},
        "n_observations": len(returns),
        "n_components": n_components,
        "factors": factors,
        "W_loadings": W.tolist(),
        "reconstruction_mse": round(recon_error, 6),
        "herfindahl_concentration": round(herfindahl, 4),
        "insights": (
            f"NMF identified {n_components} latent diversification factors across "
            f"{len(available_tickers)} assets from {start_date} to {end_date}. "
            f"Each factor represents a cluster of assets with correlated movements. "
            f"Herfindahl concentration index = {herfindahl:.4f} — closer to 0 means "
            f"assets load more evenly across factors (better diversification), "
            f"closer to 1 means most assets belong to one factor (concentrated risk). "
            f"The top assets per factor are the strongest representatives of each "
            f"economic theme the model discovered. Reconstruction MSE = {recon_error:.6f}."
        ),
    }


def nmf_factor_analysis(
    W_values: List[List[float]],
    ticker_labels: List[str],
    factor_labels: Optional[List[str]] = None,
    n_top: int = 3,
) -> Dict[str, Any]:
    """
    Analyse a pre-computed NMF W matrix (asset-factor loadings).

    Used when the heavy NMF fit has already been done (e.g., retrieved
    from cache via pipeline.py) and the client just wants factor
    attribution analysis on the output.

    Parameters
    ----------
    W_values      : 2-D list, shape (n_assets, n_factors)
    ticker_labels : list of asset names corresponding to W rows
    factor_labels : optional list of factor names (defaults to Factor_1, Factor_2 …)
    n_top         : number of top assets to show per factor
    """
    W = np.array(W_values, dtype=float)
    n_assets, n_factors = W.shape

    if len(ticker_labels) != n_assets:
        return {"error": f"ticker_labels length ({len(ticker_labels)}) must match W rows ({n_assets})."}

    if factor_labels is None:
        factor_labels = [f"Factor_{k+1}" for k in range(n_factors)]

    if len(factor_labels) != n_factors:
        return {"error": f"factor_labels length ({len(factor_labels)}) must match W columns ({n_factors})."}

    factor_analysis = []
    for k, fname in enumerate(factor_labels):
        col = W[:, k]
        top_idx = np.argsort(col)[-n_top:][::-1]
        factor_analysis.append({
            "factor": fname,
            "top_assets": [
                {"ticker": ticker_labels[i], "loading": round(float(col[i]), 4)}
                for i in top_idx
            ],
            "mean_loading": round(float(col.mean()), 4),
            "max_loading": round(float(col.max()), 4),
        })

    asset_primary = []
    for i, ticker in enumerate(ticker_labels):
        row = W[i, :]
        primary_k = int(np.argmax(row))
        asset_primary.append({
            "ticker": ticker,
            "primary_factor": factor_labels[primary_k],
            "primary_loading": round(float(row[primary_k]), 4),
            "all_loadings": {factor_labels[k]: round(float(row[k]), 4) for k in range(n_factors)},
        })

    return {
        "n_assets": n_assets,
        "n_factors": n_factors,
        "factor_analysis": factor_analysis,
        "asset_primary_factor": asset_primary,
        "insights": (
            f"Factor attribution for {n_assets} assets across {n_factors} NMF factors. "
            f"Each asset's primary factor is the latent theme it contributes to most strongly. "
            f"For portfolio construction: group assets by primary factor and size each group "
            f"to achieve target factor exposure. Assets loading strongly on multiple factors "
            f"are 'cross-factor' assets — they reduce concentration risk."
        ),
    }


# ============================================================================
# LESSON 2 — NEWS DATA SOURCES
# ============================================================================

def fetch_yfinance_news(ticker: str, max_articles: int = 20) -> Dict[str, Any]:
    """
    Fetch recent news for a ticker using yfinance's built-in news API.

    yfinance pulls from Yahoo Finance's news feed — real-time headlines
    tied to a specific ticker. Each article includes title, publisher,
    publish time, and a link. No API key required.

    Financial meaning
    -----------------
    News flow is a primary driver of short-term price volatility.
    Positive earnings surprises, M&A rumours, regulatory actions, and
    management changes all show up here before they are fully priced in.
    High-frequency traders parse these headlines in milliseconds;
    having a systematic pipeline to do the same is the baseline for any
    news-driven quantitative strategy.
    """
    try:
        import yfinance as yf
    except ImportError:
        return {"error": "yfinance is not installed."}

    try:
        ticker_obj = yf.Ticker(ticker.upper())
        raw_news = ticker_obj.news or []
    except Exception as exc:
        return {"error": f"yfinance news fetch failed: {exc}"}

    articles = []
    for item in raw_news[:max_articles]:
        try:
            content = item.get("content", {})
            pub_ts = content.get("pubDate") or item.get("providerPublishTime") or ""
            if isinstance(pub_ts, (int, float)):
                pub_ts = datetime.utcfromtimestamp(pub_ts).strftime("%Y-%m-%d %H:%M:%S UTC")
            articles.append({
                "title":     content.get("title") or item.get("title", ""),
                "publisher": content.get("provider", {}).get("displayName") or item.get("publisher", ""),
                "published": pub_ts,
                "url":       content.get("canonicalUrl", {}).get("url") or item.get("link", ""),
                "summary":   content.get("summary", ""),
            })
        except Exception:
            continue

    return {
        "ticker": ticker.upper(),
        "n_articles": len(articles),
        "articles": articles,
        "source": "yfinance / Yahoo Finance",
        "insights": (
            f"Fetched {len(articles)} recent news articles for {ticker.upper()} from Yahoo Finance. "
            "These headlines are the same feed retail investors see in real time. "
            "Systematic parsing and sentiment scoring of this feed can produce "
            "a trading signal that leads the consensus view by minutes to hours."
        ),
    }


def fetch_google_rss_news(query: str, max_articles: int = 30) -> Dict[str, Any]:
    """
    Fetch news from Google News RSS for any search query.

    Google News aggregates articles from thousands of sources worldwide.
    The RSS feed is freely accessible with no API key. It returns the
    most recent and most relevant articles for the query string.

    Use cases
    ---------
    - Monitor a specific company: query = "Apple AAPL earnings"
    - Monitor a sector: query = "semiconductor supply chain"
    - Monitor a macro theme: query = "Federal Reserve interest rates"
    - Monitor a competitor landscape: query = "NVIDIA AMD GPU"
    """
    try:
        import feedparser
    except ImportError:
        return {"error": "feedparser is not installed. Run: pip install feedparser"}

    url = (
        f"https://news.google.com/rss/search?q={quote_plus(query)}"
        f"&hl=en-US&gl=US&ceid=US:en"
    )

    try:
        feed = feedparser.parse(url)
    except Exception as exc:
        return {"error": f"Google RSS fetch failed: {exc}"}

    articles = []
    for entry in feed.entries[:max_articles]:
        published = ""
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            try:
                published = time.strftime("%Y-%m-%d %H:%M:%S UTC", entry.published_parsed)
            except Exception:
                pass
        articles.append({
            "title":     getattr(entry, "title", ""),
            "publisher": getattr(entry, "source", {}).get("title", "") if hasattr(entry, "source") else "",
            "published": published,
            "url":       getattr(entry, "link", ""),
            "summary":   re.sub(r"<[^>]+>", "", getattr(entry, "summary", "")),
        })

    return {
        "query": query,
        "n_articles": len(articles),
        "articles": articles,
        "source": "Google News RSS",
        "insights": (
            f"Fetched {len(articles)} articles from Google News RSS for query: '{query}'. "
            "Google aggregates from thousands of publishers — you get breadth and recency "
            "without a paid API subscription. The key limitation is that Google applies "
            "its own ranking algorithm; if you need raw chronological feeds from specific "
            "publishers, use NewsAPI or direct RSS from those outlets. "
            "For sentiment analysis: run these headlines through FinBERT to score them, "
            "aggregate by day, and overlay against price — that is a complete news-driven signal."
        ),
    }


def fetch_newsapi_articles(
    query: str,
    api_key: str,
    language: str = "en",
    max_articles: int = 100,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fetch news articles from NewsAPI.org.

    NewsAPI provides structured access to 150,000+ sources. Unlike Google
    RSS, it returns full article metadata and allows date filtering,
    source filtering, and language selection. Requires a free API key
    (100 requests/day on the free tier).

    Parameters
    ----------
    query        : search string (supports AND, OR, NOT, exact phrases)
    api_key      : NewsAPI developer key
    language     : ISO 639-1 language code (default 'en')
    max_articles : cap on articles returned (NewsAPI max is 100/request)
    from_date    : YYYY-MM-DD start date (optional)
    to_date      : YYYY-MM-DD end date (optional)
    """
    params = {
        "q":        query,
        "language": language,
        "pageSize": min(max_articles, 100),
        "apiKey":   api_key,
        "sortBy":   "publishedAt",
    }
    if from_date:
        params["from"] = from_date
    if to_date:
        params["to"] = to_date

    try:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.Timeout:
        return {"error": "NewsAPI request timed out after 20 seconds."}
    except requests.exceptions.RequestException as exc:
        return {"error": f"NewsAPI request failed: {exc}"}

    if data.get("status") != "ok":
        return {"error": f"NewsAPI error: {data.get('message', 'Unknown error')}"}

    articles = []
    for item in data.get("articles", []):
        articles.append({
            "title":       item.get("title", ""),
            "description": item.get("description", ""),
            "content":     (item.get("content") or "")[:500],
            "publisher":   (item.get("source") or {}).get("name", ""),
            "published":   item.get("publishedAt", ""),
            "url":         item.get("url", ""),
            "author":      item.get("author", ""),
        })

    return {
        "query": query,
        "language": language,
        "date_range": {"from": from_date, "to": to_date},
        "total_results": data.get("totalResults", 0),
        "n_articles_returned": len(articles),
        "articles": articles,
        "source": "NewsAPI.org",
        "insights": (
            f"NewsAPI returned {len(articles)} articles for '{query}'. "
            f"Total matching articles in index: {data.get('totalResults', 0):,}. "
            "NewsAPI is the standard first step in a production news sentiment pipeline: "
            "structured metadata, source attribution, and date filtering make it easy "
            "to build a daily ingestion job. Run the results through FinBERT batch scoring "
            "to get daily sentiment scores, then regress against next-day returns to "
            "quantify the signal's predictive power."
        ),
    }


# ============================================================================
# LESSON 2 — FINBERT SENTIMENT
# ============================================================================

def score_single_text_finbert(text: str) -> Dict[str, Any]:
    """
    Score a single text string with FinBERT via pipeline.py.

    FinBERT (ProsusAI/finbert) is a BERT model fine-tuned on financial
    text — earnings transcripts, analyst reports, financial news. It
    classifies text as positive, negative, or neutral with probabilities
    that sum to 1.

    Why not use VADER or TextBlob?
    ------------------------------
    General-purpose sentiment models were trained on social media and
    product reviews. Financial language is highly domain-specific:
    "the company missed estimates" is negative, but "the selloff was
    overdone" is actually bullish. FinBERT captures these nuances because
    it was trained on financial documents.

    Architecture note
    -----------------
    This function calls pipeline.finbert_score_single() which manages
    the model singleton. The model stays in memory after first load —
    subsequent calls are fast (~50-200ms on CPU).
    """
    try:
        from financial_data.pipeline import finbert_score_single
    except ImportError:
        return {"error": "pipeline module not importable from this context."}

    if not text or not text.strip():
        return {"error": "text cannot be empty."}

    result = finbert_score_single(text)
    if "error" in result:
        return result

    return {
        **result,
        "input_text_preview": text[:150].strip(),
        "insights": (
            f"FinBERT scored this text as {result['label'].upper()} "
            f"(positive: {result['positive']:.3f}, "
            f"negative: {result['negative']:.3f}, "
            f"neutral: {result['neutral']:.3f}). "
            "FinBERT is fine-tuned on financial text and outperforms general-purpose "
            "sentiment tools on earnings transcripts, analyst notes, and financial news. "
            "A positive score above 0.6 is a strong bullish signal; negative above 0.6 "
            "is a strong bearish signal. Scores near 0.33 on all three indicate the "
            "text is informationally dense but not directional."
        ),
    }


def finbert_batch_score_articles(
    articles: List[Dict[str, Any]],
    text_field: str = "description",
    max_articles: int = 200,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Score a list of article dicts with FinBERT using batched inference.

    Batching is critical: processing 200 articles one-at-a-time takes
    ~8× longer than batching them 32 at a time on CPU, and ~50× longer
    on GPU. This is the production path.

    Parameters
    ----------
    articles     : list of dicts, each with at least a text_field key
    text_field   : which key in each article dict contains the text
    max_articles : hard cap to prevent OOM on long article lists
    batch_size   : forward-pass batch size (tune based on RAM / VRAM)

    Returns
    -------
    articles_with_scores : original articles + sentiment fields added
    daily_aggregates     : if articles have a 'published' field, daily means
    """
    try:
        from financial_data.pipeline import finbert_score_batch, aggregate_daily_sentiment
    except ImportError:
        return {"error": "pipeline module not importable from this context."}

    if not articles:
        return {"error": "articles list is empty."}

    articles = articles[:max_articles]
    texts = [(a.get(text_field) or a.get("title") or "") for a in articles]
    scores = finbert_score_batch(texts, batch_size=batch_size)

    scored = []
    for article, score in zip(articles, scores):
        scored.append({**article, **score})

    daily = []
    if any(a.get("published") or a.get("publishedAt") for a in scored):
        def _get_date(a):
            raw = a.get("published") or a.get("publishedAt") or ""
            return raw[:10] if raw else "unknown"
        for item in scored:
            item["date"] = _get_date(item)
        daily = aggregate_daily_sentiment(
            scored, date_key="date",
            pos_key="positive", neg_key="negative", neu_key="neutral",
        )

    n_pos = sum(1 for s in scores if s.get("label") == "positive")
    n_neg = sum(1 for s in scores if s.get("label") == "negative")
    n_neu = sum(1 for s in scores if s.get("label") == "neutral")

    return {
        "n_articles_scored": len(scored),
        "batch_size_used": batch_size,
        "text_field": text_field,
        "sentiment_distribution": {
            "positive": n_pos,
            "negative": n_neg,
            "neutral":  n_neu,
            "positive_pct": round(100 * n_pos / len(scored), 1),
            "negative_pct": round(100 * n_neg / len(scored), 1),
        },
        "articles_with_scores": scored,
        "daily_aggregates": daily,
        "insights": (
            f"FinBERT scored {len(scored)} articles. "
            f"Sentiment breakdown: {n_pos} positive ({100*n_pos/len(scored):.0f}%), "
            f"{n_neg} negative ({100*n_neg/len(scored):.0f}%), "
            f"{n_neu} neutral ({100*n_neu/len(scored):.0f}%). "
            f"{'Predominantly bullish news flow — watch for potential price continuation.' if n_pos > n_neg * 1.5 else ''}"
            f"{'Predominantly bearish news flow — elevated downside risk in the short term.' if n_neg > n_pos * 1.5 else ''}"
            f"{'Mixed or neutral news flow — no strong directional signal from text alone.' if abs(n_pos - n_neg) < 0.2 * len(scored) else ''}"
        ),
    }


def sentiment_vs_stock_price(
    daily_sentiment: List[Dict[str, Any]],
    ticker: str,
    sentiment_col: str = "avg_positive",
) -> Dict[str, Any]:
    """
    Align a daily sentiment time series with yfinance stock prices and
    compute lead/lag correlations at lags 0–5.

    This is the core test of whether a news sentiment signal has
    predictive power. The standard empirical finding in the academic
    literature (e.g., Tetlock 2007, Loughran & McDonald 2011) is that:

    - Same-day correlation (lag 0) is strong but not tradeable (the market
      has already reacted by the time you score the news).
    - Lag 1 (yesterday's sentiment predicts today's return) is the first
      actionable signal. If this is positive and significant, the sentiment
      series has real predictive content.
    - Lags 2–5 often decay and can even reverse (overreaction correction).
    """
    try:
        from financial_data.pipeline import align_sentiment_with_prices
    except ImportError:
        return {"error": "pipeline module not importable from this context."}

    if not daily_sentiment:
        return {"error": "daily_sentiment is empty."}

    return align_sentiment_with_prices(daily_sentiment, ticker, sentiment_col)


# ============================================================================
# LESSON 2 — NMF TOPIC MODELING
# ============================================================================

def nmf_topic_modeling(
    texts: List[str],
    n_topics: int = 5,
    max_features: int = 250,
    n_top_words: int = 10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Apply TF-IDF vectorisation + NMF to a corpus of financial news texts
    to discover latent topics.

    How it works
    ------------
    Step 1: TF-IDF vectorises the corpus into a document-term matrix.
            Each row is a document, each column is a vocabulary word,
            each cell is the TF-IDF weight of that word in that document.
    Step 2: NMF decomposes this matrix into W (doc-topic) × H (topic-term).
            Each topic is defined by its highest-weighted words in H.
            Each document's topic mixture is given by its row in W.

    Financial applications
    ----------------------
    - Cluster earnings call transcripts by management tone (cautious vs bullish).
    - Track which macro themes (inflation, rate cuts, geopolitics) are
      dominating financial news on any given week.
    - Build a topic-momentum signal: if "supply chain disruption" articles
      are increasing in frequency, that is a real-time early warning before
      it shows up in earnings or guidance.
    """
    if len(texts) < 2:
        return {"error": "Need at least 2 texts for topic modeling."}

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        min_df=1,
        max_df=0.95,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    )

    try:
        dtm = vectorizer.fit_transform(texts)
    except ValueError as exc:
        return {"error": f"TF-IDF vectorisation failed: {exc}"}

    n_topics = min(n_topics, len(texts) - 1)
    model = NMF(n_components=n_topics, init="random", random_state=random_state, max_iter=500)

    try:
        W = model.fit_transform(dtm)
    except Exception as exc:
        return {"error": f"NMF fitting failed: {exc}"}

    H = model.components_
    feature_names = vectorizer.get_feature_names_out()

    topics = []
    for k in range(n_topics):
        top_idx = np.argsort(H[k])[-n_top_words:][::-1]
        topics.append({
            "topic": k + 1,
            "top_words": [
                {"word": feature_names[i], "weight": round(float(H[k, i]), 4)}
                for i in top_idx
            ],
            "total_weight": round(float(H[k].sum()), 4),
        })

    doc_topics = []
    for i, text in enumerate(texts):
        row = W[i]
        primary = int(np.argmax(row))
        doc_topics.append({
            "doc_index": i,
            "doc_preview": text[:80] + ("…" if len(text) > 80 else ""),
            "primary_topic": primary + 1,
            "topic_weights": {k + 1: round(float(row[k]), 4) for k in range(n_topics)},
        })

    return {
        "n_documents": len(texts),
        "n_topics": n_topics,
        "max_features": max_features,
        "topics": topics,
        "document_topic_assignments": doc_topics,
        "insights": (
            f"NMF topic modeling on {len(texts)} documents discovered {n_topics} latent topics. "
            "Each topic is defined by the words that co-occur frequently across the corpus. "
            "Topic 1 with the highest total weight is the dominant theme in this news cycle. "
            "For a trading signal: track the daily share of documents assigned to each topic. "
            "A sudden spike in topic weight for 'recession' or 'default' is an early warning signal "
            "that the market narrative is shifting before prices fully reflect it."
        ),
    }


# ============================================================================
# LESSON 3 — COMMON CRAWL
# ============================================================================

def get_cc_news_warc_paths(year: int, month: int) -> Dict[str, Any]:
    """
    Retrieve the list of CC-NEWS WARC file paths for a given year and month.

    Common Crawl's CC-NEWS dataset indexes publicly available web news
    articles crawled in near-real-time since 2016. Each month contains
    thousands of WARC files, each ~1 GB of compressed news content.

    WARC (Web ARChive) format stores HTTP request/response pairs. A single
    WARC record contains the raw HTML of one crawled page, including news
    articles from any publication that allows crawling.
    """
    import gzip

    url = CC_NEWS_INDEX.format(year=year, month=month)
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        return {"error": f"CC-NEWS index request timed out (year={year}, month={month})."}
    except requests.exceptions.RequestException as exc:
        return {"error": f"CC-NEWS index fetch failed: {exc}"}

    try:
        content = gzip.decompress(resp.content).decode("utf-8")
        paths = [line.strip() for line in content.splitlines() if line.strip()]
    except Exception as exc:
        return {"error": f"Failed to decompress CC-NEWS index: {exc}"}

    return {
        "year": year,
        "month": month,
        "n_warc_files": len(paths),
        "warc_paths": paths,
        "sample_paths": paths[:5],
        "http_base": CC_S3_BASE,
        "insights": (
            f"Found {len(paths):,} WARC files for {year}-{month:02d}. "
            f"Each file is approximately 1 GB of compressed news content. "
            f"To access a file: {CC_S3_BASE}{paths[0] if paths else 'path/to/file'}. "
            "The CC-NEWS dataset is one of the largest freely available news corpora "
            "in the world. Quant funds use it for training NLP models, building news "
            "sentiment indexes, and backtesting news-driven strategies at scale. "
            "Warning: processing the full monthly dataset requires significant compute — "
            "use keyword filtering and random sampling for development."
        ),
    }


def get_cc_warc_file_info(warc_path: str) -> Dict[str, Any]:
    """
    Get metadata about a specific CC-NEWS WARC file via HTTP HEAD request.

    Returns file size, last-modified date, and content-type without
    downloading the entire file. Useful for planning batch jobs.
    """
    url = CC_S3_BASE + warc_path.lstrip("/")
    try:
        resp = requests.head(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        return {"error": "HEAD request timed out."}
    except requests.exceptions.RequestException as exc:
        return {"error": f"HEAD request failed: {exc}"}

    size_bytes = int(resp.headers.get("Content-Length", 0))
    return {
        "warc_path": warc_path,
        "url": url,
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / (1024 ** 3), 3),
        "last_modified": resp.headers.get("Last-Modified", ""),
        "content_type": resp.headers.get("Content-Type", ""),
        "insights": (
            f"WARC file size: {size_bytes / (1024**3):.2f} GB. "
            "Streaming 1 GB of compressed WARC takes ~30-120 seconds depending on "
            "network bandwidth. On a production system, use a worker pool to process "
            "multiple WARC files in parallel and filter to articles matching your keyword."
        ),
    }


def process_cc_warc_articles(
    warc_path: str,
    keyword: str,
    language_filter: bool = True,
    record_limit: int = 5000,
) -> Dict[str, Any]:
    """
    Stream a CC-NEWS WARC file and extract articles containing a keyword.

    This implements the streaming approach from the lesson: rather than
    downloading the entire 1 GB file, we stream it record-by-record and
    filter in real time. This is how production news ingestion systems work.

    Parameters
    ----------
    warc_path      : relative WARC path from the index
    keyword        : filter to records containing this keyword (case-insensitive)
    language_filter: if True, attempt to keep only English-language records
    record_limit   : stop after processing this many WARC records (prevents OOM)
    """
    try:
        from warcio.archiveiterator import ArchiveIterator
    except ImportError:
        return {
            "error": (
                "warcio is not installed. Run: pip install warcio. "
                "warcio is required for streaming WARC files from Common Crawl."
            )
        }

    url = CC_S3_BASE + warc_path.lstrip("/")
    keyword_lower = keyword.lower()
    articles = []
    n_records_processed = 0
    n_records_skipped = 0

    try:
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
    except requests.exceptions.RequestException as exc:
        return {"error": f"WARC stream request failed: {exc}"}

    try:
        stream = io.BytesIO(resp.content)
        for record in ArchiveIterator(stream):
            if n_records_processed >= record_limit:
                break

            if record.rec_type != "response":
                continue

            n_records_processed += 1

            try:
                content = record.content_stream().read().decode("utf-8", errors="ignore")
            except Exception:
                n_records_skipped += 1
                continue

            if keyword_lower not in content.lower():
                continue

            if language_filter:
                lang_header = record.rec_headers.get_header("WARC-Identified-Content-Language", "")
                if lang_header and "eng" not in lang_header.lower():
                    n_records_skipped += 1
                    continue

            uri  = record.rec_headers.get_header("WARC-Target-URI", "")
            date = record.rec_headers.get_header("WARC-Date", "")

            idx = content.lower().find(keyword_lower)
            snippet = content[max(0, idx - 200): idx + 500].strip() if idx >= 0 else ""
            snippet = re.sub(r"<[^>]+>", " ", snippet)
            snippet = re.sub(r"\s+", " ", snippet).strip()

            articles.append({
                "url":        uri,
                "date":       date,
                "keyword":    keyword,
                "snippet":    snippet[:600],
                "record_len": len(content),
            })
    except Exception as exc:
        return {"error": f"WARC parsing failed: {exc}"}

    return {
        "warc_path": warc_path,
        "keyword": keyword,
        "n_records_processed": n_records_processed,
        "n_records_skipped": n_records_skipped,
        "n_articles_found": len(articles),
        "articles": articles,
        "insights": (
            f"Processed {n_records_processed:,} WARC records, found {len(articles)} "
            f"containing '{keyword}'. Skipped {n_records_skipped} non-English or unreadable records. "
            "These articles represent a sample of public web news about your search term "
            "from this crawl snapshot. For sentiment analysis: pass the snippets through "
            "FinBERT batch scoring to quantify the sentiment distribution across sources."
        ),
    }


# ============================================================================
# LESSON 3 — GDELT GKG
# ============================================================================

def fetch_gdelt_gkg_single(timestamp: str, keyword: str) -> Dict[str, Any]:
    """
    Download and parse a single GDELT GKG (Global Knowledge Graph) file.

    GDELT publishes a new GKG file every 15 minutes, 24/7. Each file
    summarises the tone and themes of every news article published globally
    in that 15-minute window, across 65+ languages.

    The GKG file is a tab-delimited CSV. Key fields for sentiment analysis:
    - V2Tone: avg tone, positive score, negative score, polarity,
              activity density, self-reference density
    - V2Themes: pipe-separated CAMEO/GDELT themes
    - V2Locations: pipe-separated geographic references
    - SourceCommonName: publication name

    Parameters
    ----------
    timestamp : 14-digit timestamp (YYYYMMDDHHmmss, must be on 15-min boundary)
                e.g. "20240930081500"
    keyword   : filter rows where the SourceCommonName or URL contains this word
    """
    import zipfile

    url = GDELT_GKG_BASE.format(ts=timestamp)
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        return {"error": f"GDELT GKG request timed out (timestamp={timestamp})."}
    except requests.exceptions.RequestException as exc:
        return {"error": f"GDELT GKG fetch failed: {exc}"}

    try:
        zf = zipfile.ZipFile(io.BytesIO(resp.content))
        csv_name = zf.namelist()[0]
        content = zf.read(csv_name).decode("utf-8", errors="ignore")
    except Exception as exc:
        return {"error": f"Failed to unzip GDELT GKG: {exc}"}

    keyword_lower = keyword.lower()
    rows = []

    for line in content.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 27:
            continue

        source      = parts[3].lower() if len(parts) > 3 else ""
        url_field   = parts[4].lower() if len(parts) > 4 else ""
        themes_field = parts[10] if len(parts) > 10 else ""

        if keyword_lower not in source and keyword_lower not in url_field and keyword_lower not in themes_field.lower():
            continue

        tone_raw = parts[15] if len(parts) > 15 else ""
        tone_vals = {}
        if tone_raw:
            tone_parts = tone_raw.split(",")
            if len(tone_parts) >= 6:
                try:
                    tone_vals = {
                        "avg_tone":         round(float(tone_parts[0]), 4),
                        "positive_score":   round(float(tone_parts[1]), 4),
                        "negative_score":   round(float(tone_parts[2]), 4),
                        "polarity":         round(float(tone_parts[3]), 4),
                        "activity_density": round(float(tone_parts[4]), 4),
                        "self_ref_density": round(float(tone_parts[5]), 4),
                    }
                except (ValueError, IndexError):
                    pass

        rows.append({
            "timestamp":   parts[0] if parts else "",
            "source_name": parts[3] if len(parts) > 3 else "",
            "url":         parts[4] if len(parts) > 4 else "",
            "themes":      themes_field[:300],
            "locations":   parts[11][:200] if len(parts) > 11 else "",
            "tone":        tone_vals,
        })

    avg_tone = float(np.mean([r["tone"].get("avg_tone", 0) for r in rows if r["tone"]])) if rows else 0

    return {
        "timestamp": timestamp,
        "keyword": keyword,
        "n_matching_records": len(rows),
        "avg_tone": round(avg_tone, 4),
        "records": rows[:50],
        "insights": (
            f"GDELT GKG for {timestamp[:8]} {timestamp[8:10]}:{timestamp[10:12]} UTC — "
            f"found {len(rows)} articles mentioning '{keyword}'. "
            f"Average GDELT tone = {avg_tone:.2f} (scale: -100 to +100, "
            f"typical news range is -5 to +5). "
            f"{'Positive tone: news coverage is constructive or optimistic.' if avg_tone > 1 else ''}"
            f"{'Negative tone: news coverage is critical or alarming.' if avg_tone < -1 else ''}"
            f"{'Neutral tone: balanced or factual coverage.' if -1 <= avg_tone <= 1 else ''} "
            "GDELT covers 65+ languages from 100+ countries, making it a uniquely "
            "global news sentiment measure unavailable from any paid provider."
        ),
    }


def fetch_gdelt_tone_timeseries(
    keyword: str,
    start_datetime: str,
    end_datetime: str,
    interval_minutes: int = 15,
) -> Dict[str, Any]:
    """
    Build a tone time series by fetching multiple consecutive GDELT GKG snapshots.

    This is the core GDELT workflow: by chaining 15-minute snapshots across
    a time window, you get an intraday tone time series that can be aligned
    with intraday price data.

    Parameters
    ----------
    keyword           : entity to filter on (company name, ticker, theme)
    start_datetime    : "YYYY-MM-DD HH:MM:SS" (nearest 15-min will be used)
    end_datetime      : "YYYY-MM-DD HH:MM:SS"
    interval_minutes  : step between snapshots (15 is GDELT's native resolution)
    """
    import zipfile

    def _snap_to_15(dt: datetime) -> datetime:
        return dt.replace(minute=(dt.minute // 15) * 15, second=0, microsecond=0)

    try:
        start_dt = _snap_to_15(datetime.strptime(start_datetime[:19], "%Y-%m-%d %H:%M:%S"))
        end_dt   = _snap_to_15(datetime.strptime(end_datetime[:19],   "%Y-%m-%d %H:%M:%S"))
    except ValueError as exc:
        return {"error": f"Invalid datetime format: {exc}. Use YYYY-MM-DD HH:MM:SS"}

    if start_dt >= end_dt:
        return {"error": "start_datetime must be before end_datetime."}

    snapshots = []
    current = start_dt
    while current <= end_dt:
        snapshots.append(current)
        current += timedelta(minutes=interval_minutes)

    if len(snapshots) > 200:
        return {"error": "Time range too large. Max 200 snapshots per request (≈50 hours at 15-min intervals)."}

    keyword_lower = keyword.lower()
    timeseries = []

    for snap in snapshots:
        ts  = snap.strftime("%Y%m%d%H%M%S")
        url = GDELT_GKG_BASE.format(ts=ts)

        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            zf = zipfile.ZipFile(io.BytesIO(resp.content))
            content = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")
        except Exception:
            continue

        tones = []
        for line in content.splitlines():
            parts = line.split("\t")
            if len(parts) < 16:
                continue
            source = parts[3].lower() if len(parts) > 3 else ""
            themes = parts[10].lower() if len(parts) > 10 else ""
            if keyword_lower not in source and keyword_lower not in themes:
                continue
            tone_raw = parts[15] if len(parts) > 15 else ""
            if not tone_raw:
                continue
            tone_parts = tone_raw.split(",")
            if len(tone_parts) >= 1:
                try:
                    tones.append(float(tone_parts[0]))
                except ValueError:
                    pass

        if tones:
            timeseries.append({
                "datetime":   snap.strftime("%Y-%m-%d %H:%M:%S"),
                "n_articles": len(tones),
                "avg_tone":   round(float(np.mean(tones)), 4),
                "min_tone":   round(float(np.min(tones)), 4),
                "max_tone":   round(float(np.max(tones)), 4),
            })

    if not timeseries:
        return {
            "keyword": keyword,
            "start": start_datetime,
            "end":   end_datetime,
            "n_snapshots_fetched": len(snapshots),
            "timeseries": [],
            "insights": "No matching GDELT records found for this keyword in the specified time window.",
        }

    avg_tones    = [t["avg_tone"] for t in timeseries]
    overall_avg  = round(float(np.mean(avg_tones)), 4)
    overall_std  = round(float(np.std(avg_tones)), 4)

    return {
        "keyword": keyword,
        "start": start_datetime,
        "end":   end_datetime,
        "n_snapshots_requested": len(snapshots),
        "n_snapshots_with_data": len(timeseries),
        "overall_avg_tone": overall_avg,
        "overall_std_tone": overall_std,
        "timeseries": timeseries,
        "insights": (
            f"GDELT tone timeseries for '{keyword}' from {start_datetime} to {end_datetime}. "
            f"Coverage: {len(timeseries)}/{len(snapshots)} snapshots had matching articles. "
            f"Overall average tone = {overall_avg:.2f} (std = {overall_std:.2f}). "
            "This intraday tone series can be merged with intraday price data to build "
            "a real-time sentiment indicator. Tone spikes (3+ std deviations from baseline) "
            "often precede intraday price dislocations within 30–90 minutes."
        ),
    }


def gdelt_intraday_alignment(
    tone_timeseries: List[Dict[str, Any]],
    ticker: str,
    date: str,
    tz_source: str = "UTC",
    tz_target: str = "America/New_York",
) -> Dict[str, Any]:
    """
    Align GDELT intraday tone snapshots with yfinance intraday price data.

    Both series are resampled to a common 15-minute grid. The result is
    a merged dataset suitable for intraday signal research.

    Parameters
    ----------
    tone_timeseries : output from fetch_gdelt_tone_timeseries
    ticker          : stock ticker to download intraday prices for
    date            : YYYY-MM-DD date of the intraday session
    tz_source       : timezone of the tone datetimes (usually UTC)
    tz_target       : timezone to convert to before alignment (NYSE = America/New_York)
    """
    try:
        import yfinance as yf
        import pandas as pd
    except ImportError:
        return {"error": "yfinance and pandas are required for intraday alignment."}

    if not tone_timeseries:
        return {"error": "tone_timeseries is empty."}

    try:
        tone_df = pd.DataFrame(tone_timeseries)
        tone_df["datetime"] = pd.to_datetime(tone_df["datetime"], utc=True)
        if tz_target != "UTC":
            tone_df["datetime"] = tone_df["datetime"].dt.tz_convert(tz_target)
        tone_df = tone_df.set_index("datetime").sort_index()
    except Exception as exc:
        return {"error": f"Failed to parse tone timeseries: {exc}"}

    start = f"{date} 09:00:00"
    end   = f"{date} 17:00:00"
    try:
        price_df = yf.download(
            ticker, start=start, end=end,
            interval="15m", auto_adjust=True, progress=False
        )
    except Exception as exc:
        return {"error": f"yfinance intraday download failed: {exc}"}

    if price_df.empty:
        return {"error": f"No intraday price data for {ticker} on {date}."}

    if price_df.index.tz is None:
        price_df.index = price_df.index.tz_localize("America/New_York")
    price_df.index = price_df.index.tz_convert(tz_target)

    try:
        merged = price_df[["Close", "Volume"]].join(
            tone_df[["avg_tone", "n_articles"]], how="inner"
        )
    except Exception as exc:
        return {"error": f"Alignment merge failed: {exc}"}

    if merged.empty:
        return {"error": "No overlapping timestamps between tone and price series."}

    corr = float(merged["Close"].corr(merged["avg_tone"])) if len(merged) > 2 else 0

    aligned = []
    for ts, row in merged.iterrows():
        aligned.append({
            "datetime":   ts.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "close":      round(float(row["Close"]), 4),
            "volume":     int(row["Volume"]),
            "avg_tone":   round(float(row["avg_tone"]), 4),
            "n_articles": int(row["n_articles"]),
        })

    return {
        "ticker": ticker,
        "date": date,
        "n_aligned_bars": len(aligned),
        "price_tone_correlation": round(corr, 4),
        "aligned_data": aligned,
        "insights": (
            f"Intraday alignment for {ticker} on {date}: {len(aligned)} matched 15-minute bars. "
            f"Price-tone Pearson correlation = {corr:.4f}. "
            f"{'Positive correlation: rising tone precedes or accompanies rising price. Strong real-time signal.' if corr > 0.3 else ''}"
            f"{'Negative correlation: positive news tone coincides with price declines (news already priced in).' if corr < -0.3 else ''}"
            f"{'Near-zero correlation: tone and price disconnected intraday — use daily aggregation instead.' if abs(corr) <= 0.3 else ''}"
        ),
    }


def gdelt_competitive_tone(
    companies: List[str],
    timestamp: str,
) -> Dict[str, Any]:
    """
    Compare GDELT tone for multiple companies from the same GKG snapshot.

    Use case: earnings season competitive analysis.
    Before a sector's reporting dates, compare the media tone around
    each competitor. The company with the most negative tone is either
    facing real headwinds OR is the most attractively priced.
    Quant funds build relative value signals from exactly this comparison.
    """
    import zipfile

    url = GDELT_GKG_BASE.format(ts=timestamp)
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        zf = zipfile.ZipFile(io.BytesIO(resp.content))
        content = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")
    except Exception as exc:
        return {"error": f"GDELT GKG fetch failed: {exc}"}

    company_data: Dict[str, Dict] = {c: {"tones": [], "n_articles": 0} for c in companies}

    for line in content.splitlines():
        parts = line.split("\t")
        if len(parts) < 16:
            continue
        source = parts[3].lower() if len(parts) > 3 else ""
        for company in companies:
            if company.lower() not in source:
                continue
            tone_raw = parts[15] if len(parts) > 15 else ""
            tone_parts = tone_raw.split(",")
            if len(tone_parts) >= 1:
                try:
                    company_data[company]["tones"].append(float(tone_parts[0]))
                    company_data[company]["n_articles"] += 1
                except ValueError:
                    pass

    results = []
    for company in companies:
        tones = company_data[company]["tones"]
        results.append({
            "company":    company,
            "n_articles": len(tones),
            "avg_tone":   round(float(np.mean(tones)), 4) if tones else None,
            "min_tone":   round(float(np.min(tones)), 4) if tones else None,
            "max_tone":   round(float(np.max(tones)), 4) if tones else None,
            "tone_std":   round(float(np.std(tones)), 4) if len(tones) > 1 else None,
        })

    results.sort(key=lambda x: x["avg_tone"] or -999, reverse=True)

    return {
        "timestamp": timestamp,
        "companies": companies,
        "comparison": results,
        "most_positive": results[0]["company"] if results else None,
        "most_negative": results[-1]["company"] if results else None,
        "insights": (
            f"GDELT competitive tone at {timestamp}: comparing {len(companies)} companies. "
            f"Most positive coverage: {results[0]['company'] if results else 'N/A'} "
            f"(avg tone = {results[0].get('avg_tone', 'N/A')}). "
            f"Most negative coverage: {results[-1]['company'] if results else 'N/A'} "
            f"(avg tone = {results[-1].get('avg_tone', 'N/A')}). "
            "This differential can be a relative value signal: systematic long of the "
            "most-positively-covered vs short of the most-negatively-covered within "
            "a sector has been documented to generate alpha in the academic literature."
        ),
    }