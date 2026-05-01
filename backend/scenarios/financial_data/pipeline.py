"""
pipeline.py
============
Financial Data — Shared ML Infrastructure
Modules 4 & 5: Alternative Data + News Data and Sentiment Analysis
WorldQuant University | Real-World Application Engine

PATH: financial_data/pipeline.py

This module owns ALL model loading, singleton management, and inference
for both the Alternative Data and News Sentiment Analysis modules.

Architecture
------------
The core problem it solves: Django runs N worker processes. If FinBERT
loads inside each Django view, you get N × 438MB in RAM and cold-start
latency on every new worker. This module implements a process-level
singleton that loads FinBERT once and keeps it resident.

For Celery workers, the same pattern applies — the model is loaded on
worker startup, not on task execution.

NMF models are serialized to disk via joblib. Once fitted on a corpus,
the fitted model can be loaded in milliseconds on subsequent calls with
identical parameters. The cache key is a hash of the input parameters.

Components
----------
1.  FinBERT singleton                    — load once, reuse across requests
2.  finbert_score_single()               — single-text inference
3.  finbert_score_batch()                — batched inference (production path)
4.  aggregate_daily_sentiment()          — daily aggregation helper
5.  align_sentiment_with_prices()        — sentiment ↔ price lead/lag analysis
6.  NMF model cache (joblib)             — fit once, load from disk on reuse
7.  pipeline_health()                    — monitoring endpoint
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── model cache directory ──────────────────────────────────────────────────
MODEL_CACHE_DIR = Path(os.environ.get("FYNNANCES_MODEL_CACHE", "/tmp/fynnances_models"))
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── module-level FinBERT singleton ─────────────────────────────────────────
_finbert_pipeline = None
_finbert_load_time: Optional[float] = None
_finbert_load_error: Optional[str] = None


def _load_finbert():
    """
    Load ProsusAI/finbert into a transformers pipeline singleton.

    Called lazily on first use. Uses the local HuggingFace cache if the
    model has already been downloaded; otherwise downloads ~438MB.

    Thread safety: Django/Gunicorn workers are separate processes, so
    a module-level global is safe within a single worker. For true
    multi-threaded servers (uvicorn async), wrap in a threading.Lock.
    """
    global _finbert_pipeline, _finbert_load_time, _finbert_load_error

    if _finbert_pipeline is not None:
        return _finbert_pipeline

    try:
        from transformers import pipeline as hf_pipeline
        t0 = time.perf_counter()
        _finbert_pipeline = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            return_all_scores=True,
            # Keep on CPU by default; set device=0 for GPU
        )
        _finbert_load_time = time.perf_counter() - t0
        logger.info(f"FinBERT loaded in {_finbert_load_time:.2f}s")
        _finbert_load_error = None
    except ImportError:
        _finbert_load_error = (
            "transformers is not installed. Run: pip install transformers torch. "
            "FinBERT requires PyTorch."
        )
        logger.error(_finbert_load_error)
    except Exception as exc:
        _finbert_load_error = f"FinBERT load failed: {exc}"
        logger.error(_finbert_load_error)

    return _finbert_pipeline


def finbert_score_single(text: str) -> Dict[str, Any]:
    """
    Score a single text string with FinBERT.

    Returns
    -------
    {
        "label": "positive" | "negative" | "neutral",
        "positive": float,
        "negative": float,
        "neutral":  float,
        "confidence": float   # score of the winning label
    }
    """
    pipe = _load_finbert()
    if pipe is None:
        return {"error": _finbert_load_error or "FinBERT pipeline unavailable."}

    # FinBERT has a 512-token limit; truncate long inputs
    text = text[:1800]

    try:
        raw = pipe(text)[0]  # list of {label, score}
        scores = {item["label"].lower(): round(float(item["score"]), 6) for item in raw}
        label  = max(scores, key=scores.get)
        return {
            "label":      label,
            "positive":   scores.get("positive", 0.0),
            "negative":   scores.get("negative", 0.0),
            "neutral":    scores.get("neutral",  0.0),
            "confidence": scores[label],
        }
    except Exception as exc:
        return {"error": f"FinBERT inference failed: {exc}"}


def finbert_score_batch(texts: List[str], batch_size: int = 32) -> List[Dict[str, Any]]:
    """
    Score a list of texts with FinBERT using batched forward passes.

    This is the production inference path. Processing 200 articles in
    batches of 32 is ~8× faster than one-at-a-time on CPU.

    Parameters
    ----------
    texts      : list of text strings
    batch_size : number of texts per forward pass (tune to your RAM)

    Returns
    -------
    List of score dicts, same order as input texts.
    Empty texts are returned as neutral (0.33/0.33/0.33).
    """
    pipe = _load_finbert()
    if pipe is None:
        error_result = {"error": _finbert_load_error or "FinBERT pipeline unavailable.",
                        "label": "neutral", "positive": 0.33, "negative": 0.33, "neutral": 0.33,
                        "confidence": 0.33}
        return [error_result] * len(texts)

    # Truncate and handle empty
    processed = [t[:1800] if t and t.strip() else " " for t in texts]

    results = []
    try:
        for i in range(0, len(processed), batch_size):
            batch = processed[i: i + batch_size]
            raw_batch = pipe(batch)
            for raw in raw_batch:
                scores = {item["label"].lower(): round(float(item["score"]), 6) for item in raw}
                label  = max(scores, key=scores.get)
                results.append({
                    "label":      label,
                    "positive":   scores.get("positive", 0.0),
                    "negative":   scores.get("negative", 0.0),
                    "neutral":    scores.get("neutral",  0.0),
                    "confidence": scores[label],
                })
    except Exception as exc:
        logger.error(f"FinBERT batch inference failed: {exc}")
        fallback = {"label": "neutral", "positive": 0.33, "negative": 0.33,
                    "neutral": 0.33, "confidence": 0.33}
        results.extend([fallback] * (len(texts) - len(results)))

    return results


def aggregate_daily_sentiment(
    scored_articles: List[Dict[str, Any]],
    date_key: str = "date",
    pos_key: str = "positive",
    neg_key: str = "negative",
    neu_key: str = "neutral",
) -> List[Dict[str, Any]]:
    """
    Aggregate per-article sentiment scores into daily means.

    Parameters
    ----------
    scored_articles : list of article dicts with date and sentiment fields
    date_key        : key containing the date string (YYYY-MM-DD)
    pos_key         : key for positive probability
    neg_key         : key for negative probability
    neu_key         : key for neutral probability

    Returns
    -------
    List of daily aggregates, sorted by date ascending.
    """
    from collections import defaultdict

    daily: Dict[str, Dict] = defaultdict(lambda: {"pos": [], "neg": [], "neu": [], "n": 0})

    for article in scored_articles:
        date = str(article.get(date_key, "unknown"))[:10]
        if date == "unknown":
            continue
        daily[date]["pos"].append(float(article.get(pos_key, 0)))
        daily[date]["neg"].append(float(article.get(neg_key, 0)))
        daily[date]["neu"].append(float(article.get(neu_key, 0)))
        daily[date]["n"] += 1

    aggregated = []
    for date in sorted(daily.keys()):
        d = daily[date]
        aggregated.append({
            "date":         date,
            "n_articles":   d["n"],
            "avg_positive": round(float(np.mean(d["pos"])), 6),
            "avg_negative": round(float(np.mean(d["neg"])), 6),
            "avg_neutral":  round(float(np.mean(d["neu"])), 6),
            "net_sentiment": round(float(np.mean(d["pos"])) - float(np.mean(d["neg"])), 6),
        })

    return aggregated


def align_sentiment_with_prices(
    daily_sentiment: List[Dict[str, Any]],
    ticker: str,
    sentiment_col: str = "avg_positive",
) -> Dict[str, Any]:
    """
    Align daily sentiment with yfinance prices and compute lead/lag correlations.

    Lead/lag analysis at lags 0–5 tests whether sentiment has predictive
    content. The empirical finding (Tetlock 2007, Loughran & McDonald 2011):
    - Lag 0 is strong but untradeable (market already reacted)
    - Lag 1 is the first actionable signal
    - Lags 2–5 often decay or reverse

    Returns
    -------
    {
        "aligned_data":      [...],   # merged daily rows
        "lag_correlations":  {...},   # Pearson r at lags 0-5
        "signal_quality":    str,     # plain-English interpretation
        "insights":          str
    }
    """
    try:
        import yfinance as yf
        import pandas as pd
    except ImportError:
        return {"error": "yfinance and pandas are required for price alignment."}

    if not daily_sentiment:
        return {"error": "daily_sentiment is empty."}

    sent_df = pd.DataFrame(daily_sentiment)
    if "date" not in sent_df.columns:
        return {"error": "Each daily_sentiment item must have a 'date' field (YYYY-MM-DD)."}

    sent_df["date"] = pd.to_datetime(sent_df["date"])
    sent_df = sent_df.set_index("date").sort_index()

    if sentiment_col not in sent_df.columns:
        return {"error": f"Sentiment column '{sentiment_col}' not found. "
                         f"Available: {list(sent_df.columns)}"}

    start = str(sent_df.index.min().date())
    end   = str((sent_df.index.max() + pd.Timedelta(days=5)).date())

    try:
        price_df = yf.download(ticker, start=start, end=end,
                               auto_adjust=True, progress=False)["Close"]
    except Exception as exc:
        return {"error": f"yfinance download failed: {exc}"}

    if price_df.empty:
        return {"error": f"No price data for {ticker} in the given date range."}

    price_df = price_df.to_frame(name="close")
    price_df["return_1d"] = price_df["close"].pct_change()

    merged = sent_df[[sentiment_col]].join(price_df, how="inner").dropna()

    if len(merged) < 5:
        return {"error": f"Only {len(merged)} overlapping dates — too few for correlation analysis."}

    # Lead/lag correlations: sentiment[t-k] vs return[t]
    lag_corrs = {}
    for lag in range(6):
        if lag == 0:
            corr_series = merged[sentiment_col].corr(merged["return_1d"])
        else:
            corr_series = merged[sentiment_col].shift(lag).corr(merged["return_1d"])
        lag_corrs[f"lag_{lag}"] = round(float(corr_series), 4) if not np.isnan(corr_series) else None

    # Signal quality interpretation
    lag1_corr = lag_corrs.get("lag_1", 0) or 0
    if abs(lag1_corr) > 0.3:
        signal_quality = (
            f"STRONG predictive signal at lag 1 (r={lag1_corr:.3f}). "
            "Yesterday's sentiment meaningfully predicts today's return. This is actionable."
        )
    elif abs(lag1_corr) > 0.15:
        signal_quality = (
            f"MODERATE signal at lag 1 (r={lag1_corr:.3f}). "
            "Some predictive content but likely needs combining with other signals."
        )
    else:
        signal_quality = (
            f"WEAK signal at lag 1 (r={lag1_corr:.3f}). "
            "Sentiment alone has limited predictive power over this window. "
            "Consider longer aggregation windows or alternative sentiment sources."
        )

    aligned_rows = []
    for ts, row in merged.iterrows():
        aligned_rows.append({
            "date":        str(ts.date()),
            "close":       round(float(row["close"]), 4),
            "return_1d":   round(float(row["return_1d"]), 6) if not np.isnan(row["return_1d"]) else None,
            sentiment_col: round(float(row[sentiment_col]), 6),
        })

    return {
        "ticker": ticker,
        "sentiment_col": sentiment_col,
        "n_days": len(merged),
        "date_range": {"start": start, "end": str(merged.index.max().date())},
        "lag_correlations": lag_corrs,
        "signal_quality": signal_quality,
        "aligned_data": aligned_rows,
        "insights": (
            f"Sentiment-price alignment for {ticker}: {len(merged)} overlapping trading days. "
            f"Lead/lag correlations — lag 0 (same day): {lag_corrs.get('lag_0')}, "
            f"lag 1 (actionable): {lag_corrs.get('lag_1')}, "
            f"lag 2: {lag_corrs.get('lag_2')}. "
            f"{signal_quality} "
            "Academic reference: Tetlock (2007) found that high media pessimism predicts "
            "downward pressure on market prices and subsequent price reversals, consistent "
            "with noise trader overreaction."
        ),
    }


# ── NMF model cache ────────────────────────────────────────────────────────

def _nmf_cache_key(params: Dict) -> str:
    """Generate a deterministic cache key from NMF fit parameters."""
    serialized = json.dumps(params, sort_keys=True)
    return hashlib.md5(serialized.encode()).hexdigest()


def load_or_fit_nmf(
    matrix: np.ndarray,
    n_components: int,
    random_state: int = 42,
    cache_key_params: Optional[Dict] = None,
) -> tuple:
    """
    Load a cached NMF model from disk, or fit a new one and cache it.

    Parameters
    ----------
    matrix           : input matrix to decompose
    n_components     : number of NMF components
    random_state     : reproducibility seed
    cache_key_params : additional params for cache key (e.g., ticker list, date range)

    Returns
    -------
    (W, H, model, was_cached: bool)
    """
    try:
        import joblib
        from sklearn.decomposition import NMF
    except ImportError:
        from sklearn.decomposition import NMF
        model = NMF(n_components=n_components, init="random",
                    random_state=random_state, max_iter=500)
        W = model.fit_transform(matrix)
        return W, model.components_, model, False

    params = {"n_components": n_components, "random_state": random_state,
              **(cache_key_params or {})}
    key = _nmf_cache_key(params)
    cache_path = MODEL_CACHE_DIR / f"nmf_{key}.joblib"

    if cache_path.exists():
        try:
            cached = joblib.load(cache_path)
            logger.info(f"NMF model loaded from cache: {cache_path}")
            return cached["W"], cached["H"], cached["model"], True
        except Exception:
            cache_path.unlink(missing_ok=True)

    from sklearn.decomposition import NMF
    model = NMF(n_components=n_components, init="random",
                random_state=random_state, max_iter=500)
    W = model.fit_transform(matrix)
    H = model.components_

    try:
        joblib.dump({"W": W, "H": H, "model": model}, cache_path)
        logger.info(f"NMF model cached to: {cache_path}")
    except Exception as exc:
        logger.warning(f"Failed to cache NMF model: {exc}")

    return W, H, model, False


# ── monitoring ─────────────────────────────────────────────────────────────

def pipeline_health() -> Dict[str, Any]:
    """
    Return diagnostic information about the ML pipeline.

    Used by the /calc/pipeline-health/ monitoring endpoint.
    """
    health: Dict[str, Any] = {
        "finbert": {
            "loaded": _finbert_pipeline is not None,
            "load_time_seconds": round(_finbert_load_time, 3) if _finbert_load_time else None,
            "load_error": _finbert_load_error,
        },
        "model_cache_dir": str(MODEL_CACHE_DIR),
        "nmf_cached_models": [],
        "dependencies": {},
    }

    # Scan cached NMF models
    try:
        cached = list(MODEL_CACHE_DIR.glob("nmf_*.joblib"))
        health["nmf_cached_models"] = [
            {
                "file": f.name,
                "size_mb": round(f.stat().st_size / (1024 ** 2), 2),
            }
            for f in cached
        ]
    except Exception:
        pass

    # Dependency availability
    for pkg in ["transformers", "torch", "sklearn", "yfinance", "feedparser", "warcio"]:
        try:
            __import__(pkg)
            health["dependencies"][pkg] = "available"
        except ImportError:
            health["dependencies"][pkg] = "NOT INSTALLED"

    return health