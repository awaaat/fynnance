"""
alternative_data_tasks.py
=========================
Financial Data — Module 4: Alternative Data
Celery Async Task Definitions

Why tasks exist
---------------
Every function in alternative_data_calcs.py that either:
  (a) reads a large file from disk (Reddit CSV: 28k rows, YouTube JSON: 2k items)
  (b) runs a CPU-bound computation for > 200ms (LSA, similarity comparison)
  (c) hits an external API (Google Trends via requests)

...must not run inside a Django request-response cycle.  Doing so blocks the
worker thread, preventing it from serving other requests.  At scale (50 concurrent
users), a single 3-second Reddit analysis call would exhaust a 4-worker gunicorn
pool in seconds.

Architecture
------------
                   HTTP POST
    Client ──────────────────► Django View
                               │
                        Validate inputs
                               │
                        result = cache.get(job_id) — if already done
                               │
                        task.delay(**kwargs) ──► Celery Worker
                               │                       │
                        Return {job_id}          Run calc function
                               │                       │
                   HTTP GET /status/<job_id>/    Store result in Redis
    Client ──────────────────► Django View
                               │
                        result = cache.get(job_id)
                               │
                        Return result or {"status": "pending"}

Redis key TTL
-------------
Results are stored in Redis with a 24-hour TTL.  After that, the client
must re-submit the job.  This is appropriate for financial analysis results
which go stale anyway.

Celery configuration (add to settings.py)
------------------------------------------
    CELERY_BROKER_URL    = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND = "redis://localhost:6379/0"
    CELERY_TASK_SERIALIZER = "json"
    CELERY_RESULT_SERIALIZER = "json"
    CELERY_ACCEPT_CONTENT = ["json"]
    CELERY_TASK_TIME_LIMIT = 300        # 5-minute hard kill on runaway tasks
    CELERY_TASK_SOFT_TIME_LIMIT = 240   # 4-minute soft warning before kill
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, Dict, List, Optional

from celery import shared_task
from django.core.cache import cache

from .calcs.alternative_data_calcs import (
    analyze_reddit_csv,
    analyze_single_comment,
    analyze_youtube_json,
    compute_tfidf,
    multi_source_sentiment_fusion,
    run_lsa_on_documents,
    sentiment_vs_market_backtest,
    similarity_comparison_table,
    trend_strength_analysis,
)
from .pipelines import (
    aggregate_daily_sentiment,
    align_sentiment_with_prices,
    finbert_score_batch,
    make_nmf_cache_key,
    make_tfidf_cache_key,
    make_topic_model_cache_key,
    registry,
)

logger = logging.getLogger(__name__)

# Redis TTL for job results: 24 hours
_RESULT_TTL = 86_400

# Key prefixes
_JOB_KEY    = "altdata:job:{job_id}"
_STATUS_KEY = "altdata:status:{job_id}"


# ============================================================================
#  JOB LIFECYCLE HELPERS
# ============================================================================

def _job_key(job_id: str) -> str:
    return f"altdata:job:{job_id}"


def _status_key(job_id: str) -> str:
    return f"altdata:status:{job_id}"


def _set_running(job_id: str) -> None:
    cache.set(_status_key(job_id), "running", timeout=_RESULT_TTL)


def _set_success(job_id: str, result: Dict) -> None:
    cache.set(_job_key(job_id), json.dumps(result), timeout=_RESULT_TTL)
    cache.set(_status_key(job_id), "success", timeout=_RESULT_TTL)


def _set_failure(job_id: str, error: str) -> None:
    cache.set(_job_key(job_id), json.dumps({"error": error}), timeout=_RESULT_TTL)
    cache.set(_status_key(job_id), "failed", timeout=_RESULT_TTL)


def get_job_result(job_id: str) -> Dict:
    """
    Poll a job result from Redis.

    Returns
    -------
    {status: "pending"}            — task not started yet
    {status: "running"}            — task in progress
    {status: "success", data: ...} — completed
    {status: "failed",  error: ...}— failed
    {status: "expired"}            — result TTL exceeded
    """
    status = cache.get(_status_key(job_id))

    if status is None:
        return {"status": "pending"}
    if status == "running":
        return {"status": "running"}

    raw = cache.get(_job_key(job_id))
    if raw is None:
        return {"status": "expired"}

    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"status": "failed", "error": "Result deserialization error"}

    if status == "failed":
        return {"status": "failed", "error": payload.get("error", "Unknown error")}

    return {"status": "success", "data": payload}


def make_job_id(prefix: str, **kwargs) -> str:
    """
    Generate a deterministic job ID from task prefix + parameters.
    Identical inputs return the same job ID — callers can check if the
    result is already cached before dispatching a new task.
    """
    raw   = json.dumps(kwargs, sort_keys=True, default=str)
    digest = hashlib.md5(raw.encode()).hexdigest()[:16]
    return f"{prefix}_{digest}"


# ============================================================================
#  LESSON 1 — SIMILARITY & TF-IDF TASKS
# ============================================================================

@shared_task(bind=True, name="altdata.similarity_comparison")
def task_similarity_comparison(
    self,
    job_id: str,
    vec_a: List[float],
    vec_b: List[float],
    label_a: str = "Asset A",
    label_b: str = "Asset B",
) -> None:
    """
    Async wrapper for similarity_comparison_table().

    All six metrics (Euclidean, Manhattan, Chebyshev, Cosine, Pearson,
    Spearman) with financial interpretation.

    Dispatched from: AlternativeData views for large vectors.
    Synchronous for small vectors (< 1000 elements) — see views.py.
    """
    _set_running(job_id)
    t0 = time.perf_counter()
    try:
        result = similarity_comparison_table(vec_a, vec_b, label_a, label_b)
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _set_success(job_id, result)
    except Exception as exc:
        logger.exception("[altdata.similarity_comparison] job_id=%s failed", job_id)
        _set_failure(job_id, str(exc))


@shared_task(bind=True, name="altdata.tfidf")
def task_tfidf(
    self,
    job_id: str,
    documents: List[str],
    max_features: int = 200,
    top_n: int = 10,
) -> None:
    """
    TF-IDF computation on a text corpus.

    Uses pipelines.registry.get_or_fit_tfidf() so identical corpora
    (same cache key) reload from disk in milliseconds.
    """
    _set_running(job_id)
    t0 = time.perf_counter()
    try:
        cache_key = make_tfidf_cache_key(documents, max_features)
        vectorizer, dtm = registry.get_or_fit_tfidf(
            documents, max_features, cache_key
        )
        import numpy as np
        feature_names = vectorizer.get_feature_names_out().tolist()
        dense = dtm.toarray()

        top_terms_per_doc = []
        for i, doc in enumerate(documents):
            row     = dense[i]
            indices = np.argsort(row)[-top_n:][::-1]
            terms   = [
                (feature_names[j], round(float(row[j]), 4))
                for j in indices if row[j] > 0
            ]
            top_terms_per_doc.append({
                "doc_index":   i,
                "doc_preview": doc[:80] + ("…" if len(doc) > 80 else ""),
                "top_terms":   terms,
            })

        result = {
            "top_terms_per_doc": top_terms_per_doc,
            "feature_names":     feature_names[:50],
            "num_docs":          len(documents),
            "vocab_size":        len(feature_names),
            "cache_key":         cache_key,
            "elapsed_ms":        round((time.perf_counter() - t0) * 1000, 2),
        }
        _set_success(job_id, result)
    except Exception as exc:
        logger.exception("[altdata.tfidf] job_id=%s failed", job_id)
        _set_failure(job_id, str(exc))


@shared_task(bind=True, name="altdata.lsa")
def task_lsa(
    self,
    job_id: str,
    documents: List[str],
    n_components: int = 2,
    random_state: int = 42,
) -> None:
    """
    LSA via TF-IDF + TruncatedSVD.

    Both the TF-IDF fit and the SVD fit are cached independently so
    re-running LSA with a different n_components on the same corpus
    only refits the SVD, not the vectorizer.
    """
    _set_running(job_id)
    t0 = time.perf_counter()
    try:
        result = run_lsa_on_documents(documents, n_components, random_state)
        if "error" in result:
            _set_failure(job_id, result["error"])
            return
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _set_success(job_id, result)
    except Exception as exc:
        logger.exception("[altdata.lsa] job_id=%s failed", job_id)
        _set_failure(job_id, str(exc))


# ============================================================================
#  LESSON 4 — REDDIT & YOUTUBE TASKS
# ============================================================================

@shared_task(bind=True, name="altdata.reddit_analysis")
def task_reddit_analysis(
    self,
    job_id: str,
    csv_path: str,
    max_rows: int = 5000,
) -> None:
    """
    Full Reddit CSV sentiment analysis.

    Reads up to max_rows from the CSV, runs VADER/lexicon sentiment,
    aggregates by day, detects sentiment regime.

    File: reddit_comments.csv (28,253 rows, r/cryptocurrency, July 2024)
    Typical runtime: 15–45 seconds depending on max_rows and CPU speed.
    """
    _set_running(job_id)
    t0 = time.perf_counter()
    try:
        result = analyze_reddit_csv(csv_path, max_rows)
        if "error" in result:
            _set_failure(job_id, result["error"])
            return
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _set_success(job_id, result)
    except Exception as exc:
        logger.exception("[altdata.reddit_analysis] job_id=%s failed", job_id)
        _set_failure(job_id, str(exc))


@shared_task(bind=True, name="altdata.youtube_analysis")
def task_youtube_analysis(
    self,
    job_id: str,
    json_path: str,
    max_items: int = 2101,
) -> None:
    """
    Full YouTube comments JSON analysis.

    Extracts, scores, and engagement-weights 2,101 comment threads.
    Typical runtime: 10–30 seconds.
    """
    _set_running(job_id)
    t0 = time.perf_counter()
    try:
        result = analyze_youtube_json(json_path, max_items)
        if "error" in result:
            _set_failure(job_id, result["error"])
            return
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _set_success(job_id, result)
    except Exception as exc:
        logger.exception("[altdata.youtube_analysis] job_id=%s failed", job_id)
        _set_failure(job_id, str(exc))


@shared_task(bind=True, name="altdata.sentiment_backtest")
def task_sentiment_backtest(
    self,
    job_id: str,
    sentiment_scores: List[float],
    return_values: List[float],
    lag_days: int = 1,
    signal_label: str = "Sentiment",
) -> None:
    """
    Back-test: does this sentiment time series predict returns?

    Runs the hit-rate, Sharpe, and cumulative return calculations.
    Dispatched asynchronously when the input series is long (> 500 periods).
    """
    _set_running(job_id)
    t0 = time.perf_counter()
    try:
        result = sentiment_vs_market_backtest(
            sentiment_scores, return_values, lag_days, signal_label
        )
        if "error" in result:
            _set_failure(job_id, result["error"])
            return
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _set_success(job_id, result)
    except Exception as exc:
        logger.exception("[altdata.sentiment_backtest] job_id=%s failed", job_id)
        _set_failure(job_id, str(exc))


@shared_task(bind=True, name="altdata.multi_source_fusion")
def task_multi_source_fusion(
    self,
    job_id: str,
    reddit_result: Dict,
    youtube_result: Dict,
    weights: Optional[Dict[str, float]] = None,
) -> None:
    """
    Fuse Reddit and YouTube sentiment into a composite trading signal.

    Dispatched asynchronously when either upstream result was itself
    produced by an async task (the fusion must wait for both).
    """
    _set_running(job_id)
    t0 = time.perf_counter()
    try:
        result = multi_source_sentiment_fusion(reddit_result, youtube_result, weights)
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _set_success(job_id, result)
    except Exception as exc:
        logger.exception("[altdata.multi_source_fusion] job_id=%s failed", job_id)
        _set_failure(job_id, str(exc))


@shared_task(bind=True, name="altdata.sentiment_price_alignment")
def task_sentiment_price_alignment(
    self,
    job_id: str,
    daily_sentiment: List[Dict],
    ticker: str,
    sentiment_col: str = "avg_positive",
) -> None:
    """
    Align a daily sentiment series with yfinance price data.

    Computes lead/lag correlations at lags 0–5 to find the optimal
    prediction horizon. Calls yfinance externally — network latency
    makes this unsuitable for synchronous view handling.

    Uses pipelines.align_sentiment_with_prices() which is the shared
    implementation used by both Module 4 and Module 5.
    """
    _set_running(job_id)
    t0 = time.perf_counter()
    try:
        result = align_sentiment_with_prices(daily_sentiment, ticker, sentiment_col)
        if "error" in result:
            _set_failure(job_id, result["error"])
            return
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _set_success(job_id, result)
    except Exception as exc:
        logger.exception("[altdata.sentiment_price_alignment] job_id=%s failed", job_id)
        _set_failure(job_id, str(exc))