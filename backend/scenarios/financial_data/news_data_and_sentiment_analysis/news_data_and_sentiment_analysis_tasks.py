"""
news_data_and_sentiment_analysis_tasks.py
==========================================
Financial Data — Module 5: Celery Async Tasks
WorldQuant University | Real-World Application Engine

PATH: financial_data/news_data_and_sentiment_analysis/tasks/news_data_and_sentiment_analysis_tasks.py

Why Celery tasks?
-----------------
Every heavy operation in Module 5 — FinBERT batch inference, GDELT
timeseries fetching (N × HTTP calls), WARC streaming (~1GB), yfinance
downloads — would block a Django worker thread for 30–300 seconds if
run synchronously. That kills concurrency.

The pattern used here:
1. View receives request → immediately dispatches Celery task → returns
   {status: "accepted", job_id, poll_url} in < 50ms.
2. Celery worker picks up task, runs the heavy operation.
3. Result is stored in Redis with a 24h TTL under job_id.
4. Client polls GET /calc/job/<job_id>/ until status = "success".

Job ID determinism
------------------
make_job_id() is deterministic: same input parameters → same job_id.
This means if two users request the same computation simultaneously,
the second one sees "success" from cache instead of queuing a duplicate.

Redis key format: fynnances:job:{job_id}
TTL: 24 hours (configurable via FYNNANCES_JOB_TTL_SECONDS env var)
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Redis / job store ──────────────────────────────────────────────────────
_JOB_PREFIX = "fynnances:job:"
_JOB_TTL    = int(__import__("os").environ.get("FYNNANCES_JOB_TTL_SECONDS", 86400))  # 24h


def _get_redis():
    """Return a Redis client. Raises ImportError if redis-py not installed."""
    try:
        import redis as redis_lib
        url = __import__("os").environ.get("REDIS_URL", "redis://localhost:6379/0")
        return redis_lib.from_url(url, decode_responses=True)
    except ImportError:
        raise ImportError("redis is not installed. Run: pip install redis")


def make_job_id(prefix: str, **params) -> str:
    """
    Generate a deterministic job ID from a prefix and parameter dict.

    Same prefix + same params → same job_id → cached result returned
    instead of queueing a duplicate task.
    """
    payload = json.dumps(params, sort_keys=True, default=str)
    hash_   = hashlib.sha256(f"{prefix}:{payload}".encode()).hexdigest()[:16]
    return f"{prefix}_{hash_}"


def _store_result(job_id: str, result: Dict[str, Any]) -> None:
    """Persist a job result to Redis with TTL."""
    try:
        r = _get_redis()
        r.setex(
            name=f"{_JOB_PREFIX}{job_id}",
            time=_JOB_TTL,
            value=json.dumps(result),
        )
    except Exception as exc:
        logger.error(f"Failed to store job result for {job_id}: {exc}")


def _store_status(job_id: str, status: str) -> None:
    """Store a status-only marker (running / failed)."""
    _store_result(job_id, {"status": status})


def get_job_result(job_id: str) -> Dict[str, Any]:
    """
    Retrieve job result from Redis.

    Returns
    -------
    {status: "pending"}              — key not found
    {status: "running"}              — task in progress
    {status: "success", data: {...}} — completed
    {status: "failed",  error: "…"} — failed
    {status: "expired"}              — TTL exceeded
    """
    try:
        r = _get_redis()
        raw = r.get(f"{_JOB_PREFIX}{job_id}")
        if raw is None:
            return {"status": "pending"}
        return json.loads(raw)
    except Exception as exc:
        logger.error(f"get_job_result failed for {job_id}: {exc}")
        return {"status": "pending"}


# ── Celery app ─────────────────────────────────────────────────────────────
try:
    from celery import shared_task as _shared_task
    _USE_CELERY = True
except ImportError:
    # Fallback: run synchronously if Celery not available
    # (useful for local dev without a Redis/RabbitMQ broker)
    _USE_CELERY = False

    def _shared_task(fn=None, **kwargs):
        """No-op decorator; run task body synchronously."""
        if fn is not None:
            def _sync_delay(*args, **kw):
                fn(*args, **kw)
            fn.delay = _sync_delay
            return fn
        def _decorator(f):
            def _sync_delay(*args, **kw):
                f(*args, **kw)
            f.delay = _sync_delay
            return f
        return _decorator


# ============================================================================
# LESSON 1 — NMF TASKS
# ============================================================================

@_shared_task(bind=True, max_retries=2, default_retry_delay=30)
def task_nmf_portfolio_diversification(
    self,
    job_id: str,
    tickers: List[str],
    start_date: str,
    end_date: str,
    n_components: int,
    n_top_assets: int,
    shift_negative: bool,
) -> None:
    """
    Celery task: NMF on a yfinance correlation matrix.

    Expected runtime: 15–60s (dominated by yfinance download latency).
    Memory: O(n_tickers²) for the correlation matrix. Fine up to ~500 tickers.
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            nmf_portfolio_diversification,
        )
        result = nmf_portfolio_diversification(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            n_components=n_components,
            n_top_assets=n_top_assets,
            shift_negative=shift_negative,
        )
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_nmf_portfolio_diversification failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


@_shared_task(bind=True, max_retries=2, default_retry_delay=30)
def task_nmf_topic_modeling(
    self,
    job_id: str,
    texts: List[str],
    n_topics: int,
    max_features: int,
    n_top_words: int,
    random_state: int,
) -> None:
    """
    Celery task: TF-IDF + NMF topic modeling on a news corpus.

    Expected runtime: 1–30s depending on corpus size.
    Memory: O(n_documents × max_features) for the document-term matrix.
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            nmf_topic_modeling,
        )
        result = nmf_topic_modeling(
            texts=texts,
            n_topics=n_topics,
            max_features=max_features,
            n_top_words=n_top_words,
            random_state=random_state,
        )
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_nmf_topic_modeling failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


# ============================================================================
# LESSON 2 — NEWS DATA TASKS
# ============================================================================

@_shared_task(bind=True, max_retries=2, default_retry_delay=15)
def task_fetch_newsapi_articles(
    self,
    job_id: str,
    query: str,
    api_key: str,
    language: str,
    max_articles: int,
    from_date: Optional[str],
    to_date: Optional[str],
) -> None:
    """
    Celery task: Fetch articles from NewsAPI.org.

    Expected runtime: 3–15s. NewsAPI rate limit: 100 req/day on free tier.
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            fetch_newsapi_articles,
        )
        result = fetch_newsapi_articles(
            query=query,
            api_key=api_key,
            language=language,
            max_articles=max_articles,
            from_date=from_date,
            to_date=to_date,
        )
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_fetch_newsapi_articles failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


# ============================================================================
# LESSON 2 — FINBERT TASKS
# ============================================================================

@_shared_task(
    bind=True,
    max_retries=1,
    default_retry_delay=60,
    # Soft time limit: 10 minutes (FinBERT batch on 200 articles ~2-8min on CPU)
    soft_time_limit=600,
    time_limit=660,
)
def task_finbert_batch_scoring(
    self,
    job_id: str,
    articles: List[Dict[str, Any]],
    text_field: str,
    max_articles: int,
    batch_size: int,
) -> None:
    """
    Celery task: Batch FinBERT scoring.

    This is the most resource-intensive task. FinBERT loads once per
    Celery worker process (model singleton in pipeline.py). Subsequent
    tasks in the same worker skip the 438MB load.

    Expected runtime: 30s–8min depending on article count and hardware.
    On GPU: 10–20× faster.
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            finbert_batch_score_articles,
        )
        result = finbert_batch_score_articles(
            articles=articles,
            text_field=text_field,
            max_articles=max_articles,
            batch_size=batch_size,
        )
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_finbert_batch_scoring failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


@_shared_task(bind=True, max_retries=2, default_retry_delay=30)
def task_sentiment_vs_price(
    self,
    job_id: str,
    daily_sentiment: List[Dict[str, Any]],
    ticker: str,
) -> None:
    """
    Celery task: Align daily sentiment with yfinance price data.
    Computes lead/lag correlations at lags 0–5.

    Expected runtime: 5–30s (yfinance download + correlation calcs).
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            sentiment_vs_stock_price,
        )
        result = sentiment_vs_stock_price(
            daily_sentiment=daily_sentiment,
            ticker=ticker,
        )
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_sentiment_vs_price failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


# ============================================================================
# LESSON 3 — COMMON CRAWL TASKS
# ============================================================================

@_shared_task(bind=True, max_retries=2, default_retry_delay=30)
def task_cc_warc_paths(self, job_id: str, year: int, month: int) -> None:
    """
    Celery task: Fetch CC-NEWS WARC index for a given year/month.
    Expected runtime: 5–20s (single gzipped index file download).
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            get_cc_news_warc_paths,
        )
        result = get_cc_news_warc_paths(year=year, month=month)
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_cc_warc_paths failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


@_shared_task(
    bind=True,
    max_retries=1,
    default_retry_delay=120,
    soft_time_limit=600,   # 10min soft limit
    time_limit=660,
)
def task_cc_warc_process_articles(
    self,
    job_id: str,
    warc_path: str,
    keyword: str,
    language_filter: bool,
    record_limit: int,
) -> None:
    """
    Celery task: Stream and parse a CC-NEWS WARC file.

    This is the slowest task in the system. Streaming 1GB of compressed
    WARC content and scanning it for a keyword can take 30–180 seconds
    on a typical server. The record_limit parameter caps processing
    to prevent runaway jobs.

    Expected runtime: 30s–3min.
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            process_cc_warc_articles,
        )
        result = process_cc_warc_articles(
            warc_path=warc_path,
            keyword=keyword,
            language_filter=language_filter,
            record_limit=record_limit,
        )
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_cc_warc_process_articles failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


# ============================================================================
# LESSON 3 — GDELT TASKS
# ============================================================================

@_shared_task(bind=True, max_retries=2, default_retry_delay=15)
def task_gdelt_gkg_single(self, job_id: str, timestamp: str, keyword: str) -> None:
    """
    Celery task: Download and parse a single GDELT GKG snapshot.
    Expected runtime: 5–20s.
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            fetch_gdelt_gkg_single,
        )
        result = fetch_gdelt_gkg_single(timestamp=timestamp, keyword=keyword)
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_gdelt_gkg_single failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


@_shared_task(
    bind=True,
    max_retries=1,
    default_retry_delay=60,
    soft_time_limit=900,   # 15min — may fetch up to 200 snapshots
    time_limit=960,
)
def task_gdelt_tone_timeseries(
    self,
    job_id: str,
    keyword: str,
    start_datetime: str,
    end_datetime: str,
    interval_minutes: int,
) -> None:
    """
    Celery task: Build GDELT intraday tone timeseries.

    Fetches up to 200 consecutive 15-minute GDELT snapshots.
    Each snapshot is one HTTP request (~5-10s). Total: up to 30min.
    In practice, most queries span 4-12 hours = 16-48 snapshots = 2-8min.

    Expected runtime: 2–30min.
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            fetch_gdelt_tone_timeseries,
        )
        result = fetch_gdelt_tone_timeseries(
            keyword=keyword,
            start_datetime=start_datetime,
            end_datetime=end_datetime,
            interval_minutes=interval_minutes,
        )
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_gdelt_tone_timeseries failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


@_shared_task(bind=True, max_retries=2, default_retry_delay=30)
def task_gdelt_intraday_alignment(
    self,
    job_id: str,
    tone_timeseries: List[Dict[str, Any]],
    ticker: str,
    date: str,
    tz_source: str,
    tz_target: str,
) -> None:
    """
    Celery task: Align GDELT intraday tone with yfinance 15-min price bars.
    Expected runtime: 10–30s (yfinance intraday download + merge).
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            gdelt_intraday_alignment,
        )
        result = gdelt_intraday_alignment(
            tone_timeseries=tone_timeseries,
            ticker=ticker,
            date=date,
            tz_source=tz_source,
            tz_target=tz_target,
        )
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_gdelt_intraday_alignment failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})


@_shared_task(bind=True, max_retries=2, default_retry_delay=15)
def task_gdelt_competitive_tone(
    self,
    job_id: str,
    companies: List[str],
    timestamp: str,
) -> None:
    """
    Celery task: Compare GDELT tone across multiple companies.
    One GDELT file download, parsed once, filtered per company.
    Expected runtime: 5–20s.
    """
    _store_status(job_id, "running")
    try:
        from financial_data.news_data_and_sentiment_analysis.news_data_and_sentiment_analysis_calcs import (
            gdelt_competitive_tone,
        )
        result = gdelt_competitive_tone(companies=companies, timestamp=timestamp)
        if "error" in result:
            _store_result(job_id, {"status": "failed", "error": result["error"]})
        else:
            _store_result(job_id, {"status": "success", "data": result})
    except Exception as exc:
        logger.error(f"task_gdelt_competitive_tone failed: {exc}")
        _store_result(job_id, {"status": "failed", "error": str(exc)})