"""
views.py  -  News Data and Sentiment Analysis module
=====================================================
Financial Data — Module 5
WorldQuant University  |  Real-World Application Engine

PATH: financial_data/news_data_and_sentiment_analysis/views/news_data_and_sentiment_analysis_views.py

Response contract
-----------------
Fast endpoints (< 500ms):
    POST → {status, data, meta: {elapsed_ms}}

Async endpoints (anything that hits FinBERT, yfinance, GDELT, WARC):
    POST → {status: "accepted", job_id, poll_url}
    GET  /calc/job/<job_id>/  → {status, data} | {status: "running"} | {status: "pending"}

This split means the client never blocks on a 30-second WARC stream.
A job_id is deterministic: same inputs → same job_id, so the frontend
can check if a result is already cached before dispatching.
"""

from __future__ import annotations

import time
from typing import Any

from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from ..news_data_and_sentiment_analysis_calcs import (
    fetch_google_rss_news,
    fetch_yfinance_news,
    get_cc_warc_file_info,
    nmf_factor_analysis,
    nmf_toy_example,
    score_single_text_finbert,
)
from financial_data.pipeline import pipeline_health
from ..tasks.news_data_and_sentiment_analysis_tasks import (
    get_job_result,
    make_job_id,
    task_cc_warc_paths,
    task_cc_warc_process_articles,
    task_fetch_newsapi_articles,
    task_finbert_batch_scoring,
    task_gdelt_competitive_tone,
    task_gdelt_gkg_single,
    task_gdelt_intraday_alignment,
    task_gdelt_tone_timeseries,
    task_nmf_portfolio_diversification,
    task_nmf_topic_modeling,
    task_sentiment_vs_price,
)


# ---------------------------------------------------------------------------
#  Shared helpers
# ---------------------------------------------------------------------------

def _ok(data: Any, elapsed_ms: float) -> Response:
    return Response(
        {"status": "success", "data": data, "meta": {"elapsed_ms": round(elapsed_ms, 2)}},
        status=status.HTTP_200_OK,
    )


def _accepted(job_id: str, poll_url: str) -> Response:
    """Returned immediately when a task is dispatched to Celery."""
    return Response(
        {
            "status":   "accepted",
            "job_id":   job_id,
            "poll_url": poll_url,
            "message":  "Task queued. Poll poll_url for results.",
        },
        status=status.HTTP_202_ACCEPTED,
    )


def _err(message: str, http_status: int = status.HTTP_400_BAD_REQUEST) -> Response:
    return Response({"status": "error", "error": message}, status=http_status)


def _timed(fn, *args, **kwargs):
    t0     = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - t0) * 1000


def _require_str(data: dict, key: str, max_len: int = 500):
    val = data.get(key, "")
    if not val or not isinstance(val, str):
        return None, _err(f"'{key}' is required and must be a non-empty string.")
    if len(val) > max_len:
        return None, _err(f"'{key}' exceeds max length of {max_len} characters.")
    return val.strip(), None


def _require_list_of_str(data: dict, key: str):
    val = data.get(key)
    if not val or not isinstance(val, list):
        return None, _err(f"'{key}' is required and must be a non-empty list.")
    if not all(isinstance(v, str) for v in val):
        return None, _err(f"All elements in '{key}' must be strings.")
    return val, None


def _require_list_of_list_float(data: dict, key: str):
    val = data.get(key)
    if not val or not isinstance(val, list):
        return None, _err(f"'{key}' is required and must be a non-empty list of lists.")
    try:
        return [[float(x) for x in row] for row in val], None
    except (TypeError, ValueError):
        return None, _err(f"'{key}' must contain only numeric values.")


def _poll_url(request: Request, job_id: str) -> str:
    return request.build_absolute_uri(f"/news-sentiment/calc/job/{job_id}/")


# ============================================================================
#  JOB STATUS ENDPOINT  —  shared by all async views in this module
# ============================================================================

class JobStatusView(APIView):
    """
    GET /news-sentiment/calc/job/<job_id>/

    Poll the status of any async task dispatched by this module.

    Response shapes
    ---------------
    {status: "pending"}              — not started yet
    {status: "running"}              — in progress
    {status: "success", data: {...}} — completed
    {status: "failed",  error: "…"} — failed
    """
    def get(self, request: Request, job_id: str) -> Response:
        result = get_job_result(job_id)
        return Response(result, status=status.HTTP_200_OK)


# ============================================================================
#  PIPELINE HEALTH
# ============================================================================

class PipelineHealthView(APIView):
    """
    GET /news-sentiment/calc/pipeline-health/

    Returns whether FinBERT is loaded, torch/transformers availability,
    on-disk model cache stats.
    """
    def get(self, request: Request) -> Response:
        result, elapsed = _timed(pipeline_health)
        return _ok(result, elapsed)


# ============================================================================
#  LESSON 1 — NMF
# ============================================================================

class NMFToyExampleView(APIView):
    """GET — synchronous, < 200ms."""
    def get(self, request: Request) -> Response:
        result, elapsed = _timed(nmf_toy_example)
        if "error" in result:
            return _err(result["error"])
        return _ok(result, elapsed)


class NMFPortfolioDiversificationView(APIView):
    """
    POST — async.  yfinance download + NMF fit.

    Body: {tickers, start_date, end_date, n_components?, n_top_assets?, shift_negative?}
    Returns: {status: "accepted", job_id, poll_url}
    """
    def post(self, request: Request) -> Response:
        data = request.data

        tickers, err = _require_list_of_str(data, "tickers")
        if err:
            return err
        if len(tickers) < 2:
            return _err("'tickers' must contain at least 2 symbols.")

        start, err = _require_str(data, "start_date", max_len=10)
        if err:
            return err

        end, err = _require_str(data, "end_date", max_len=10)
        if err:
            return err

        n_components   = int(data.get("n_components", 5))
        n_top_assets   = int(data.get("n_top_assets", 3))
        shift_negative = bool(data.get("shift_negative", False))

        job_id = make_job_id(
            "nmf_portdiv",
            tickers=sorted(tickers), start_date=start, end_date=end,
            n_components=n_components,
        )

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_nmf_portfolio_diversification.delay(
            job_id, tickers, start, end, n_components, n_top_assets, shift_negative
        )
        return _accepted(job_id, _poll_url(request, job_id))


class NMFFactorAnalysisView(APIView):
    """POST — synchronous, matrix ops on pre-computed W, < 200ms."""
    def post(self, request: Request) -> Response:
        data = request.data

        W_values, err = _require_list_of_list_float(data, "W_values")
        if err:
            return err

        ticker_labels, err = _require_list_of_str(data, "ticker_labels")
        if err:
            return err

        result, elapsed = _timed(
            nmf_factor_analysis,
            W_values=W_values,
            ticker_labels=ticker_labels,
            factor_labels=data.get("factor_labels") or None,
            n_top=int(data.get("n_top", 3)),
        )
        if "error" in result:
            return _err(result["error"])
        return _ok(result, elapsed)


# ============================================================================
#  LESSON 2 — NEWS DATA SOURCES
# ============================================================================

class YFinanceNewsView(APIView):
    """GET — synchronous. ?ticker=AAPL&max_articles=20"""
    def get(self, request: Request) -> Response:
        ticker = request.query_params.get("ticker", "").strip().upper()
        if not ticker:
            return _err("Query param 'ticker' is required.")
        max_articles = int(request.query_params.get("max_articles", 20))
        result, elapsed = _timed(fetch_yfinance_news, ticker=ticker, max_articles=max_articles)
        if "error" in result:
            return _err(result["error"], status.HTTP_502_BAD_GATEWAY)
        return _ok(result, elapsed)


class GoogleRSSNewsView(APIView):
    """GET — synchronous. ?query=nvidia+earnings&max_articles=30"""
    def get(self, request: Request) -> Response:
        query = request.query_params.get("query", "").strip()
        if not query:
            return _err("Query param 'query' is required.")
        max_articles = int(request.query_params.get("max_articles", 30))
        result, elapsed = _timed(fetch_google_rss_news, query=query, max_articles=max_articles)
        if "error" in result:
            return _err(result["error"], status.HTTP_502_BAD_GATEWAY)
        return _ok(result, elapsed)


class NewsAPIArticlesView(APIView):
    """
    POST — async.

    Body: {query, api_key, language?, max_articles?, from_date?, to_date?}
    """
    def post(self, request: Request) -> Response:
        data = request.data

        query, err = _require_str(data, "query")
        if err:
            return err

        api_key, err = _require_str(data, "api_key", max_len=64)
        if err:
            return err

        job_id = make_job_id(
            "newsapi",
            query=query,
            language=data.get("language", "en"),
            max_articles=data.get("max_articles", 100),
            from_date=data.get("from_date"),
            to_date=data.get("to_date"),
        )

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_fetch_newsapi_articles.delay(
            job_id,
            query=query,
            api_key=api_key,
            language=data.get("language", "en"),
            max_articles=int(data.get("max_articles", 100)),
            from_date=data.get("from_date") or None,
            to_date=data.get("to_date") or None,
        )
        return _accepted(job_id, _poll_url(request, job_id))


# ============================================================================
#  LESSON 2 — FINBERT
# ============================================================================

class FinBERTSingleTextView(APIView):
    """
    POST — synchronous. Single text, < 800ms with warm model.

    Body: {text}
    """
    def post(self, request: Request) -> Response:
        text, err = _require_str(request.data, "text", max_len=2000)
        if err:
            return err

        result, elapsed = _timed(score_single_text_finbert, text=text)
        if "error" in result:
            return _err(result["error"], status.HTTP_503_SERVICE_UNAVAILABLE)
        return _ok(result, elapsed)


class FinBERTBatchScoringView(APIView):
    """
    POST — async.  FinBERT must never block a Django worker.

    Body: {articles: [...], text_field?, max_articles?, batch_size?}
    Returns: {status: "accepted", job_id, poll_url}
    """
    def post(self, request: Request) -> Response:
        data     = request.data
        articles = data.get("articles")

        if not articles or not isinstance(articles, list):
            return _err("'articles' is required and must be a non-empty list.")

        text_field   = data.get("text_field", "description")
        max_articles = int(data.get("max_articles", 200))
        batch_size   = int(data.get("batch_size", 32))

        job_id = make_job_id(
            "finbert_batch",
            n_articles=len(articles),
            text_field=text_field,
            max_articles=max_articles,
        )

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_finbert_batch_scoring.delay(
            job_id, articles, text_field, max_articles, batch_size
        )
        return _accepted(job_id, _poll_url(request, job_id))


class SentimentVsStockPriceView(APIView):
    """
    POST — async.  yfinance download + price alignment.

    Body: {daily_sentiment: [...], ticker}
    """
    def post(self, request: Request) -> Response:
        data            = request.data
        daily_sentiment = data.get("daily_sentiment")

        if not daily_sentiment or not isinstance(daily_sentiment, list):
            return _err("'daily_sentiment' is required and must be a non-empty list.")

        ticker, err = _require_str(data, "ticker", max_len=20)
        if err:
            return err

        job_id = make_job_id("sent_price", ticker=ticker, n_days=len(daily_sentiment))

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_sentiment_vs_price.delay(job_id, daily_sentiment, ticker)
        return _accepted(job_id, _poll_url(request, job_id))


# ============================================================================
#  LESSON 2 — NMF TOPIC MODELING
# ============================================================================

class NMFTopicModelingView(APIView):
    """
    POST — async for large corpora (> 50 texts); synchronous otherwise.

    Body: {texts, n_topics?, max_features?, n_top_words?, random_state?}
    """
    _SYNC_THRESHOLD = 50

    def post(self, request: Request) -> Response:
        data  = request.data
        texts = data.get("texts")

        if not texts or not isinstance(texts, list) or len(texts) < 2:
            return _err("'texts' must be a list with at least 2 strings.")

        n_topics     = int(data.get("n_topics", 5))
        max_features = int(data.get("max_features", 250))
        n_top_words  = int(data.get("n_top_words", 10))
        random_state = int(data.get("random_state", 42))

        if len(texts) <= self._SYNC_THRESHOLD:
            from ..news_data_and_sentiment_analysis_calcs import nmf_topic_modeling
            result, elapsed = _timed(
                nmf_topic_modeling,
                texts=texts, n_topics=n_topics, max_features=max_features,
                n_top_words=n_top_words, random_state=random_state,
            )
            if "error" in result:
                return _err(result["error"])
            return _ok(result, elapsed)

        job_id = make_job_id(
            "nmf_topics",
            n_texts=len(texts), n_topics=n_topics, max_features=max_features,
        )

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_nmf_topic_modeling.delay(
            job_id, texts, n_topics, max_features, n_top_words, random_state
        )
        return _accepted(job_id, _poll_url(request, job_id))


# ============================================================================
#  LESSON 3 — COMMON CRAWL
# ============================================================================

class CCNewsWARCPathsView(APIView):
    """GET — async. ?year=2024&month=9"""
    def get(self, request: Request) -> Response:
        try:
            year  = int(request.query_params.get("year",  0))
            month = int(request.query_params.get("month", 0))
        except (TypeError, ValueError):
            return _err("'year' and 'month' must be integers.")

        if not (2016 <= year <= 2030):
            return _err("'year' must be between 2016 and 2030.")
        if not (1 <= month <= 12):
            return _err("'month' must be between 1 and 12.")

        job_id = make_job_id("cc_paths", year=year, month=month)

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_cc_warc_paths.delay(job_id, year, month)
        return _accepted(job_id, _poll_url(request, job_id))


class CCWARCFileInfoView(APIView):
    """POST — synchronous HEAD request, < 3s."""
    def post(self, request: Request) -> Response:
        warc_path, err = _require_str(request.data, "warc_path", max_len=300)
        if err:
            return err
        result, elapsed = _timed(get_cc_warc_file_info, warc_path=warc_path)
        if "error" in result:
            return _err(result["error"], status.HTTP_502_BAD_GATEWAY)
        return _ok(result, elapsed)


class CCWARCProcessArticlesView(APIView):
    """
    POST — async.  Streams ~1GB WARC file.  Can take 30–180s.

    Body: {warc_path, keyword, language_filter?, record_limit?}
    """
    def post(self, request: Request) -> Response:
        data = request.data

        warc_path, err = _require_str(data, "warc_path", max_len=300)
        if err:
            return err

        keyword, err = _require_str(data, "keyword", max_len=200)
        if err:
            return err

        language_filter = bool(data.get("language_filter", True))
        record_limit    = min(int(data.get("record_limit", 5000)), 50_000)

        job_id = make_job_id(
            "cc_warc",
            warc_path=warc_path, keyword=keyword,
            language_filter=language_filter, record_limit=record_limit,
        )

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_cc_warc_process_articles.delay(
            job_id, warc_path, keyword, language_filter, record_limit
        )
        return _accepted(job_id, _poll_url(request, job_id))


# ============================================================================
#  LESSON 3 — GDELT GKG
# ============================================================================

class GDELTGKGSingleView(APIView):
    """
    POST — async.  One GDELT GKG file download + parse.

    Body: {timestamp, keyword}
    """
    def post(self, request: Request) -> Response:
        data = request.data

        timestamp, err = _require_str(data, "timestamp", max_len=14)
        if err:
            return err
        if len(timestamp) != 14 or not timestamp.isdigit():
            return _err("'timestamp' must be a 14-digit string, e.g. '20240930081500'.")

        keyword, err = _require_str(data, "keyword", max_len=100)
        if err:
            return err

        job_id = make_job_id("gdelt_single", timestamp=timestamp, keyword=keyword)

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_gdelt_gkg_single.delay(job_id, timestamp, keyword)
        return _accepted(job_id, _poll_url(request, job_id))


class GDELTToneTimeseriesView(APIView):
    """
    POST — async.  N × GDELT downloads.  Can take 60–300s.

    Body: {keyword, start_datetime, end_datetime, interval_minutes?}
    """
    def post(self, request: Request) -> Response:
        data = request.data

        keyword, err = _require_str(data, "keyword", max_len=100)
        if err:
            return err

        start, err = _require_str(data, "start_datetime", max_len=19)
        if err:
            return err

        end, err = _require_str(data, "end_datetime", max_len=19)
        if err:
            return err

        interval_minutes = int(data.get("interval_minutes", 15))

        job_id = make_job_id(
            "gdelt_timeseries",
            keyword=keyword, start=start, end=end, interval=interval_minutes,
        )

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_gdelt_tone_timeseries.delay(
            job_id, keyword, start, end, interval_minutes
        )
        return _accepted(job_id, _poll_url(request, job_id))


class GDELTIntradayAlignmentView(APIView):
    """
    POST — async.  yfinance intraday download + alignment.

    Body: {tone_timeseries, ticker, date, tz_source?, tz_target?}
    """
    def post(self, request: Request) -> Response:
        data            = request.data
        tone_timeseries = data.get("tone_timeseries")

        if not tone_timeseries or not isinstance(tone_timeseries, list):
            return _err("'tone_timeseries' is required and must be a non-empty list.")

        ticker, err = _require_str(data, "ticker", max_len=20)
        if err:
            return err

        date, err = _require_str(data, "date", max_len=10)
        if err:
            return err

        job_id = make_job_id(
            "gdelt_intraday",
            ticker=ticker, date=date, n_intervals=len(tone_timeseries),
        )

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_gdelt_intraday_alignment.delay(
            job_id, tone_timeseries, ticker, date,
            data.get("tz_source", "UTC"),
            data.get("tz_target", "America/New_York"),
        )
        return _accepted(job_id, _poll_url(request, job_id))


class GDELTCompetitiveToneView(APIView):
    """
    POST — async.

    Body: {companies: [...], timestamp}
    """
    def post(self, request: Request) -> Response:
        data = request.data

        companies, err = _require_list_of_str(data, "companies")
        if err:
            return err
        if len(companies) < 2:
            return _err("'companies' must contain at least 2 entries.")

        timestamp, err = _require_str(data, "timestamp", max_len=14)
        if err:
            return err
        if len(timestamp) != 14 or not timestamp.isdigit():
            return _err("'timestamp' must be a 14-digit string.")

        job_id = make_job_id(
            "gdelt_competitive",
            companies=sorted(companies), timestamp=timestamp,
        )

        cached = get_job_result(job_id)
        if cached["status"] == "success":
            return Response({"status": "success", "data": cached["data"]})

        task_gdelt_competitive_tone.delay(job_id, companies, timestamp)
        return _accepted(job_id, _poll_url(request, job_id))
    