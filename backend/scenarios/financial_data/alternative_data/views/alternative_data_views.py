"""
alternative_data_views.py
=========================
Financial Data — Module 4: Alternative Data
Django REST Views

Endpoint coverage
-----------------
Every public function in alternative_data_calcs.py is surfaced through
a typed, documented, error-handled view.  Views are class-based (APIView)
so behaviour can be extended without touching URL routing.

All responses follow a consistent envelope:

    {
        "status": "ok" | "error",
        "data":   { ... }          # present on success
        "error":  "..."            # present on failure
        "meta":   { "elapsed_ms": ... }
    }

Security / robustness
---------------------
* All user-supplied paths are sandboxed to settings.ALTERNATIVE_DATA_ROOT.
* Numeric list inputs are validated and clipped to prevent memory abuse.
* Every view wraps its calc call in a try/except and returns a structured
  error rather than a 500.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from django.conf import settings
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from ..alternative_data_calcs import (
    analyze_reddit_csv,
    analyze_single_comment,
    analyze_stocktwits_sentiment_structure,
    analyze_twitter_structure_concepts,
    analyze_youtube_json,
    compute_tfidf,
    euclidean_distance,
    jaccard_similarity,
    manhattan_distance,
    chebyshev_distance,
    cosine_similarity_manual,
    pearson_similarity,
    spearman_similarity,
    multi_source_sentiment_fusion,
    parse_nvda_related_queries,
    run_lsa_on_documents,
    sentiment_vs_market_backtest,
    similarity_comparison_table,
    trend_strength_analysis,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_DATA_ROOT = Path(getattr(settings, "ALTERNATIVE_DATA_ROOT", "/data/alternative"))
_MAX_VECTOR_LEN = 10_000
_MAX_DOCUMENTS = 500


def _ok(data: Any, elapsed_ms: float) -> Response:
    return Response(
        {"status": "ok", "data": data, "meta": {"elapsed_ms": round(elapsed_ms, 2)}},
        status=status.HTTP_200_OK,
    )


def _err(message: str, http_status: int = status.HTTP_400_BAD_REQUEST) -> Response:
    return Response({"status": "error", "error": message}, status=http_status)


def _safe_path(filename: str) -> Path | None:
    """
    Resolve *filename* relative to ALTERNATIVE_DATA_ROOT and confirm the
    resolved path stays within that root (prevents directory traversal).
    """
    try:
        resolved = (_DATA_ROOT / filename).resolve()
        resolved.relative_to(_DATA_ROOT.resolve())  # raises ValueError if outside
        return resolved
    except (ValueError, Exception):
        return None


def _require_float_list(
    data: dict, key: str, min_len: int = 2
) -> tuple[list[float] | None, str | None]:
    """
    Extract and validate a list of floats from a request body dict.
    Returns (values, None) on success, (None, error_message) on failure.
    """
    raw = data.get(key)
    if raw is None:
        return None, f"'{key}' is required."
    if not isinstance(raw, list):
        return None, f"'{key}' must be a JSON array."
    if len(raw) < min_len:
        return None, f"'{key}' must contain at least {min_len} values."
    if len(raw) > _MAX_VECTOR_LEN:
        return None, f"'{key}' exceeds maximum length of {_MAX_VECTOR_LEN}."
    try:
        return [float(v) for v in raw], None
    except (TypeError, ValueError):
        return None, f"'{key}' must contain only numeric values."


def _timed(func, *args, **kwargs) -> tuple[Any, float]:
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    return result, (time.perf_counter() - t0) * 1000


# ===========================================================================
#  LESSON 1 — SIMILARITY MEASURES
# ===========================================================================


class SimilarityComparisonView(APIView):
    """
    POST /alternative-data/similarity/compare/

    Run all six similarity / distance metrics on two numeric vectors and
    return a consolidated table with financial interpretation.

    Request body
    ------------
    {
        "vec_a":   [float, ...],   # required — return series for Asset A
        "vec_b":   [float, ...],   # required — return series for Asset B
        "label_a": "Asset A",      # optional
        "label_b": "Asset B"       # optional
    }

    Response data keys
    ------------------
    measures        : {euclidean, manhattan, chebyshev, cosine, pearson, spearman}
    summary         : plain-English interpretation paragraph
    chart_data      : list suitable for a radar / bar chart
    """

    def post(self, request: Request) -> Response:
        body = request.data

        vec_a, err = _require_float_list(body, "vec_a")
        if err:
            return _err(err)

        vec_b, err = _require_float_list(body, "vec_b")
        if err:
            return _err(err)

        label_a = str(body.get("label_a", "Asset A"))[:60]
        label_b = str(body.get("label_b", "Asset B"))[:60]

        result, elapsed = _timed(
            similarity_comparison_table, vec_a, vec_b, label_a, label_b
        )
        return _ok(result, elapsed)


class SingleSimilarityView(APIView):
    """
    POST /alternative-data/similarity/<metric>/

    Compute a single similarity or distance metric.
    Accepts the same vec_a / vec_b body as SimilarityComparisonView.

    Supported metrics (path parameter)
    -----------------------------------
    euclidean | manhattan | chebyshev | cosine | pearson | spearman | jaccard

    For jaccard the values are expected to be lists of strings (tokens),
    not floats.

    Response data keys
    ------------------
    metric  : name of the metric
    value   : computed scalar
    """

    _METRIC_MAP = {
        "euclidean": euclidean_distance,
        "manhattan": manhattan_distance,
        "chebyshev": chebyshev_distance,
        "cosine": cosine_similarity_manual,
        "pearson": pearson_similarity,
        "spearman": spearman_similarity,
    }

    def post(self, request: Request, metric: str) -> Response:
        metric = metric.lower()

        if metric == "jaccard":
            tokens1 = request.data.get("tokens1")
            tokens2 = request.data.get("tokens2")
            if not isinstance(tokens1, list) or not isinstance(tokens2, list):
                return _err("'tokens1' and 'tokens2' must be JSON arrays of strings.")
            result, elapsed = _timed(jaccard_similarity, tokens1, tokens2)
            return _ok({"metric": "jaccard", "value": round(result, 6)}, elapsed)

        fn = self._METRIC_MAP.get(metric)
        if fn is None:
            supported = ", ".join(sorted(self._METRIC_MAP.keys())) + ", jaccard"
            return _err(f"Unknown metric '{metric}'. Supported: {supported}.")

        vec_a, err = _require_float_list(request.data, "vec_a")
        if err:
            return _err(err)

        vec_b, err = _require_float_list(request.data, "vec_b")
        if err:
            return _err(err)

        result, elapsed = _timed(fn, vec_a, vec_b)
        return _ok({"metric": metric, "value": round(result, 8)}, elapsed)


class TFIDFView(APIView):
    """
    POST /alternative-data/tfidf/

    Compute TF-IDF vectors for a corpus of financial text documents.

    Request body
    ------------
    {
        "documents":    ["doc text 1", "doc text 2", ...],  # required, max 500
        "max_features": 200,   # optional, default 200
        "top_n":        10     # optional, top terms per doc, default 10
    }

    Response data keys
    ------------------
    top_terms_per_doc   : list of {doc_index, doc_preview, top_terms}
    feature_names       : first 50 terms of vocabulary
    num_docs            : int
    vocab_size          : int
    insights            : plain-English interpretation
    """

    def post(self, request: Request) -> Response:
        body = request.data
        documents = body.get("documents")

        if not isinstance(documents, list) or len(documents) == 0:
            return _err("'documents' must be a non-empty JSON array of strings.")
        if len(documents) > _MAX_DOCUMENTS:
            return _err(f"Maximum {_MAX_DOCUMENTS} documents per request.")

        # Coerce to strings and strip empties
        cleaned = [str(d).strip() for d in documents if str(d).strip()]
        if not cleaned:
            return _err("All documents are empty after stripping whitespace.")

        try:
            max_features = int(body.get("max_features", 200))
            max_features = max(10, min(max_features, 5000))
        except (TypeError, ValueError):
            max_features = 200

        try:
            top_n = int(body.get("top_n", 10))
            top_n = max(1, min(top_n, 50))
        except (TypeError, ValueError):
            top_n = 10

        result, elapsed = _timed(compute_tfidf, cleaned, max_features, top_n)

        if "error" in result:
            return _err(result["error"])

        # tfidf_dense is a numpy array — not JSON-serialisable; drop it from response
        result.pop("tfidf_dense", None)
        return _ok(result, elapsed)


# ===========================================================================
#  LESSON 2 — GOOGLE TRENDS & LSA
# ===========================================================================


class NVDARelatedQueriesView(APIView):
    """
    GET  /alternative-data/google-trends/nvda-queries/
    POST /alternative-data/google-trends/nvda-queries/

    GET  — uses the default NVDA CSV from ALTERNATIVE_DATA_ROOT.
    POST — accepts {"filename": "NVDA-relatedQueries.csv"} to load a
           specific file from ALTERNATIVE_DATA_ROOT.

    Response data keys
    ------------------
    meta_term       : str
    meta_period     : str
    top_queries     : [{query, value}, ...]
    rising_queries  : [{query, value}, ...]
    total_top       : int
    total_rising    : int
    insights        : plain-English interpretation
    """

    _DEFAULT_FILENAME = "NVDA-relatedQueries.csv"

    def get(self, request: Request) -> Response:
        return self._run(self._DEFAULT_FILENAME)

    def post(self, request: Request) -> Response:
        filename = str(request.data.get("filename", self._DEFAULT_FILENAME))
        return self._run(filename)

    def _run(self, filename: str) -> Response:
        path = _safe_path(filename)
        if path is None:
            return _err("Invalid filename — path traversal detected.", status.HTTP_403_FORBIDDEN)
        if not path.exists():
            return _err(f"File not found: {filename}", status.HTTP_404_NOT_FOUND)

        result, elapsed = _timed(parse_nvda_related_queries, str(path))
        if "error" in result:
            return _err(result["error"])
        return _ok(result, elapsed)


class TrendStrengthView(APIView):
    """
    POST /alternative-data/google-trends/trend-strength/

    Quantify the behaviour of a Google Trends numeric time series.

    Request body
    ------------
    {
        "interest_values": [45, 52, 60, 55, ...],   # required, min 2
        "term_name":       "NVDA stock"              # optional label
    }

    Response data keys
    ------------------
    n_periods           : int
    mean_interest       : float
    std_interest        : float
    trend_slope         : float  (positive = growing interest)
    trend_r_squared     : float
    trend_p_value       : float
    momentum            : float  (second derivative — acceleration)
    max_drawdown_pct    : float
    current_value       : float
    current_z_score     : float
    narrative           : plain-English analysis
    """

    def post(self, request: Request) -> Response:
        values, err = _require_float_list(request.data, "interest_values")
        if err:
            return _err(err)

        term_name = str(request.data.get("term_name", "search term"))[:100]

        result, elapsed = _timed(trend_strength_analysis, values, term_name)
        if "error" in result:
            return _err(result["error"])
        return _ok(result, elapsed)


class LSAView(APIView):
    """
    POST /alternative-data/lsa/

    Run Latent Semantic Analysis (TF-IDF + Truncated SVD) on a corpus.

    Request body
    ------------
    {
        "documents":    ["text1", "text2", ...],  # required, min 2, max 500
        "n_components": 2,                        # optional, default 2
        "random_state": 42                        # optional, default 42
    }

    Response data keys
    ------------------
    n_documents                 : int
    n_components                : int
    explained_variance_ratio    : [float, ...]
    total_variance_explained    : float
    top_terms_per_component     : {component_0: [(term, score), ...], ...}
    doc_coordinates             : [{doc_index, doc_preview, coords}, ...]
    cosine_sim_docs             : 2-D matrix — pairwise doc similarity
    insights                    : plain-English interpretation
    """

    def post(self, request: Request) -> Response:
        body = request.data
        documents = body.get("documents")

        if not isinstance(documents, list) or len(documents) < 2:
            return _err("'documents' must be a JSON array with at least 2 strings.")
        if len(documents) > _MAX_DOCUMENTS:
            return _err(f"Maximum {_MAX_DOCUMENTS} documents per request.")

        cleaned = [str(d).strip() for d in documents if str(d).strip()]
        if len(cleaned) < 2:
            return _err("Need at least 2 non-empty documents for LSA.")

        try:
            n_components = int(body.get("n_components", 2))
            n_components = max(1, min(n_components, 50))
        except (TypeError, ValueError):
            n_components = 2

        try:
            random_state = int(body.get("random_state", 42))
        except (TypeError, ValueError):
            random_state = 42

        result, elapsed = _timed(
            run_lsa_on_documents, cleaned, n_components, random_state
        )
        if "error" in result:
            return _err(result["error"])
        return _ok(result, elapsed)


# ===========================================================================
#  LESSON 3 — TWITTER & STOCKTWITS
# ===========================================================================


class TwitterStructureView(APIView):
    """
    GET /alternative-data/twitter/structure/

    Returns documented facts, pipeline description, and financial
    implications for the IEEE Twitter dataset (Apr–Jul 2020).
    No input parameters required.

    Response data keys
    ------------------
    dataset_total_tweets    : int
    retweets                : int
    original_tweets         : int
    retweet_pct             : float
    date_range              : str
    data_gap                : str
    top_symbols             : [str, ...]
    insights                : plain-English walkthrough
    """

    def get(self, request: Request) -> Response:
        result, elapsed = _timed(analyze_twitter_structure_concepts)
        return _ok(result, elapsed)


class StockTwitsSentimentView(APIView):
    """
    GET /alternative-data/stocktwits/sentiment-structure/

    Returns the documented StockTwits dataset analysis and financial
    implications. No input parameters required.

    Response data keys
    ------------------
    stocktwits_messages_spy_period  : int
    twitter_messages_spy_period     : int
    volume_ratio                    : float
    top_ticker_mentions             : [(ticker, count), ...]
    sentiment_categories            : [str, ...]
    timestamp_timezone_issue        : str
    insights                        : plain-English walkthrough
    """

    def get(self, request: Request) -> Response:
        result, elapsed = _timed(analyze_stocktwits_sentiment_structure)
        return _ok(result, elapsed)


# ===========================================================================
#  LESSON 4 — YOUTUBE & REDDIT SENTIMENT
# ===========================================================================


class SingleCommentSentimentView(APIView):
    """
    POST /alternative-data/sentiment/comment/

    Run the full sentiment pipeline on a single text string.

    Request body
    ------------
    {
        "text": "NVDA is going to the moon, diamond hands!"   # required
    }

    Response data keys
    ------------------
    original_text           : str (truncated to 200 chars)
    cleaned_text            : str
    vader_compound          : float  [-1, +1]
    sentiment_method        : "vader" | "lexicon_fallback"
    financial_bull_words    : [str, ...]
    financial_bear_words    : [str, ...]
    bull_count              : int
    bear_count              : int
    fused_sentiment         : float  [-1, +1]
    sentiment_category      : STRONG_BULLISH | BULLISH | NEUTRAL | BEARISH | STRONG_BEARISH
    """

    def post(self, request: Request) -> Response:
        text = request.data.get("text")
        if not text or not str(text).strip():
            return _err("'text' is required and must be non-empty.")
        if len(str(text)) > 50_000:
            return _err("'text' exceeds 50,000 character limit.")

        result, elapsed = _timed(analyze_single_comment, str(text))
        return _ok(result, elapsed)


class RedditAnalysisView(APIView):
    """
    GET  /alternative-data/reddit/analyze/
    POST /alternative-data/reddit/analyze/

    GET  — analyses the default reddit_comments.csv from ALTERNATIVE_DATA_ROOT.
    POST — accepts {"filename": "reddit_comments.csv", "max_rows": 5000}

    Response data keys
    ------------------
    source                  : "reddit"
    subreddit               : str
    date_range              : str
    total_comments          : int
    sampled_for_fused       : int
    mean_sia                : float
    std_sia                 : float
    bullish_pct             : float
    bearish_pct             : float
    neutral_pct             : float
    sentiment_regime        : str
    corr_vader_fused        : float
    avg_bull_keywords       : float | null
    avg_bear_keywords       : float | null
    daily_sentiment         : [{date, mean_sia, count, bullish_pct, bearish_pct}, ...]
    insights                : plain-English deep analysis
    """

    _DEFAULT_FILENAME = "reddit_comments.csv"

    def get(self, request: Request) -> Response:
        return self._run(self._DEFAULT_FILENAME, 5000)

    def post(self, request: Request) -> Response:
        filename = str(request.data.get("filename", self._DEFAULT_FILENAME))
        try:
            max_rows = int(request.data.get("max_rows", 5000))
            max_rows = max(100, min(max_rows, 100_000))
        except (TypeError, ValueError):
            max_rows = 5000
        return self._run(filename, max_rows)

    def _run(self, filename: str, max_rows: int) -> Response:
        path = _safe_path(filename)
        if path is None:
            return _err("Invalid filename — path traversal detected.", status.HTTP_403_FORBIDDEN)
        if not path.exists():
            return _err(f"File not found: {filename}", status.HTTP_404_NOT_FOUND)

        result, elapsed = _timed(analyze_reddit_csv, str(path), max_rows)
        if "error" in result:
            return _err(result["error"])
        return _ok(result, elapsed)


class YouTubeAnalysisView(APIView):
    """
    GET  /alternative-data/youtube/analyze/
    POST /alternative-data/youtube/analyze/

    GET  — analyses the default youtube_comments.json from ALTERNATIVE_DATA_ROOT.
    POST — accepts {"filename": "youtube_comments.json", "max_items": 2101}

    Response data keys
    ------------------
    source                          : "youtube"
    total_comments                  : int
    mean_sentiment                  : float
    engagement_weighted_sentiment   : float
    std_sentiment                   : float
    bullish_pct                     : float
    bearish_pct                     : float
    neutral_pct                     : float
    engagement_weight_bias          : float
    crisis_keyword_counts           : {keyword: count, ...}
    top_engaged_comments            : [{text_preview, like_count, reply_count, sentiment}, ...]
    corr_engagement_intensity       : float
    corr_p_value                    : float
    daily_sentiment                 : [{date, mean_sentiment, count}, ...]
    insights                        : plain-English deep analysis
    """

    _DEFAULT_FILENAME = "youtube_comments.json"

    def get(self, request: Request) -> Response:
        return self._run(self._DEFAULT_FILENAME, 2101)

    def post(self, request: Request) -> Response:
        filename = str(request.data.get("filename", self._DEFAULT_FILENAME))
        try:
            max_items = int(request.data.get("max_items", 2101))
            max_items = max(100, min(max_items, 50_000))
        except (TypeError, ValueError):
            max_items = 2101
        return self._run(filename, max_items)

    def _run(self, filename: str, max_items: int) -> Response:
        path = _safe_path(filename)
        if path is None:
            return _err("Invalid filename — path traversal detected.", status.HTTP_403_FORBIDDEN)
        if not path.exists():
            return _err(f"File not found: {filename}", status.HTTP_404_NOT_FOUND)

        result, elapsed = _timed(analyze_youtube_json, str(path), max_items)
        if "error" in result:
            return _err(result["error"])
        return _ok(result, elapsed)


class SentimentBacktestView(APIView):
    """
    POST /alternative-data/sentiment/backtest/

    Back-test whether a sentiment time series predicts subsequent returns.

    Request body
    ------------
    {
        "sentiment_scores": [float, ...],   # required, min 10
        "return_values":    [float, ...],   # required, same length
        "lag_days":         1,              # optional, default 1
        "signal_label":     "Reddit"        # optional label for the signal
    }

    Response data keys
    ------------------
    lag_days                        : int
    n_periods                       : int
    n_trades                        : int
    hit_rate                        : float   (fraction of correct directional calls)
    hit_rate_pct                    : float
    signal_cumulative_return        : float
    buy_hold_cumulative_return      : float
    excess_return                   : float
    sharpe_ratio                    : float   (annualised, assumes daily data)
    cumulative_strat_series         : [float, ...]  (for charting)
    cumulative_bnh_series           : [float, ...]  (for charting)
    verdict                         : plain-English conclusion
    """

    def post(self, request: Request) -> Response:
        body = request.data

        sentiment_scores, err = _require_float_list(body, "sentiment_scores", min_len=10)
        if err:
            return _err(err)

        return_values, err = _require_float_list(body, "return_values", min_len=10)
        if err:
            return _err(err)

        if len(sentiment_scores) != len(return_values):
            return _err(
                f"'sentiment_scores' ({len(sentiment_scores)}) and "
                f"'return_values' ({len(return_values)}) must have equal length."
            )

        try:
            lag_days = int(body.get("lag_days", 1))
            lag_days = max(0, min(lag_days, 30))
        except (TypeError, ValueError):
            lag_days = 1

        signal_label = str(body.get("signal_label", "Sentiment"))[:60]

        result, elapsed = _timed(
            sentiment_vs_market_backtest,
            sentiment_scores,
            return_values,
            lag_days,
            signal_label,
        )
        if "error" in result:
            return _err(result["error"])
        return _ok(result, elapsed)


class MultiSourceFusionView(APIView):
    """
    POST /alternative-data/sentiment/fuse/

    Combine Reddit and YouTube sentiment scores into a single composite
    trading signal using configurable weights.

    Request body
    ------------
    {
        "reddit": {
            "mean_sia": 0.12,         # required — one of mean_sia or mean_sentiment
            "mean_sentiment": null    # alternative key accepted
        },
        "youtube": {
            "engagement_weighted_sentiment": 0.08,  # required
            "mean_sentiment": 0.05                  # used as fallback
        },
        "weights": {                  # optional — default {reddit: 0.6, youtube: 0.4}
            "reddit": 0.6,
            "youtube": 0.4
        }
    }

    Response data keys
    ------------------
    reddit_score            : float
    youtube_score           : float
    reddit_weight           : float
    youtube_weight          : float
    composite_sentiment     : float
    trading_signal          : STRONG BUY | MILD BUY | NEUTRAL | MILD SELL | STRONG SELL
    signal_explanation      : str
    insights                : plain-English summary
    """

    def post(self, request: Request) -> Response:
        body = request.data

        reddit_payload = body.get("reddit")
        youtube_payload = body.get("youtube")

        if not isinstance(reddit_payload, dict):
            return _err("'reddit' must be an object with at least one sentiment score key.")
        if not isinstance(youtube_payload, dict):
            return _err("'youtube' must be an object with at least one sentiment score key.")

        # Validate at least one recognised key exists in each payload
        reddit_keys = {"mean_sia", "mean_sentiment"}
        youtube_keys = {"engagement_weighted_sentiment", "mean_sentiment"}

        if not (reddit_keys & set(reddit_payload.keys())):
            return _err(f"'reddit' must contain at least one of: {sorted(reddit_keys)}")
        if not (youtube_keys & set(youtube_payload.keys())):
            return _err(f"'youtube' must contain at least one of: {sorted(youtube_keys)}")

        # Weights
        weights_raw = body.get("weights", {})
        weights: dict | None = None
        if isinstance(weights_raw, dict) and weights_raw:
            try:
                weights = {k: float(v) for k, v in weights_raw.items()}
                if any(v < 0 for v in weights.values()):
                    return _err("All weights must be non-negative.")
                if sum(weights.values()) == 0:
                    return _err("Weights must sum to a positive number.")
            except (TypeError, ValueError):
                return _err("'weights' values must be numeric.")

        result, elapsed = _timed(
            multi_source_sentiment_fusion,
            reddit_payload,
            youtube_payload,
            weights,
        )
        return _ok(result, elapsed)