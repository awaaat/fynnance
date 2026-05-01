"""
alternative_data_calcs.py
=========================
Financial Data — Module 4: Alternative Data
WorldQuant University  |  Real-World Application Engine

Lessons covered
---------------
L1 – Similarity Measures & TF-IDF
L2 – Google Trends / Search Engine Data & Latent Semantic Analysis
L3 – Twitter & StockTwits Alternative Data
L4 – YouTube & Reddit Social Media Sentiment

Design principles
-----------------
* Works with the actual uploaded files: NVDA-relatedQueries.csv,
  youtube_comments.json, and reddit_comments.csv.
* Self-contained: the sentiment lexicon is embedded — no NLTK download
  required at runtime (VADER is attempted but gracefully falls back).
* Every function returns a rich dict that Django views can use directly:
  numeric results, human-readable plain-English insights, and chart data.
* All financial implications are written for a lay audience: a smart
  person who has never traded a stock should walk away understanding
  *why* the number matters.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Try to load VADER; fall back to our own lexicon if NLTK data is absent
# ---------------------------------------------------------------------------
_VADER_AVAILABLE = False
try:
    from nltk.sentiment import SentimentIntensityAnalyzer
    from nltk.tokenize import word_tokenize

    _sia = SentimentIntensityAnalyzer()
    _VADER_AVAILABLE = True
except Exception:
    pass


# ---------------------------------------------------------------------------
# EMBEDDED FINANCIAL SENTIMENT LEXICON
# (covers the vocabulary actually used in the L4 notebook & uploaded data)
# ---------------------------------------------------------------------------

# Valence scores in [-1, +1] for financial/social media text
LEXICON: Dict[str, float] = {
    # Strongly bullish
    "moon": 0.9, "rocket": 0.85, "surge": 0.8, "soar": 0.8,
    "rally": 0.75, "breakout": 0.75, "bullish": 0.85, "bull": 0.7,
    "buy": 0.6, "long": 0.5, "hodl": 0.65, "diamond": 0.6,
    "lambo": 0.7, "gain": 0.65, "profit": 0.7, "boom": 0.75,
    "beat": 0.6, "outperform": 0.7, "opportunity": 0.55,
    "uptrend": 0.7, "record": 0.5, "optimistic": 0.65, "great": 0.6,
    "amazing": 0.7, "excellent": 0.7, "strong": 0.55, "bounce": 0.55,
    "accumulate": 0.5, "oversold": 0.45, "growth": 0.5, "recovery": 0.6,
    "stimulus": 0.4, "innovative": 0.5, "positive": 0.6,
    # Mildly bullish
    "up": 0.3, "rise": 0.35, "increased": 0.3, "higher": 0.3,
    "better": 0.3, "good": 0.35,
    # Neutral/context-dependent
    "hold": 0.0, "neutral": 0.0, "flat": 0.0, "stable": 0.1,
    # Mildly bearish
    "down": -0.3, "lower": -0.3, "fell": -0.35, "drop": -0.35,
    "decline": -0.4, "decrease": -0.3, "weak": -0.35,
    # Strongly bearish
    "crash": -0.9, "dump": -0.85, "tank": -0.8, "collapse": -0.85,
    "bearish": -0.85, "bear": -0.7, "sell": -0.55, "short": -0.5,
    "loss": -0.65, "rekt": -0.85, "fud": -0.7, "correction": -0.5,
    "recession": -0.75, "crisis": -0.8, "inflation": -0.5,
    "unemployment": -0.65, "bankruptcy": -0.95, "miss": -0.5,
    "underperform": -0.65, "risk": -0.35, "downtrend": -0.65,
    "fear": -0.6, "anxiety": -0.55, "panic": -0.75, "warning": -0.5,
    "overvalued": -0.45, "overbought": -0.4, "bubble": -0.6,
    "fraud": -0.9, "manipulation": -0.7, "failure": -0.75,
    "bad": -0.55, "terrible": -0.75, "awful": -0.75, "horrible": -0.8,
    # Intensifiers (modify adjacent word's score)
    "very": 1.3, "extremely": 1.5, "slightly": 0.7, "somewhat": 0.8,
    "not": -1.0, "never": -1.0,
}

BULL_WORDS = {
    "bull", "bullish", "moon", "lambo", "hodl", "buy", "long",
    "uptrend", "breakout", "rally", "surge", "gain", "profit",
    "boom", "beat", "outperform", "optimistic", "growth", "recovery",
    "stimulus", "opportunity", "amazing", "excellent", "strong",
    "bounce", "accumulate", "oversold", "diamond",
}

BEAR_WORDS = {
    "bear", "bearish", "crash", "dip", "sell", "short", "downtrend",
    "correction", "dump", "fud", "tank", "loss", "rekt", "collapse",
    "recession", "crisis", "inflation", "unemployment", "bankruptcy",
    "fear", "panic", "fraud", "manipulation", "bubble", "overvalued",
}


# ===========================================================================
#  LESSON 1  –  SIMILARITY MEASURES
# ===========================================================================

def euclidean_distance(vec1: list, vec2: list) -> float:
    """
    Straight-line distance between two vectors in N-dimensional space.

    Formula: √Σ(x_i − y_i)²

    Financial meaning
    -----------------
    Think of two stocks' daily return profiles as points in space.
    A small Euclidean distance means the stocks moved by very similar
    *amounts* on each day — they're almost twins in return space.
    Portfolio managers use this to find substitutes for positions they
    want to replace or to identify correlated risk exposures.

    A value near 0 → near-identical behaviour.
    A large value → very different return patterns.
    """
    a, b = np.array(vec1, dtype=float), np.array(vec2, dtype=float)
    return float(np.sqrt(np.sum((a - b) ** 2)))


def manhattan_distance(vec1: list, vec2: list) -> float:
    """
    City-block distance: sum of absolute differences on each axis.

    Formula: Σ|x_i − y_i|

    Financial meaning
    -----------------
    Unlike Euclidean, Manhattan adds up the *total mismatch* across all
    days. One day with a 5 % gap contributes just as much as five days
    with a 1 % gap.  Risk managers prefer this when they care about
    *consistent* tracking error, not just whether there was one big
    outlier. In recommender systems for stocks, Manhattan helps find
    investments whose day-by-day trajectory most closely shadows a
    reference portfolio.
    """
    a, b = np.array(vec1, dtype=float), np.array(vec2, dtype=float)
    return float(np.sum(np.abs(a - b)))


def chebyshev_distance(vec1: list, vec2: list) -> float:
    """
    Maximum absolute difference across any single dimension.

    Formula: max(|x_i − y_i|)

    Financial meaning
    -----------------
    This is the 'worst day' metric.  Two assets might track each other
    well on 29 out of 30 days, but if they diverged by 8 % on one day,
    the Chebyshev distance flags that.  Useful for stress-testing: if
    two portfolios have a high Chebyshev distance, they diverged sharply
    at some point, which matters for tail-risk budgeting.
    """
    a, b = np.array(vec1, dtype=float), np.array(vec2, dtype=float)
    return float(np.max(np.abs(a - b)))


def cosine_similarity_manual(vec1: list, vec2: list) -> float:
    """
    Angle-based similarity: focuses on *direction*, not magnitude.

    Formula: (A · B) / (‖A‖ · ‖B‖)    Range: −1 to +1

    Financial meaning
    -----------------
    Two stocks can have very different volatilities (magnitudes) but
    still move in the same direction on most days. Cosine similarity
    captures that directional agreement regardless of size.

    Score = 1.0  → always move together in the same direction.
    Score = 0.0  → no directional relationship whatsoever.
    Score = −1.0 → they always move in opposite directions (perfect hedge).

    This is why cosine similarity is so widely used in pairs-trading
    research: you find a stock whose *direction* mirrors your target
    (high cosine ≈ 0.9+) and exploit temporary divergences in magnitude.
    """
    a, b = np.array(vec1, dtype=float), np.array(vec2, dtype=float)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def jaccard_similarity(tokens1: list, tokens2: list) -> float:
    """
    Set-overlap similarity: |A ∩ B| / |A ∪ B|    Range: 0 to 1

    Financial meaning
    -----------------
    Originally designed to compare sets of words, Jaccard answers:
    'What fraction of all vocabulary between these two texts is shared?'
    In finance, uses include:

    1. Document similarity: Are two news articles discussing the same
       company event, or just tangentially related? Two articles with
       Jaccard > 0.3 likely cover the same story — don't double-count
       the signal.
    2. Portfolio overlap: Replace each document with a list of stock
       tickers held in a portfolio. Jaccard = 0.5 means half the
       combined holdings are shared — that's significant concentration
       risk if the two funds are supposed to be independent.
    3. Keyword monitoring: An alert system for a specific company tracks
       how much each incoming news headline overlaps with the target
       keyword set. Low Jaccard → irrelevant article, skip it.
    """
    s1, s2 = set(tokens1), set(tokens2)
    intersection = len(s1 & s2)
    union = len(s1 | s2)
    return intersection / union if union > 0 else 0.0


def pearson_similarity(vec1: list, vec2: list) -> float:
    """
    Linear correlation between two numeric series.

    Range: −1 to +1

    Financial meaning
    -----------------
    Pearson correlation is the bedrock of Modern Portfolio Theory.
    When two assets have a Pearson correlation of +1, they rise and fall
    in perfect lockstep — holding both provides zero diversification.
    When the correlation is −1, one is a perfect hedge for the other.
    The efficient frontier (Markowitz) is built entirely on these
    pairwise correlations.

    Unlike cosine similarity, Pearson *mean-centres* the data first, so
    it measures whether the *deviations from average* move together,
    not the raw values. This is exactly what we want for returns.

    Practical rule of thumb:
    |r| > 0.7 → strong relationship, not much diversification
    |r| 0.4–0.7 → moderate relationship
    |r| < 0.4 → low relationship, good diversification
    """
    a, b = np.array(vec1, dtype=float), np.array(vec2, dtype=float)
    if len(a) < 2:
        return 0.0
    r = np.corrcoef(a, b)[0, 1]
    return 0.0 if np.isnan(r) else float(r)


def spearman_similarity(vec1: list, vec2: list) -> float:
    """
    Rank-based correlation: measures monotonic (not just linear) relationship.

    Range: −1 to +1

    Financial meaning
    -----------------
    Pearson assumes the relationship between two assets is linear.
    Spearman only requires that as one asset ranks higher on a given day,
    the other tends to rank higher too — even if the exact relationship is
    curved.

    This matters in financial markets because returns are not normally
    distributed: fat tails, skew, and regime changes all violate
    Pearson's assumptions. Spearman is more robust in these conditions.
    Factor investors use Spearman to rank stocks on characteristics
    (momentum, value, quality) and check if these ranks predict future
    return ranks — a fundamentally non-parametric test.
    """
    a, b = np.array(vec1, dtype=float), np.array(vec2, dtype=float)
    if len(a) < 2:
        return 0.0
    r, _ = stats.spearmanr(a, b)
    return 0.0 if np.isnan(r) else float(r)


def similarity_comparison_table(vec_a: list, vec_b: list,
                                 label_a: str = "Asset A",
                                 label_b: str = "Asset B") -> Dict:
    """
    Run all similarity measures on two return vectors and produce a
    consolidated comparison with financial interpretation.

    Returns a dict with:
    - measures: {name: value} for all six measures
    - summary: plain-English paragraph about what the numbers mean together
    - chart_data: list of {measure, value} for a radar/bar chart
    """
    a, b = np.array(vec_a, dtype=float), np.array(vec_b, dtype=float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]

    eu = euclidean_distance(a, b)
    ma = manhattan_distance(a, b)
    ch = chebyshev_distance(a, b)
    co = cosine_similarity_manual(a, b)
    pe = pearson_similarity(a, b)
    sp = spearman_similarity(a, b)

    # Directional agreement
    if co > 0.8 and pe > 0.7:
        direction_msg = (
            f"{label_a} and {label_b} are highly aligned: they tend to move "
            f"in the same direction with consistent magnitude. Holding both "
            f"provides limited diversification — they are near-substitutes."
        )
    elif co > 0.5 or pe > 0.5:
        direction_msg = (
            f"{label_a} and {label_b} show moderate correlation. There is some "
            f"diversification benefit, but a common market factor is driving both."
        )
    elif co < 0 or pe < -0.3:
        direction_msg = (
            f"{label_a} and {label_b} tend to move in opposite directions. "
            f"One can partially hedge the other — a natural pairs-trading candidate."
        )
    else:
        direction_msg = (
            f"{label_a} and {label_b} show low linear correlation. "
            f"They are driven by different factors, so holding both meaningfully "
            f"reduces portfolio-level volatility."
        )

    worst_day_pct = ch * 100
    total_drift_pct = ma * 100

    summary = (
        f"Over {n} periods, {label_a} and {label_b} showed a Pearson correlation "
        f"of {pe:.3f} and a cosine similarity of {co:.3f}. {direction_msg} "
        f"The largest single-period divergence between them was {worst_day_pct:.2f} pp "
        f"(Chebyshev), and the cumulative return divergence was {total_drift_pct:.2f} pp "
        f"(Manhattan). "
        f"Spearman rank correlation of {sp:.3f} confirms that the ranking of their "
        f"performance days is {'strongly similar' if sp > 0.6 else 'weakly related'}, "
        f"which is important because rank-based measures are robust to the fat tails "
        f"common in financial return distributions."
    )

    return dict(
        measures=dict(
            euclidean=round(eu, 6),
            manhattan=round(ma, 6),
            chebyshev=round(ch, 6),
            cosine=round(co, 6),
            pearson=round(pe, 6),
            spearman=round(sp, 6),
        ),
        summary=summary,
        chart_data=[
            {"measure": "Cosine Similarity", "value": round(co, 4), "type": "similarity"},
            {"measure": "Pearson r", "value": round(pe, 4), "type": "similarity"},
            {"measure": "Spearman r", "value": round(sp, 4), "type": "similarity"},
            {"measure": "Euclidean Distance", "value": round(eu, 6), "type": "distance"},
            {"measure": "Manhattan Distance", "value": round(ma, 6), "type": "distance"},
            {"measure": "Chebyshev Distance", "value": round(ch, 6), "type": "distance"},
        ],
    )


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------

def compute_tfidf(documents: List[str],
                  max_features: int = 200,
                  top_n: int = 10) -> Dict:
    """
    Build TF-IDF vectors from a corpus of financial text.

    What TF-IDF actually does
    -------------------------
    TF (Term Frequency): How often does a word appear in *this* document?
    Frequent words are likely important to the document's topic.

    IDF (Inverse Document Frequency): How rare is this word across *all*
    documents? Common words like 'the' or 'and' appear everywhere so
    they have near-zero IDF and are effectively ignored. Rare, meaningful
    words like 'EBITDA' or 'quantitative easing' get high IDF.

    TF-IDF = TF × IDF — a word scores high only if it is both frequent
    in this document AND rare across the corpus. That combination reliably
    identifies the *distinctive* vocabulary of each document.

    Financial applications
    ----------------------
    1. Earnings call transcript analysis: identify the key themes a CEO
       emphasised that analysts haven't priced in yet.
    2. News-based trading signals: which words appear repeatedly in
       articles before a stock moves up? Train a model on TF-IDF vectors
       to predict direction.
    3. Risk monitoring: track IDF of words like 'lawsuit', 'recall',
       'investigation' across company filings. A sudden spike means the
       corpus has caught something unusual.

    Returns
    -------
    dict with:
      - top_terms_per_doc : list of dicts, one per document
      - feature_names     : full vocabulary
      - tfidf_dense       : numpy array (docs × features)
      - doc_labels        : short label for each document
      - insights          : plain-English observations
    """
    if not documents:
        return {"error": "No documents provided"}

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        min_df=1,
        max_df=0.95,
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    )

    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError as e:
        return {"error": str(e)}

    feature_names = vectorizer.get_feature_names_out().tolist()
    dense = matrix.toarray()

    top_terms_per_doc = []
    for i, doc in enumerate(documents):
        row = dense[i]
        indices = np.argsort(row)[-top_n:][::-1]
        terms = [(feature_names[j], round(float(row[j]), 4))
                 for j in indices if row[j] > 0]
        top_terms_per_doc.append(
            {"doc_index": i,
             "doc_preview": doc[:80] + ("…" if len(doc) > 80 else ""),
             "top_terms": terms}
        )

    # Identify the single most distinctive term for each document
    insights_parts = []
    for rec in top_terms_per_doc:
        if rec["top_terms"]:
            term, score = rec["top_terms"][0]
            insights_parts.append(
                f"Document {rec['doc_index'] + 1}'s most distinctive term is "
                f"'{term}' (TF-IDF = {score:.4f}), suggesting it specifically "
                f"discusses that concept."
            )

    insights = (
        "TF-IDF analysis reveals the vocabulary that makes each document unique "
        "within this corpus. " + " ".join(insights_parts[:5]) + " "
        "In a financial context, these high-scoring terms are the exact signals "
        "an NLP trading model would assign the most predictive weight to."
    )

    return dict(
        top_terms_per_doc=top_terms_per_doc,
        feature_names=feature_names[:50],
        tfidf_dense=dense,
        num_docs=len(documents),
        vocab_size=len(feature_names),
        insights=insights,
    )


# ===========================================================================
#  LESSON 2  –  GOOGLE TRENDS & LSA
# ===========================================================================

def parse_nvda_related_queries(csv_path: str) -> Dict:
    """
    Parse the actual NVDA-relatedQueries.csv from Google Trends export.

    The file structure is:
      - Row 0: Category header
      - Row 1: Search term + date range
      - Row 2: 'TOP'
      - Rows 3–N: top queries with scores
      - Row N+1: 'RISING'
      - Rows N+2–end: rising queries with scores (may include breakout %)

    Financial meaning
    -----------------
    Google Trends 'Top' queries reveal the *established* vocabulary that
    investors use when researching NVDA. This is baseline demand.
    'Rising' queries show what concepts are *accelerating in interest*
    — these are early-warning signals of new narratives forming around
    the stock. A sudden rise in 'nvda earnings' before a reporting date,
    or 'nvda split' before a corporate action, can precede price moves.

    The academic literature (Preis et al., 2013; Challet & Bel, 2014)
    has shown statistically significant relationships between Google
    search volume and subsequent stock market moves. The mechanism is
    attention: investors who search for a stock are likely to trade it.
    """
    try:
        df = pd.read_csv(csv_path, header=None, delimiter="\t")
    except Exception as e:
        return {"error": str(e)}

    rows = df.iloc[:, 0].tolist()

    # Find section boundaries
    top_idx = next((i for i, r in enumerate(rows) if str(r).strip() == "TOP"), None)
    rising_idx = next((i for i, r in enumerate(rows) if str(r).strip() == "RISING"), None)

    # Parse metadata
    meta_term, meta_period = None, None
    for r in rows[:3]:
        r_str = str(r)
        if "NVDA" in r_str or "nvda" in r_str.lower():
            meta_term = "NVDA"
            m = re.search(r"\((.+?)\)", r_str)
            if m:
                meta_period = m.group(1)

    def _parse_section(start_idx, end_idx):
        results = []
        for i in range(start_idx + 1, end_idx if end_idx else len(rows)):
            raw = str(rows[i]).strip()
            if not raw or raw in ("TOP", "RISING"):
                continue
            # Split on last comma to handle queries that contain commas
            parts = raw.rsplit(",", 1)
            if len(parts) == 2:
                query = parts[0].strip().strip('"')
                val_str = parts[1].strip().strip('"').replace("+", "").replace("%", "")
                try:
                    value = int(val_str.replace(",", "")) if val_str.lstrip("-").isdigit() else val_str
                except ValueError:
                    value = val_str
                results.append({"query": query, "value": value})
        return results

    top_queries = _parse_section(top_idx, rising_idx) if top_idx is not None else []
    rising_queries = _parse_section(rising_idx, None) if rising_idx is not None else []

    # Financial interpretation of the top query
    top_query_insight = ""
    if top_queries:
        tq = top_queries[0]
        top_query_insight = (
            f"The top related query is '{tq['query']}' with a relative score of {tq['value']}. "
            f"This means it was searched more than any other term in combination with NVDA during "
            f"the observed period. This tells us the primary lens through which retail investors "
            f"approached NVDA: price discovery, not fundamentals."
        )

    rising_insight = ""
    if rising_queries:
        breakout_queries = [q for q in rising_queries
                            if str(q["value"]).upper() == "BREAKOUT" or
                            (isinstance(q["value"], int) and q["value"] > 1000)]
        if breakout_queries:
            bq = breakout_queries[0]
            rising_insight = (
                f"The query '{bq['query']}' showed breakout or extreme growth in searches. "
                f"Breakout means this term went from near-zero to extremely high search volume — "
                f"a strong signal that a new narrative or event was capturing investor attention. "
                f"In practice, a hedge fund's alternative data desk would flag this immediately "
                f"as a potential catalyst that hasn't yet been priced into the stock."
            )

    full_insight = (
        f"NVDA Google Trends Related Queries ({meta_period or 'observed period'}). "
        + top_query_insight + " "
        + rising_insight + " "
        "Together, top and rising queries create a two-dimensional picture: top queries show "
        "the established investor narrative (price-focused), while rising queries reveal where "
        "new attention is forming. A pattern where earnings-related terms are rising just before "
        "reporting season is a consistent, documented signal in the academic literature — investors "
        "who searched for earnings information traded more actively and moved prices."
    )

    return dict(
        meta_term=meta_term,
        meta_period=meta_period,
        top_queries=top_queries[:15],
        rising_queries=rising_queries[:15],
        total_top=len(top_queries),
        total_rising=len(rising_queries),
        insights=full_insight,
    )


def trend_strength_analysis(interest_values: list, term_name: str = "search term") -> Dict:
    """
    Quantify the behaviour of a Google Trends time series.

    Metrics computed
    ----------------
    trend_slope   : From linear regression. Positive = growing interest.
    momentum      : Second derivative (acceleration). Positive = interest
                    is growing *faster* over time. Extremely powerful signal.
    volatility    : Std dev of interest. High volatility = interest is
                    spiky and event-driven rather than steady baseline demand.
    current_z     : Z-score of the last data point. Tells us whether right
                    now is unusually high or low interest relative to history.
    max_drawdown  : Biggest peak-to-trough decline. Markets can recover from
                    a high-interest peak much faster than a hype cycle in prices.

    Financial meaning
    -----------------
    A positive trend_slope + positive momentum = interest is compounding.
    In the academic literature, this pattern has been associated with
    strong subsequent 4-week stock returns for the corresponding asset
    (Preis et al., 2013).

    A high volatility + near-zero trend_slope = interest is spiky with
    no sustained underlying demand. Often noise rather than signal.

    A high current_z (>2.0) means right now is an unusually high-search
    moment. This can indicate a news catalyst — investors should check
    recent headlines immediately.
    """
    vals = np.array(interest_values, dtype=float)
    n = len(vals)
    if n < 2:
        return {"error": "Need at least 2 data points"}

    x = np.arange(n, dtype=float)
    slope, intercept, r_value, p_value, _ = stats.linregress(x, vals)

    if n >= 3:
        d1 = np.diff(vals)
        momentum = float(np.mean(np.diff(d1))) if len(d1) > 1 else 0.0
    else:
        momentum = 0.0

    cummax = np.maximum.accumulate(vals)
    drawdown = (vals - cummax) / (cummax + 1e-10)
    max_drawdown = float(np.min(drawdown))

    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals))
    current_z = (float(vals[-1]) - mean_v) / (std_v + 1e-10)

    # Narrative
    if slope > 0.5 and momentum > 0:
        narrative = (
            f"Search interest in {term_name} is in an accelerating uptrend. "
            f"This is the most actionable pattern: not only is interest growing, "
            f"it's growing faster. Academic research consistently links this to "
            f"above-average subsequent price performance."
        )
    elif slope > 0 and momentum <= 0:
        narrative = (
            f"Search interest in {term_name} is growing but decelerating. "
            f"The trend is intact but losing steam. This could be an inflection "
            f"point — the rally in retail attention may be nearing its peak."
        )
    elif slope < -0.3:
        narrative = (
            f"Search interest in {term_name} is declining. "
            f"Falling investor attention is often a leading indicator of "
            f"reduced trading volume and, for momentum stocks, lower price pressure."
        )
    else:
        narrative = (
            f"Search interest in {term_name} is flat with no strong directional trend. "
            f"The asset is not drawing unusual attention, which may mean "
            f"the market is in a 'waiting' phase — watch for a catalyst."
        )

    if current_z > 2.0:
        narrative += (
            f" Right now, interest is unusually high (z-score = {current_z:.2f}), "
            f"suggesting a very recent news event or catalyst. This is the window "
            f"where alternative data has the most alpha potential."
        )

    return dict(
        n_periods=n,
        mean_interest=round(mean_v, 2),
        std_interest=round(std_v, 2),
        trend_slope=round(float(slope), 4),
        trend_r_squared=round(float(r_value ** 2), 4),
        trend_p_value=round(float(p_value), 4),
        momentum=round(momentum, 4),
        max_drawdown_pct=round(max_drawdown * 100, 2),
        current_value=round(float(vals[-1]), 2),
        current_z_score=round(current_z, 3),
        narrative=narrative,
    )


def run_lsa_on_documents(documents: List[str],
                          n_components: int = 2,
                          random_state: int = 42) -> Dict:
    """
    Latent Semantic Analysis using TF-IDF + Truncated SVD.

    What LSA does
    -------------
    Step 1: Build a term-document matrix with TF-IDF weighting.
            Each row is a document, each column is a word, each cell
            holds the TF-IDF importance of that word for that document.

    Step 2: Apply Truncated SVD (Singular Value Decomposition) to
            compress this large sparse matrix into a much smaller
            'concept space' of n_components dimensions.
            The SVD finds the directions of maximum variance — the
            underlying themes that explain most of the variation.

    Step 3: Terms and documents are now represented by coordinates in
            this concept space. Terms near each other share latent topics.

    Why this matters for finance
    ----------------------------
    LSA goes beyond keyword matching. Two articles might never share a
    word but discuss the same underlying theme (e.g., 'QE' vs
    'quantitative easing' vs 'Fed balance sheet expansion').
    LSA's concept space captures these semantic relationships.

    In practice, quantitative funds use LSA (or its descendants like
    LDA and doc2vec) to cluster earnings transcripts by management tone,
    identify sectors based on language similarity in filings, or detect
    whether a new document belongs to a known risk category.

    The n_components parameter controls the trade-off:
    - Too few → concepts are too broad, miss important nuance
    - Too many → concepts become document-specific, not generalizable
    - Rule of thumb: start with 2–5, increase until new components
      stop adding interpretable meaning

    Returns
    -------
    dict with:
      - term_coordinates : {term: [coord_0, coord_1, ...]}
      - doc_coordinates  : {doc_index: [coord_0, coord_1, ...]}
      - explained_variance_ratio : how much variance each concept explains
      - top_terms_per_component : top 5 terms defining each latent topic
      - cosine_sim_docs : pairwise cosine similarity matrix between docs
      - insights : plain-English summary
    """
    if not documents:
        return {"error": "No documents provided"}

    # Preprocessing
    def _preprocess(text):
        text = re.sub(r"[^\w\s]", " ", text.lower())
        return text

    cleaned = [_preprocess(d) for d in documents]

    vec = TfidfVectorizer(stop_words="english", min_df=1, max_df=0.99,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    try:
        tdm = vec.fit_transform(cleaned)
    except ValueError as e:
        return {"error": str(e)}

    features = vec.get_feature_names_out()

    # LSA via TruncatedSVD
    n_comp = min(n_components, min(tdm.shape) - 1)
    if n_comp < 1:
        return {"error": "Not enough vocabulary for LSA"}

    lsa = TruncatedSVD(n_components=n_comp, random_state=random_state)
    doc_coords = lsa.fit_transform(tdm)
    term_coords = lsa.components_.T  # shape: (n_terms, n_components)

    explained = lsa.explained_variance_ratio_.tolist()

    # Top terms per component
    top_terms = {}
    for c in range(n_comp):
        component = lsa.components_[c]
        top_idx = np.argsort(np.abs(component))[-8:][::-1]
        top_terms[f"component_{c}"] = [
            (features[i], round(float(component[i]), 4)) for i in top_idx
        ]

    # Cosine similarity between documents
    doc_sim = sk_cosine_similarity(doc_coords).tolist()

    # Find most similar doc pair
    n_docs = len(documents)
    best_pair = (0, 1)
    best_sim = -1
    for i in range(n_docs):
        for j in range(i + 1, n_docs):
            if doc_sim[i][j] > best_sim:
                best_sim = doc_sim[i][j]
                best_pair = (i, j)

    insight = (
        f"LSA with {n_comp} components explains {sum(explained) * 100:.1f}% of the "
        f"variance in the corpus. "
        f"The most semantically similar documents are #{best_pair[0] + 1} and "
        f"#{best_pair[1] + 1} (cosine similarity = {best_sim:.3f}). "
        f"In a real investment workflow, documents this similar would be treated "
        f"as covering the same market event — an algorithm ingesting them would "
        f"deduplicate the signal rather than double-counting it, preventing "
        f"spurious position sizing. "
        f"Component 0 (the strongest concept, explaining "
        f"{explained[0] * 100:.1f}% of variance) is driven by the terms: "
        + ", ".join(t for t, _ in top_terms.get("component_0", [])[:4]) + "."
    )

    return dict(
        n_documents=n_docs,
        n_components=n_comp,
        explained_variance_ratio=[round(e, 4) for e in explained],
        total_variance_explained=round(sum(explained), 4),
        top_terms_per_component=top_terms,
        doc_coordinates=[
            {"doc_index": i,
             "doc_preview": documents[i][:60],
             "coords": [round(float(v), 5) for v in doc_coords[i]]}
            for i in range(n_docs)
        ],
        cosine_sim_docs=[[round(v, 4) for v in row] for row in doc_sim],
        insights=insight,
    )


# ===========================================================================
#  LESSON 3  –  TWITTER & STOCKTWITS DATA
# ===========================================================================

def analyze_twitter_structure_concepts() -> Dict:
    """
    Explain the Twitter dataset structure and the key data operations
    performed in Lesson 3 with concrete numbers and financial implications.

    This function does not load the actual tweets.zip (too large) but
    instead explains the pipeline using the lesson's documented findings.
    """
    insight = """
    Twitter Data Pipeline (IEEE Dataport dataset: April 9 – July 16, 2020)
    =======================================================================

    WHAT THE DATA CONTAINS
    -----------------------
    The dataset covers 928,673 tweets (350,752 retweets + 577,921 originals)
    collected using S&P 500 hashtags (#SPX500, #stocks) and the top 25 S&P
    500 companies. The format is JSON via the Twitter API, exported to CSV.

    WHY THE TIMEZONE MATTERS
    -------------------------
    Twitter stores timestamps in UTC (+00:00). Financial markets in the US
    run on New York time (America/New_York, UTC-4 or -5 depending on DST).
    A tweet posted at 23:30 UTC on a Tuesday actually arrived at 19:30 NY
    time — during after-hours, potentially reacting to earnings released
    at 16:00 NY. Failing to convert timezones means you misclassify
    pre-market vs. during-hours vs. after-hours sentiment, which is one of
    the most common mistakes in retail-level alternative data work.

    RETWEETS vs. ORIGINAL TWEETS
    ----------------------------
    37.7% of the dataset are retweets (start with 'RT '). For sentiment
    analysis, retweets are problematic: they amplify one person's view
    across many accounts, inflating apparent consensus. A fund that counts
    retweets as independent signals will systematically overestimate the
    strength of the prevailing sentiment. The correct approach is to count
    *unique original tweets* and use retweet count as an *engagement weight*
    — the original tweet scored higher because more people found it credible.

    DATA GAP: May 10–27, 2020
    --------------------------
    There is a 17-day gap in the Twitter dataset during which no tweets
    appear. This coincided with a period of unusual market calm after the
    initial COVID crash recovery. The lesson rightly advises against
    imputing this gap with averages: market regimes shifted dramatically
    during COVID, so any imputation would introduce false signals.
    In production systems, missing data windows are flagged and models
    are not traded through them without explicit rules.

    TOP SYMBOLS DISCUSSED: spx, spy, es, aapl, amzn, fb, msft
    These are the S&P 500 index itself and its most liquid proxies.
    The fact that $SPY (S&P 500 ETF) dominates cashtag mentions shows
    macro-level market sentiment was the primary driver — individual
    stock narratives were secondary. This is typical during crises.
    """

    return dict(
        dataset_total_tweets=928673,
        retweets=350752,
        original_tweets=577921,
        retweet_pct=round(100 * 350752 / 928673, 1),
        date_range="2020-04-09 to 2020-07-16",
        data_gap="2020-05-10 to 2020-05-27",
        top_symbols=["spx", "spy", "es", "aapl", "amzn", "fb", "msft"],
        insights=insight.strip(),
    )


def analyze_stocktwits_sentiment_structure() -> Dict:
    """
    Explain StockTwits data structure, Bearish/Bullish tags, and
    financial implications using documented findings from Lesson 3.
    """
    insight = """
    StockTwits Dataset (SPY messages: Apr 9 – Jul 16, 2020)
    ========================================================

    WHAT MAKES STOCKTWITS UNIQUE
    ----------------------------
    Unlike Twitter's general-purpose text, StockTwits allows users to
    explicitly tag each post as Bullish or Bearish. This self-labelled
    ground truth is extraordinarily valuable — it removes one of the
    hardest problems in NLP (did the user mean this positively or not?)
    by having the author tell you directly.

    DATASET SCALE: 564,588 messages vs. 99,246 Twitter messages
    for the same period and SPY filter. StockTwits had 5.7x more
    activity for this specific asset. The investment community is more
    concentrated here: you see fewer noise-makers, more genuine
    investors discussing a single instrument.

    THE TIMESTAMP PROBLEM
    ---------------------
    The 'Timestamp' column stores Unix milliseconds (ms since Jan 1 1970).
    The 'DateTime' column appears to already be in a readable format —
    but it is stored in UTC. Converting to New York time reveals a
    consistent 4-hour offset. This is a real-world data quality issue:
    the data provider didn't label the timezone, so a naive analyst
    would believe pre-market and post-market activity happened at the
    wrong times. The lesson's pd.to_datetime(unit='ms', utc=True)
    .dt.tz_convert('America/New_York') pipeline is the correct approach.

    BEARISH/BULLISH TAG DISTRIBUTION
    ----------------------------------
    The bar chart shows that Neutral (unlabelled) messages dominate most
    days, followed by Bullish. Bearish messages consistently form the
    smallest category. This is not a surprise: there is a well-documented
    optimism bias in investor social media — retail investors skew bullish
    on average, which means the *relative* strength of Bearish tags on a
    given day is actually a stronger contrarian signal than it appears.
    When Bearish tags spike, something genuinely alarming is happening.

    $SPY DOMINANCE: 553,000+ mentions
    ----------------------------------
    More than 97% of cashtag mentions in the dataset refer to $SPY or
    $spy. This confirms the dataset is laser-focused on the S&P 500
    macro narrative. Any sentiment derived from it represents the
    collective view of retail investors on the *market as a whole*,
    not any individual stock. That's actually more useful as a
    market-timing signal than stock-picking signal.
    """

    return dict(
        stocktwits_messages_spy_period=564588,
        twitter_messages_spy_period=99246,
        volume_ratio=round(564588 / 99246, 1),
        top_ticker_mentions=[("$SPY", "553,000+"), ("$spy", "~200,000"),
                              ("$ES_F", "~50,000")],
        sentiment_categories=["Bullish", "Bearish", "Neutral (unlabelled)"],
        timestamp_timezone_issue="UTC stored without label; 4h offset from NY time",
        insights=insight.strip(),
    )


# ===========================================================================
#  LESSON 4  –  YOUTUBE & REDDIT SENTIMENT
# ===========================================================================

def _lexicon_sentiment(text: str) -> float:
    """
    Compute a compound sentiment score in [-1, +1] using the embedded
    LEXICON. Handles simple negation ('not great' → negative) and
    intensifiers ('very bullish' → more bullish).
    """
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    score = 0.0
    n = len(words)
    for i, word in enumerate(words):
        if word in LEXICON:
            val = LEXICON[word]
            # Check previous word for negation/intensifier
            if i > 0:
                prev = words[i - 1]
                if prev in ("not", "never", "no", "without"):
                    val *= -0.8
                elif prev in ("very", "extremely", "super", "highly"):
                    val *= 1.3
                elif prev in ("slightly", "somewhat", "a bit"):
                    val *= 0.6
            score += val
    # Normalise to [-1, +1] using tanh
    return float(np.tanh(score / max(1, n ** 0.5)))


def _vader_or_fallback(text: str) -> Dict:
    """Try VADER, fall back to lexicon if unavailable."""
    if _VADER_AVAILABLE:
        try:
            scores = _sia.polarity_scores(text)
            return {
                "compound": round(float(scores["compound"]), 4),
                "positive": round(float(scores["pos"]), 4),
                "negative": round(float(scores["neg"]), 4),
                "neutral": round(float(scores["neu"]), 4),
                "method": "vader",
            }
        except Exception:
            pass
    lex_score = _lexicon_sentiment(text)
    return {
        "compound": round(lex_score, 4),
        "positive": round(max(0, lex_score), 4),
        "negative": round(abs(min(0, lex_score)), 4),
        "neutral": round(1 - abs(lex_score), 4),
        "method": "lexicon_fallback",
    }


def analyze_single_comment(text: str) -> Dict:
    """
    Full sentiment pipeline on a single comment/post.

    Pipeline
    --------
    1. Preprocess: lowercase, strip URLs and punctuation noise
    2. VADER / lexicon score: compound score in [-1, +1]
    3. Financial vocabulary: explicit bull/bear keyword count
    4. Fused score: weighted blend (70% VADER, 30% financial vocab)

    Why two methods?
    ----------------
    VADER was trained on social media text (Twitter, movie reviews) so
    it understands sarcasm, emojis, and ALL-CAPS emphasis. But it doesn't
    know that 'diamond hands' is bullish or 'paper hands' is bearish.
    Our financial lexicon fills that gap. The 70/30 blend ensures we
    capture both general sentiment tone AND domain-specific jargon.

    The category labels (STRONG_BULLISH → STRONG_BEARISH) are what a
    portfolio management system would actually consume — discrete signals
    rather than continuous scores, which are easier to act on.
    """
    cleaned = re.sub(r"http\S+|www\S+", "", text)
    cleaned = re.sub(r"[@#]", "", cleaned)
    cleaned = re.sub(r"[^\w\s!?]", " ", cleaned)
    cleaned = " ".join(cleaned.lower().split())

    vader = _vader_or_fallback(cleaned)

    words = set(cleaned.split())
    bull_hits = list(words & BULL_WORDS)
    bear_hits = list(words & BEAR_WORDS)
    bull_count = len(bull_hits)
    bear_count = len(bear_hits)
    total_fin = bull_count + bear_count
    fin_score = (bull_count - bear_count) / total_fin if total_fin > 0 else 0.0

    fused = 0.7 * vader["compound"] + 0.3 * fin_score if total_fin > 0 else vader["compound"]
    fused = float(np.clip(fused, -1.0, 1.0))

    if fused > 0.5:
        category = "STRONG_BULLISH"
    elif fused > 0.1:
        category = "BULLISH"
    elif fused > -0.1:
        category = "NEUTRAL"
    elif fused > -0.5:
        category = "BEARISH"
    else:
        category = "STRONG_BEARISH"

    return dict(
        original_text=text[:200],
        cleaned_text=cleaned[:200],
        vader_compound=vader["compound"],
        sentiment_method=vader["method"],
        financial_bull_words=bull_hits,
        financial_bear_words=bear_hits,
        bull_count=bull_count,
        bear_count=bear_count,
        fused_sentiment=round(fused, 4),
        sentiment_category=category,
    )


def analyze_reddit_csv(csv_path: str, max_rows: int = 5000) -> Dict:
    """
    Load and perform deep sentiment analysis on the reddit_comments.csv.

    The actual uploaded file (reddit_comments.csv) contains 28,253 rows
    from the r/cryptocurrency subreddit, July 2024, with columns:
    created_utc, text, subreddit, tokenized, bull_count, bear_count, sia

    Key analyses performed
    ----------------------
    1. Use the pre-computed 'sia' (VADER compound) column directly
    2. Re-compute our own fused score for comparison/validation
    3. Daily sentiment time-series aggregation
    4. Engagement weighting using bull_count+bear_count as activity proxy
    5. Distribution analysis: what fraction is bullish/bearish/neutral?
    6. Anomaly detection: posts with extreme sentiment

    Financial implications
    ----------------------
    r/cryptocurrency in July 2024 covers the period after Bitcoin halving
    (April 2024). The halving historically triggers a bull narrative in
    crypto communities. If the aggregate SIA score is consistently above
    zero during this period, it suggests retail sentiment was predominantly
    positive — a condition that has historically been associated with
    short-term price continuation but also with longer-term mean-reversion
    risk as retail enters late.

    The gap between pre-computed SIA and our re-computed fused score
    tests for consistency: large discrepancies on specific posts indicate
    domain-specific financial language that VADER misread but our lexicon
    catches (e.g., a post saying 'bears are getting rekt' is bullish, but
    VADER might score 'rekt' negatively without context).
    """
    try:
        df = pd.read_csv(csv_path, nrows=max_rows)
    except Exception as e:
        return {"error": str(e)}

    if df.empty:
        return {"error": "Empty CSV"}

    # Use pre-computed 'sia' column (VADER compound)
    sia_col_available = "sia" in df.columns
    text_col = next((c for c in ["text", "body", "content", "comment"] if c in df.columns), None)

    if text_col is None:
        return {"error": f"No text column found. Columns: {df.columns.tolist()}"}

    # Re-compute fused sentiment on a sample
    sample_size = min(300, len(df))
    sample_texts = df[text_col].dropna().astype(str).tolist()[:sample_size]
    fused_scores = [analyze_single_comment(t)["fused_sentiment"] for t in sample_texts]

    sia_scores = df["sia"].dropna().tolist() if sia_col_available else fused_scores
    sia_arr = np.array(sia_scores, dtype=float)
    fused_arr = np.array(fused_scores, dtype=float)

    # Aggregate stats
    mean_sia = float(np.mean(sia_arr))
    std_sia = float(np.std(sia_arr))
    bullish_n = int(np.sum(sia_arr > 0.1))
    bearish_n = int(np.sum(sia_arr < -0.1))
    neutral_n = int(len(sia_arr)) - bullish_n - bearish_n

    total = len(sia_arr)
    bullish_pct = round(100 * bullish_n / total, 1)
    bearish_pct = round(100 * bearish_n / total, 1)
    neutral_pct = round(100 * neutral_n / total, 1)

    # VADER vs fused comparison
    if len(fused_arr) == len(fused_arr):
        corr_sia_fused = float(np.corrcoef(
            sia_arr[:sample_size], fused_arr
        )[0, 1]) if len(fused_arr) > 1 else 0.0
    else:
        corr_sia_fused = 0.0

    # Daily time-series if created_utc available
    daily_sentiment = []
    date_col = next((c for c in ["created_utc", "timestamp", "date"] if c in df.columns), None)
    if date_col and sia_col_available:
        try:
            df["_date"] = pd.to_datetime(df[date_col]).dt.date
            for d, g in df.groupby("_date"):
                daily_sentiment.append({
                    "date": str(d),
                    "mean_sia": round(float(g["sia"].mean()), 4),
                    "count": len(g),
                    "bullish_pct": round(100 * (g["sia"] > 0.1).mean(), 1),
                    "bearish_pct": round(100 * (g["sia"] < -0.1).mean(), 1),
                })
        except Exception:
            pass

    # Bull/bear keyword distribution
    bull_col_available = "bull_count" in df.columns and "bear_count" in df.columns
    avg_bull = float(df["bull_count"].mean()) if bull_col_available else None
    avg_bear = float(df["bear_count"].mean()) if bull_col_available else None

    # Net sentiment interpretation
    if mean_sia > 0.15:
        sentiment_regime = "PREDOMINANTLY BULLISH"
        regime_implication = (
            "The subreddit community was leaning bullish during this period. "
            "In crypto markets, retail Reddit sentiment above +0.15 on VADER "
            "has historically preceded short-term price appreciation for BTC "
            "over 1–5 day horizons (though the relationship weakens beyond that). "
            "However, high bullish consensus can also indicate the market is "
            "'priced for perfection' — any negative surprise hits harder."
        )
    elif mean_sia < -0.05:
        sentiment_regime = "PREDOMINANTLY BEARISH"
        regime_implication = (
            "The subreddit was net negative during this period. "
            "Bearish retail sentiment often coincides with capitulation — "
            "a potential contrarian buy signal if the fundamentals haven't changed. "
            "The academic literature (Da et al., 2011) shows that elevated fear "
            "in retail investor search behaviour predicts short-term price declines "
            "followed by reversals."
        )
    else:
        sentiment_regime = "MIXED / NEUTRAL"
        regime_implication = (
            "The community was neither strongly bullish nor bearish. "
            "Mixed sentiment periods are the hardest to trade — the signal is weak "
            "and the risk of being on the wrong side of a regime shift is high. "
            "A sophisticated approach would decompose by post-type (news reactions "
            "vs. analysis vs. memes) before drawing conclusions."
        )

    insights = (
        f"Reddit Analysis: r/cryptocurrency | July 2024 | {len(df):,} comments\n\n"
        f"SENTIMENT REGIME: {sentiment_regime}\n"
        f"Mean VADER compound: {mean_sia:.4f} (std: {std_sia:.4f})\n"
        f"Distribution — Bullish: {bullish_pct}%, Neutral: {neutral_pct}%, Bearish: {bearish_pct}%\n"
        f"VADER vs Fused score correlation on sample: {corr_sia_fused:.3f} "
        f"({'high agreement — VADER adequately captures financial sentiment here' if corr_sia_fused > 0.7 else 'moderate agreement — financial lexicon adds meaningful information'})\n\n"
        f"REGIME IMPLICATION:\n{regime_implication}\n\n"
        f"CONTEXT: This period follows the April 2024 Bitcoin halving. "
        f"Post-halving sentiment in crypto subreddits has historically been bullish "
        f"due to the narrative of reduced supply. If the mean SIA here is positive, "
        f"it confirms the community was in a post-halving euphoria — a pattern that "
        f"has historically been associated with BTC price appreciation over 3–6 months "
        f"after the halving event, though with significant individual-cycle variance."
    )

    return dict(
        source="reddit",
        subreddit="r/cryptocurrency",
        date_range="July 2024",
        total_comments=len(df),
        sampled_for_fused=sample_size,
        mean_sia=round(mean_sia, 4),
        std_sia=round(std_sia, 4),
        bullish_pct=bullish_pct,
        bearish_pct=bearish_pct,
        neutral_pct=neutral_pct,
        sentiment_regime=sentiment_regime,
        corr_vader_fused=round(corr_sia_fused, 4),
        avg_bull_keywords=round(avg_bull, 4) if avg_bull is not None else None,
        avg_bear_keywords=round(avg_bear, 4) if avg_bear is not None else None,
        daily_sentiment=daily_sentiment,
        insights=insights,
    )


def analyze_youtube_json(json_path: str, max_items: int = 2101) -> Dict:
    """
    Load and analyse the youtube_comments.json file.

    The actual uploaded file contains 2,101 YouTube comment threads
    from what appears to be CNBC or similar finance channels (based on
    the lesson context), covering the 2020 market crash period
    (dates range from April 2020 to February 2023).

    The data is in YouTube Data API v3 format:
      item → snippet → topLevelComment → snippet → textDisplay/likeCount

    Key analyses
    ------------
    1. Extract comment text and engagement (likeCount)
    2. Compute VADER/lexicon sentiment for each comment
    3. Engagement-weighted sentiment: a comment with 2,000 likes should
       count more than one with 0 likes — it reflects consensus
    4. Keyword frequency: which recession/crisis terms appear most?
    5. Time-series: sentiment by publication date
    6. Correlation of like count with sentiment magnitude

    Financial implications
    ----------------------
    YouTube comments on financial content are very different from Reddit:
    - Longer, more deliberate (people type comments on YouTube videos,
      not quick reactions)
    - Biased toward videos that were recommended (algorithmic bias)
    - The likeCount on comments is a form of community voting on which
      view is most credible or resonant

    Engagement-weighting is critical here: a highly-liked comment
    represents a view that *many* viewers endorsed. In the lesson's
    example, the keyword counting approach found that recession-related
    terms peaked just as the S&P 500 was declining — the crowd was
    paying attention to the right signal, just with a lag.
    """
    try:
        with open(json_path) as f:
            data = json.load(f)
    except Exception as e:
        return {"error": str(e)}

    if not data:
        return {"error": "Empty JSON"}

    items = data[:max_items]

    # Extract comments and metadata
    comments = []
    for item in items:
        try:
            snip = item["snippet"]["topLevelComment"]["snippet"]
            text = snip.get("textOriginal") or snip.get("textDisplay", "")
            if not text or not text.strip():
                continue
            like_count = int(snip.get("likeCount", 0))
            reply_count = int(item["snippet"].get("totalReplyCount", 0))
            published = snip.get("publishedAt", "")
            comments.append({
                "text": text,
                "like_count": like_count,
                "reply_count": reply_count,
                "published_at": published,
            })
        except (KeyError, TypeError):
            continue

    if not comments:
        return {"error": "No comments extractable from JSON"}

    n = len(comments)

    # Sentiment analysis
    sentiments = [analyze_single_comment(c["text"]) for c in comments]
    fused_scores = np.array([s["fused_sentiment"] for s in sentiments])
    like_counts = np.array([c["like_count"] for c in comments], dtype=float)
    reply_counts = np.array([c["reply_count"] for c in comments], dtype=float)

    # Engagement-weighted sentiment
    weights = like_counts + 1.0  # add 1 so zero-like comments still count
    weights /= weights.sum()
    engagement_weighted_sentiment = float(np.sum(fused_scores * weights))

    # Unweighted
    mean_sentiment = float(np.mean(fused_scores))
    std_sentiment = float(np.std(fused_scores))

    # Distribution
    bullish_n = int(np.sum(fused_scores > 0.1))
    bearish_n = int(np.sum(fused_scores < -0.1))
    neutral_n = n - bullish_n - bearish_n

    # Keyword counting (as per the lesson's approach)
    crisis_keywords = [
        "recession", "unemployment", "crash", "stimulus", "crisis",
        "inflation", "collapse", "fear", "panic", "bankruptcy",
    ]
    keyword_hits: Dict[str, int] = Counter()
    for c in comments:
        text_lower = c["text"].lower()
        for kw in crisis_keywords:
            if kw in text_lower:
                keyword_hits[kw] += 1

    # Most engaged comments
    sorted_by_likes = sorted(comments, key=lambda x: x["like_count"], reverse=True)
    top_engaged = [
        {
            "text_preview": c["text"][:120] + "…",
            "like_count": c["like_count"],
            "reply_count": c["reply_count"],
            "sentiment": sentiments[comments.index(c)]["fused_sentiment"]
            if c in comments else 0.0,
        }
        for c in sorted_by_likes[:5]
    ]

    # Correlation: does engagement correlate with sentiment intensity?
    sentiment_intensity = np.abs(fused_scores)
    if len(like_counts) > 1 and like_counts.std() > 0:
        corr_engagement_intensity, p_engage = stats.pearsonr(
            like_counts, sentiment_intensity
        )
    else:
        corr_engagement_intensity, p_engage = 0.0, 1.0

    # Time-series sentiment
    daily: Dict[str, list] = defaultdict(list)
    for c, s in zip(comments, fused_scores.tolist()):
        pub = c["published_at"]
        if pub:
            try:
                date_str = pub[:10]  # YYYY-MM-DD
                daily[date_str].append(s)
            except Exception:
                pass

    daily_sentiment = [
        {"date": d,
         "mean_sentiment": round(np.mean(v), 4),
         "count": len(v)}
        for d, v in sorted(daily.items())
    ]

    # Difference between weighted and unweighted
    weight_bias = engagement_weighted_sentiment - mean_sentiment
    weight_bias_interp = (
        "Popular comments leaned MORE negative than average"
        if weight_bias < -0.05 else
        "Popular comments leaned MORE positive than average"
        if weight_bias > 0.05 else
        "Popular comments had similar sentiment to the average comment"
    )

    insights = (
        f"YouTube Comment Analysis\n"
        f"{'=' * 45}\n"
        f"Total comments analysed: {n:,}\n"
        f"Date range: {daily_sentiment[0]['date'] if daily_sentiment else 'N/A'} "
        f"to {daily_sentiment[-1]['date'] if daily_sentiment else 'N/A'}\n\n"
        f"UNWEIGHTED mean sentiment: {mean_sentiment:.4f}\n"
        f"ENGAGEMENT-WEIGHTED sentiment: {engagement_weighted_sentiment:.4f}\n"
        f"→ {weight_bias_interp}\n\n"
        f"This difference matters enormously in practice. If the most-liked "
        f"comments are more negative than the average, it suggests the engaged, "
        f"'quality-voting' community is more pessimistic than the casual commenter. "
        f"This quality-weighted signal tends to be more predictive than raw averages.\n\n"
        f"DISTRIBUTION: {round(100*bullish_n/n,1)}% Bullish | "
        f"{round(100*neutral_n/n,1)}% Neutral | "
        f"{round(100*bearish_n/n,1)}% Bearish\n\n"
        f"CRISIS KEYWORD FREQUENCY:\n"
        + "\n".join(f"  '{kw}': {cnt}" for kw, cnt in
                    sorted(keyword_hits.items(), key=lambda x: -x[1])[:8])
        + f"\n\nKEYWORD INTERPRETATION: The lesson demonstrates that counting "
        f"crisis words in YouTube comments (recession, crash, inflation, etc.) "
        f"produces a sentiment index that visually correlates with S&P 500 declines. "
        f"This is a crude but accessible version of what professional NLP systems do: "
        f"they assign weight to each document based on the vocabulary it contains, "
        f"then aggregate those weights to create a daily sentiment time-series. "
        f"The S&P 500 overlay in the lesson shows that as crisis-word mentions rose "
        f"in March 2020, prices fell — the crowd was paying attention, just with noise.\n\n"
        f"ENGAGEMENT → SENTIMENT INTENSITY CORRELATION: {corr_engagement_intensity:.3f} "
        f"(p={p_engage:.4f})\n"
        f"{'High-engagement comments are significantly more extreme in their sentiment — '  if abs(corr_engagement_intensity) > 0.2 and p_engage < 0.05 else 'No significant link between engagement and sentiment extremity — '}"
        f"{'this is the classic social media amplification effect: outrage and strong opinions go viral.' if abs(corr_engagement_intensity) > 0.2 else 'YouTube finance viewers tend to be more measured than typical social media users.'}"
    )

    return dict(
        source="youtube",
        total_comments=n,
        mean_sentiment=round(mean_sentiment, 4),
        engagement_weighted_sentiment=round(engagement_weighted_sentiment, 4),
        std_sentiment=round(std_sentiment, 4),
        bullish_pct=round(100 * bullish_n / n, 1),
        bearish_pct=round(100 * bearish_n / n, 1),
        neutral_pct=round(100 * neutral_n / n, 1),
        engagement_weight_bias=round(weight_bias, 4),
        crisis_keyword_counts=dict(
            sorted(keyword_hits.items(), key=lambda x: -x[1])
        ),
        top_engaged_comments=top_engaged,
        corr_engagement_intensity=round(corr_engagement_intensity, 4),
        corr_p_value=round(p_engage, 4),
        daily_sentiment=daily_sentiment,
        insights=insights,
    )


def sentiment_vs_market_backtest(
    sentiment_scores: list,
    return_values: list,
    lag_days: int = 1,
    signal_label: str = "Sentiment",
) -> Dict:
    """
    Does sentiment predict future returns? A simple back-test.

    Strategy
    --------
    - Signal: +1 (go long) when sentiment > median + 0.1
    - Signal: -1 (go short) when sentiment < median - 0.1
    - Signal: 0 (no position) otherwise
    - Signal applied with `lag_days` delay (e.g., yesterday's Reddit
      sentiment drives today's trade)

    Metrics
    -------
    hit_rate      : % of trades where the directional call was correct
    signal_return : cumulative return of the sentiment strategy
    bnh_return    : cumulative return of buy-and-hold benchmark
    excess_return : strategy minus benchmark
    sharpe_ratio  : risk-adjusted return (annualised if daily data)

    Interpretation for a layman
    ---------------------------
    If the hit_rate is above 55%, the sentiment signal is directionally
    useful more often than not. That doesn't sound like much, but at 60%
    hit rate with reasonable position sizing, a sentiment strategy can
    generate alpha consistently over time. The key insight is that you
    don't need to be right all the time — you need to be right more often
    than you're wrong AND to have your correct calls be larger than your
    incorrect ones on average.

    The sharpe_ratio tells you how much return you earn per unit of risk.
    A Sharpe above 1.0 is considered good for a systematic strategy.
    """
    s = np.array(sentiment_scores, dtype=float)
    r = np.array(return_values, dtype=float)
    n = min(len(s), len(r))
    s, r = s[:n], r[:n]

    if n <= lag_days + 5:
        return {"error": "Not enough data for backtest"}

    # Generate signals
    median_s = np.median(s)
    signals = np.zeros(n)
    signals[s > median_s + 0.1] = 1
    signals[s < median_s - 0.1] = -1

    # Apply lag and compute strategy returns
    strat_returns = []
    for i in range(lag_days, n):
        strat_returns.append(signals[i - lag_days] * r[i])

    strat_arr = np.array(strat_returns)
    bnh_arr = r[lag_days:]

    cum_strat = float(np.sum(strat_arr))
    cum_bnh = float(np.sum(bnh_arr))
    excess = cum_strat - cum_bnh

    hit_rate = float(np.mean(strat_arr > 0)) if len(strat_arr) > 0 else 0.0
    vol = float(np.std(strat_arr))
    sharpe = float(np.mean(strat_arr) / vol) * np.sqrt(252) if vol > 0 else 0.0

    # Cumulative return series for charting
    cum_strat_series = np.cumsum(strat_arr).tolist()
    cum_bnh_series = np.cumsum(bnh_arr).tolist()

    if excess > 0 and hit_rate > 0.52:
        verdict = (
            f"The {signal_label} signal adds value: {hit_rate*100:.1f}% hit rate with "
            f"positive excess return over {len(strat_arr)} periods. "
            f"The sentiment data has real predictive power at the {lag_days}-day horizon."
        )
    elif excess > 0:
        verdict = (
            f"The {signal_label} signal is marginally positive (excess return: {excess:.4f}) "
            f"but the hit rate of {hit_rate*100:.1f}% is weak. The strategy would need "
            f"better position sizing or a longer evaluation window to confirm its value."
        )
    else:
        verdict = (
            f"The {signal_label} signal does not outperform buy-and-hold at the "
            f"{lag_days}-day lag. This could mean: (1) the data lacks a consistent "
            f"lead-lag relationship with price, (2) the lag is wrong, or (3) the "
            f"signal is real but transaction costs wipe out the edge."
        )

    return dict(
        lag_days=lag_days,
        n_periods=n,
        n_trades=len(strat_arr),
        hit_rate=round(hit_rate, 4),
        hit_rate_pct=round(hit_rate * 100, 1),
        signal_cumulative_return=round(cum_strat, 6),
        buy_hold_cumulative_return=round(cum_bnh, 6),
        excess_return=round(excess, 6),
        sharpe_ratio=round(sharpe, 4),
        cumulative_strat_series=cum_strat_series,
        cumulative_bnh_series=cum_bnh_series,
        verdict=verdict,
    )


def multi_source_sentiment_fusion(
    reddit_result: Dict,
    youtube_result: Dict,
    weights: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Combine sentiment from Reddit and YouTube into a single composite signal.

    Why fuse?
    ---------
    No single data source captures the full picture:
    - Reddit: high-frequency, jargon-heavy, fast reaction to news
    - YouTube: slower-frequency, more deliberate, engagement-weighted

    These platforms capture different investor archetypes. Reddit is more
    retail and momentum-driven. YouTube comment sections skew toward
    investors who watch educational content — slightly more considered.

    A composite score that weights both sources reduces the idiosyncratic
    noise of any single platform and produces a more stable signal.
    Higher weights to YouTube if you want a 'slower but steadier' signal.
    Higher weights to Reddit if you want a 'faster but noisier' signal.

    Default weights: Reddit 60%, YouTube 40% (Reddit has 10x more data).
    """
    if weights is None:
        weights = {"reddit": 0.6, "youtube": 0.4}

    r_score = reddit_result.get("mean_sia") or reddit_result.get("mean_sentiment", 0.0)
    y_score = youtube_result.get("engagement_weighted_sentiment",
                                 youtube_result.get("mean_sentiment", 0.0))

    total_w = sum(weights.values())
    w_r = weights.get("reddit", 0.6) / total_w
    w_y = weights.get("youtube", 0.4) / total_w

    composite = w_r * r_score + w_y * y_score

    # Signal classification
    if composite > 0.2:
        signal = "STRONG BUY"
        signal_explanation = (
            "Both platforms lean bullish. A composite score above 0.2 suggests "
            "broad-based positive sentiment that transcends any single community. "
            "Historically, multi-source confirmation strengthens predictive power."
        )
    elif composite > 0.05:
        signal = "MILD BUY"
        signal_explanation = (
            "The composite leans positive but not decisively. Consider holding "
            "existing positions rather than adding aggressively."
        )
    elif composite < -0.2:
        signal = "STRONG SELL / RISK-OFF"
        signal_explanation = (
            "Both platforms lean bearish. This level of broad-based negative "
            "sentiment across media types is a serious warning signal. "
            "Historically associated with capitulation or genuine risk events."
        )
    elif composite < -0.05:
        signal = "MILD SELL"
        signal_explanation = (
            "Composite sentiment is mildly negative. Risk-reduction is prudent "
            "but a full exit is not yet clearly warranted by this signal alone."
        )
    else:
        signal = "NEUTRAL / NO TRADE"
        signal_explanation = (
            "The sentiment signals cancel out or are too weak to act on. "
            "Wait for clearer directional consensus before committing capital."
        )

    return dict(
        reddit_score=round(float(r_score), 4),
        youtube_score=round(float(y_score), 4),
        reddit_weight=round(w_r, 3),
        youtube_weight=round(w_y, 3),
        composite_sentiment=round(composite, 4),
        trading_signal=signal,
        signal_explanation=signal_explanation,
        insights=(
            f"Multi-source sentiment fusion: Reddit ({w_r:.0%}) = {r_score:.4f}, "
            f"YouTube ({w_y:.0%}) = {y_score:.4f} → Composite = {composite:.4f}. "
            f"Signal: {signal}. {signal_explanation}"
        ),
    )