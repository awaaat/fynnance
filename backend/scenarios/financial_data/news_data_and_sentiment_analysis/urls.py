"""
urls.py  -  News Data and Sentiment Analysis
=============================================
Financial Data — Module 5
WorldQuant University  |  Real-World Application Engine

PATH: financial_data/news_data_and_sentiment_analysis/urls.py

To wire into root urls.py:
    path('news-sentiment/', include('financial_data.news_data_and_sentiment_analysis.urls')),

18 routes total — matching every view in news_data_and_sentiment_analysis_views.py
"""

from django.urls import path

from .views.news_data_and_sentiment_analysis_views import (
    # infrastructure
    JobStatusView,
    PipelineHealthView,
    # L1 — NMF
    NMFToyExampleView,
    NMFPortfolioDiversificationView,
    NMFFactorAnalysisView,
    # L2 — news sources
    YFinanceNewsView,
    GoogleRSSNewsView,
    NewsAPIArticlesView,
    # L2 — FinBERT
    FinBERTSingleTextView,
    FinBERTBatchScoringView,
    SentimentVsStockPriceView,
    # L2 — NMF topic modeling
    NMFTopicModelingView,
    # L3 — Common Crawl
    CCNewsWARCPathsView,
    CCWARCFileInfoView,
    CCWARCProcessArticlesView,
    # L3 — GDELT
    GDELTGKGSingleView,
    GDELTToneTimeseriesView,
    GDELTIntradayAlignmentView,
    GDELTCompetitiveToneView,
)

app_name = "news_data_and_sentiment_analysis"

urlpatterns = [

    # ── Infrastructure ───────────────────────────────────────────────────
    path("calc/job/<str:job_id>/",      JobStatusView.as_view(),     name="job-status"),
    path("calc/pipeline-health/",       PipelineHealthView.as_view(), name="pipeline-health"),

    # ── Lesson 1: NMF ────────────────────────────────────────────────────
    # GET  /news-sentiment/calc/nmf-toy/
    path("calc/nmf-toy/",                   NMFToyExampleView.as_view(),              name="nmf-toy"),
    # POST /news-sentiment/calc/nmf-portfolio/
    path("calc/nmf-portfolio/",             NMFPortfolioDiversificationView.as_view(), name="nmf-portfolio"),
    # POST /news-sentiment/calc/nmf-factor-analysis/
    path("calc/nmf-factor-analysis/",       NMFFactorAnalysisView.as_view(),          name="nmf-factor-analysis"),

    # ── Lesson 2: News Data Sources ───────────────────────────────────────
    # GET  /news-sentiment/calc/yfinance-news/?ticker=AAPL
    path("calc/yfinance-news/",             YFinanceNewsView.as_view(),               name="yfinance-news"),
    # GET  /news-sentiment/calc/google-rss/?query=nvidia+earnings
    path("calc/google-rss/",                GoogleRSSNewsView.as_view(),              name="google-rss"),
    # POST /news-sentiment/calc/newsapi/
    path("calc/newsapi/",                   NewsAPIArticlesView.as_view(),            name="newsapi"),

    # ── Lesson 2: FinBERT Sentiment ───────────────────────────────────────
    # POST /news-sentiment/calc/finbert-single/
    path("calc/finbert-single/",            FinBERTSingleTextView.as_view(),          name="finbert-single"),
    # POST /news-sentiment/calc/finbert-batch/
    path("calc/finbert-batch/",             FinBERTBatchScoringView.as_view(),        name="finbert-batch"),
    # POST /news-sentiment/calc/sentiment-vs-price/
    path("calc/sentiment-vs-price/",        SentimentVsStockPriceView.as_view(),      name="sentiment-vs-price"),

    # ── Lesson 2: NMF Topic Modeling ─────────────────────────────────────
    # POST /news-sentiment/calc/nmf-topics/
    path("calc/nmf-topics/",               NMFTopicModelingView.as_view(),            name="nmf-topics"),

    # ── Lesson 3: Common Crawl ────────────────────────────────────────────
    # GET  /news-sentiment/calc/cc-warc-paths/?year=2024&month=9
    path("calc/cc-warc-paths/",            CCNewsWARCPathsView.as_view(),             name="cc-warc-paths"),
    # POST /news-sentiment/calc/cc-warc-info/
    path("calc/cc-warc-info/",             CCWARCFileInfoView.as_view(),              name="cc-warc-info"),
    # POST /news-sentiment/calc/cc-warc-articles/
    path("calc/cc-warc-articles/",         CCWARCProcessArticlesView.as_view(),       name="cc-warc-articles"),

    # ── Lesson 3: GDELT GKG ───────────────────────────────────────────────
    # POST /news-sentiment/calc/gdelt-single/
    path("calc/gdelt-single/",             GDELTGKGSingleView.as_view(),             name="gdelt-single"),
    # POST /news-sentiment/calc/gdelt-timeseries/
    path("calc/gdelt-timeseries/",         GDELTToneTimeseriesView.as_view(),        name="gdelt-timeseries"),
    # POST /news-sentiment/calc/gdelt-intraday/
    path("calc/gdelt-intraday/",           GDELTIntradayAlignmentView.as_view(),     name="gdelt-intraday"),
    # POST /news-sentiment/calc/gdelt-competitive/
    path("calc/gdelt-competitive/",        GDELTCompetitiveToneView.as_view(),       name="gdelt-competitive"),
]