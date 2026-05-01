"""
urls.py  -  Alternative Data module URL configuration
All routes under scenarios/financial_data/alternative_data/
"""

from django.urls import path
from .views.alternative_data_views import (
    # ── Lesson 1: Similarity Measures ────────────────────────────────────
    SimilarityComparisonView,
    SingleSimilarityView,
    TFIDFView,

    # ── Lesson 2: Google Trends & LSA ────────────────────────────────────
    NVDARelatedQueriesView,
    TrendStrengthView,
    LSAView,

    # ── Lesson 3: Twitter & StockTwits ───────────────────────────────────
    TwitterStructureView,
    StockTwitsSentimentView,

    # ── Lesson 4: YouTube & Reddit Sentiment ─────────────────────────────
    SingleCommentSentimentView,
    SentimentBacktestView,
    MultiSourceFusionView,
    RedditAnalysisView,
    YouTubeAnalysisView,
)

urlpatterns = [
    # ── Lesson 1 ─────────────────────────────────────────────────────────
    path('calc/similarity-compare/',        SimilarityComparisonView.as_view()),
    path('calc/similarity-single/',         SingleSimilarityView.as_view()),
    path('calc/tfidf/',                     TFIDFView.as_view()),

    # ── Lesson 2 ─────────────────────────────────────────────────────────
    path('calc/nvda-related-queries/',      NVDARelatedQueriesView.as_view()),
    path('calc/trend-strength/',            TrendStrengthView.as_view()),
    path('calc/lsa/',                       LSAView.as_view()),

    # ── Lesson 3 ─────────────────────────────────────────────────────────
    path('calc/twitter-structure/',         TwitterStructureView.as_view()),
    path('calc/stocktwits-sentiment/',      StockTwitsSentimentView.as_view()),

    # ── Lesson 4 ─────────────────────────────────────────────────────────
    path('calc/comment-sentiment/',         SingleCommentSentimentView.as_view()),
    path('calc/sentiment-backtest/',        SentimentBacktestView.as_view()),
    path('calc/sentiment-fuse/',            MultiSourceFusionView.as_view()),
    path('calc/reddit-analyze/',            RedditAnalysisView.as_view()),
    path('calc/youtube-analyze/',           YouTubeAnalysisView.as_view()),
]