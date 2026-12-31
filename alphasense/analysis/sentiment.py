"""NLP financial sentiment analysis, event tagging, and structured LLM summarisation."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import json
import re
from typing import Optional

import httpx
from pydantic import BaseModel, Field

from alphasense.configs.logging_config import get_logger
from alphasense.providers.news_provider import RawNewsArticle

logger = get_logger(__name__)


class SentimentLabel(str, Enum):
    """Normalized sentiment polarity."""

    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class NewsEventCategory(str, Enum):
    """Financial event taxonomy aligned with Indian equity catalysts."""

    EARNINGS = "earnings"
    MERGERS_ACQUISITIONS = "mergers_and_acquisitions"
    REGULATORY = "regulatory"
    MANAGEMENT = "management"
    SECTOR_SPECIFIC = "sector_specific"
    MACROECONOMIC = "macroeconomic"
    POSITIVE_DEVELOPMENT = "positive_development"
    NEGATIVE_DEVELOPMENT = "negative_development"
    GENERAL = "general"


class NewsSummaryItem(BaseModel):
    """Structured financial news summary containing all required attribution fields."""

    headline: str
    source: str
    published_at_utc: datetime
    related_stock: str
    sentiment: SentimentLabel
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    event_category: NewsEventCategory
    summary: str
    potential_market_impact: str
    source_reference: str
    summarizer_mode: str = "extractive_nlp"


class NewsIntelligenceReport(BaseModel):
    """Aggregated news sentiment & catalyst report for a stock or the broader market."""

    query_subject: str
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    article_count: int = Field(ge=0)
    overall_sentiment: SentimentLabel
    average_sentiment_score: float = Field(ge=-1.0, le=1.0)
    positive_count: int = Field(ge=0)
    neutral_count: int = Field(ge=0)
    negative_count: int = Field(ge=0)
    positive_developments: list[str] = Field(default_factory=list)
    negative_developments: list[str] = Field(default_factory=list)
    summaries: list[NewsSummaryItem] = Field(default_factory=list)
    providers_used: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "News sentiment and LLM/NLP summaries reflect reported headlines and are NOT a "
        "guaranteed predictor of future stock price movements."
    )


_POSITIVE_WORDS: dict[str, float] = {
    "beat": 0.75,
    "beats": 0.75,
    "surge": 0.7,
    "surges": 0.7,
    "rally": 0.65,
    "rallies": 0.65,
    "upgrade": 0.8,
    "upgraded": 0.8,
    "outperform": 0.7,
    "growth": 0.55,
    "expansion": 0.6,
    "profit": 0.5,
    "record": 0.6,
    "strong": 0.55,
    "robust": 0.6,
    "approval": 0.75,
    "approved": 0.75,
    "win": 0.65,
    "wins": 0.65,
    "order": 0.35,
    "dividend": 0.45,
    "buyback": 0.65,
    "bullish": 0.7,
    "gain": 0.5,
    "gains": 0.5,
    "recovery": 0.55,
    "rebound": 0.55,
    "exceeds": 0.7,
    "partnership": 0.45,
}

_NEGATIVE_WORDS: dict[str, float] = {
    "miss": -0.75,
    "misses": -0.75,
    "missed": -0.75,
    "slump": -0.7,
    "plunge": -0.85,
    "plunges": -0.85,
    "downgrade": -0.8,
    "downgraded": -0.8,
    "underperform": -0.7,
    "loss": -0.65,
    "losses": -0.65,
    "weak": -0.6,
    "weakness": -0.6,
    "slowdown": -0.6,
    "decline": -0.55,
    "declines": -0.55,
    "fall": -0.5,
    "falls": -0.5,
    "penalty": -0.8,
    "fine": -0.75,
    "probe": -0.75,
    "investigation": -0.75,
    "raid": -0.85,
    "default": -0.95,
    "fraud": -0.95,
    "resigns": -0.65,
    "resignation": -0.65,
    "bearish": -0.7,
    "cut": -0.45,
    "cuts": -0.45,
    "warning": -0.7,
    "tariff": -0.4,
    "layoffs": -0.55,
    "debt": -0.3,
}

_NEGATIONS = {"not", "no", "never", "without", "neither", "unlikely", "fails", "failed"}
_AMPLIFIERS = {"sharp", "sharply", "strong", "strongly", "record", "massive", "steep", "major"}

_CATEGORY_KEYWORDS: list[tuple[NewsEventCategory, tuple[str, ...]]] = [
    (
        NewsEventCategory.EARNINGS,
        ("earnings", "q1", "q2", "q3", "q4", "quarter", "ebitda", "pat", "net profit", "revenue", "results", "dividend"),
    ),
    (
        NewsEventCategory.MERGERS_ACQUISITIONS,
        ("merger", "acquisition", "acquire", "acquires", "buyout", "stake", "joint venture", "demerger"),
    ),
    (
        NewsEventCategory.MACROECONOMIC,
        ("inflation", "cpi", "gdp", "repo rate", "fed", "crude", "rupee", "fii", "budget", "macro", "yield"),
    ),
    (
        NewsEventCategory.REGULATORY,
        ("sebi", "rbi", "usfda", "regulator", "regulatory", "penalty", "fine", "compliance", "approval", "gst", "tax"),
    ),
    (
        NewsEventCategory.MANAGEMENT,
        ("ceo", "cfo", "md", "managing director", "chairman", "resigns", "resignation", "appointed", "board"),
    ),
    (
        NewsEventCategory.SECTOR_SPECIFIC,
        ("sector", "tariff", "export", "order book", "contract", "capacity", "commodity", "steel", "pharma", "it spending"),
    ),
]


def score_financial_sentiment(text: str) -> tuple[SentimentLabel, float]:
    """Compute negation-aware financial lexicon sentiment score in [-1.0, +1.0]."""
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not tokens:
        return SentimentLabel.NEUTRAL, 0.0

    total_score = 0.0
    hits = 0
    for idx, tok in enumerate(tokens):
        base = _POSITIVE_WORDS.get(tok) or _NEGATIVE_WORDS.get(tok)
        if base is None:
            continue

        window = tokens[max(0, idx - 2) : idx]
        if any(w in _NEGATIONS for w in window):
            base = -base * 0.8
        elif any(w in _AMPLIFIERS for w in window):
            base = base * 1.25

        total_score += base
        hits += 1

    if hits == 0:
        return SentimentLabel.NEUTRAL, 0.0

    # Smooth saturation via tanh so multiple signals accumulate without exceeding [-1, 1].
    norm_score = round(float(max(-1.0, min(1.0, total_score / max(1.0, hits ** 0.65)))), 4)
    if norm_score >= 0.15:
        label = SentimentLabel.POSITIVE
    elif norm_score <= -0.15:
        label = SentimentLabel.NEGATIVE
    else:
        label = SentimentLabel.NEUTRAL
    return label, norm_score


def classify_news_event(text: str, sentiment: SentimentLabel) -> NewsEventCategory:
    """Classify headline/snippet into a structured financial catalyst category."""
    lowered = text.lower()
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return category

    if sentiment == SentimentLabel.POSITIVE:
        return NewsEventCategory.POSITIVE_DEVELOPMENT
    if sentiment == SentimentLabel.NEGATIVE:
        return NewsEventCategory.NEGATIVE_DEVELOPMENT
    return NewsEventCategory.GENERAL


def _extractive_impact_note(
    category: NewsEventCategory,
    sentiment: SentimentLabel,
    related_stock: str,
) -> str:
    """Generate a transparent, non-predictive market impact explanation."""
    subject = "broad Indian market sentiment" if related_stock == "MARKET" else related_stock
    if category == NewsEventCategory.EARNINGS:
        return f"Quarterly/financial result catalyst for {subject}; watch margin sustainability and guidance rather than reacting to headline moves alone."
    if category == NewsEventCategory.REGULATORY:
        return f"Regulatory/compliance update affecting {subject}; may create short-term volatility or gap risk."
    if category == NewsEventCategory.MERGERS_ACQUISITIONS:
        return f"Corporate M&A / capital allocation news for {subject}; monitor deal valuation and balance-sheet leverage."
    if category == NewsEventCategory.MANAGEMENT:
        return f"Leadership/governance update for {subject}; market reaction depends on succession clarity and strategic continuity."
    if category == NewsEventCategory.MACROECONOMIC:
        return f"Macroeconomic driver impacting {subject}; effects typically transmit through interest rates, FII flows, and sector multiples."
    if sentiment == SentimentLabel.POSITIVE:
        return f"Constructive headline tone for {subject}; verify against technical trend and valuation before sizing positions."
    if sentiment == SentimentLabel.NEGATIVE:
        return f"Cautionary headline tone for {subject}; monitor support levels and strict stop-loss discipline."
    return f"Informational update for {subject} with neutral immediate sentiment bias."


class StructuredNewsSummarizer:
    """Generates structured news summaries via LLM (when configured) or deterministic NLP fallback."""

    def __init__(
        self,
        llm_provider: str = "none",
        llm_api_key: str = "",
        llm_model: str = "gpt-4o-mini",
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._llm_provider = llm_provider.lower().strip()
        self._llm_api_key = llm_api_key.strip()
        self._llm_model = llm_model
        self._http_client = http_client

    @property
    def llm_enabled(self) -> bool:
        return bool(self._llm_api_key) and self._llm_provider in {"openai"}

    def _call_openai_structured(
        self,
        article: RawNewsArticle,
        related_stock: str,
        default_sentiment: SentimentLabel,
        default_category: NewsEventCategory,
    ) -> Optional[dict[str, str]]:
        """Invoke OpenAI-compatible JSON-object endpoint for concise summary & impact."""
        if not self.llm_enabled:
            return None

        prompt = (
            "Summarize the following financial news article concisely for a retail investor. "
            "Do NOT claim future stock returns are guaranteed. Return strict JSON with keys: "
            "'summary' (1-2 sentences) and 'potential_market_impact' (1 sentence).\n"
            f"Stock/Subject: {related_stock}\n"
            f"Detected Event: {default_category.value}, Sentiment: {default_sentiment.value}\n"
            f"Headline: {article.headline}\n"
            f"Snippet: {article.snippet[:400]}"
        )
        body = {
            "model": self._llm_model,
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": "You are a cautious financial research assistant."},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._llm_api_key}",
            "Content-Type": "application/json",
        }
        url = "https://api.openai.com/v1/chat/completions"

        try:
            if self._http_client is not None:
                resp = self._http_client.post(url, json=body, headers=headers, timeout=8.0)
            else:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if isinstance(parsed, dict) and parsed.get("summary") and parsed.get("potential_market_impact"):
                return {
                    "summary": str(parsed["summary"]).strip(),
                    "potential_market_impact": str(parsed["potential_market_impact"]).strip(),
                }
        except Exception as exc:
            logger.warning("Structured LLM summary failed; falling back to extractive NLP: %s", exc)
        return None

    def summarize_article(
        self,
        article: RawNewsArticle,
        related_stock: str,
        use_llm: bool = True,
    ) -> NewsSummaryItem:
        """Analyze sentiment, tag event type, and return a fully cited NewsSummaryItem."""
        combined_text = f"{article.headline}. {article.snippet}".strip()
        sentiment, score = score_financial_sentiment(combined_text)
        category = classify_news_event(combined_text, sentiment)

        llm_result = (
            self._call_openai_structured(article, related_stock, sentiment, category)
            if (use_llm and self.llm_enabled)
            else None
        )

        if llm_result is not None:
            summary_text = llm_result["summary"]
            impact_text = llm_result["potential_market_impact"]
            mode = f"llm:{self._llm_model}"
        else:
            summary_text = (
                article.snippet[:260].strip()
                if article.snippet.strip()
                else article.headline
            )
            impact_text = _extractive_impact_note(category, sentiment, related_stock)
            mode = "extractive_nlp"

        return NewsSummaryItem(
            headline=article.headline,
            source=article.source,
            published_at_utc=article.published_at_utc,
            related_stock=related_stock,
            sentiment=sentiment,
            sentiment_score=score,
            event_category=category,
            summary=summary_text,
            potential_market_impact=impact_text,
            source_reference=article.url,
            summarizer_mode=mode,
        )
