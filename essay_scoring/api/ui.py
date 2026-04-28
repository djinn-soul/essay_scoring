"""Server-rendered UI routes for essay scoring."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from essay_scoring.api.dependencies import ScoreEssayService, get_score_service
from essay_scoring.api.schemas import ScoreRequest

if TYPE_CHECKING:
    from essay_scoring.models import EssayScores

UI_ROOT = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(UI_ROOT / "templates"))

router = APIRouter(include_in_schema=False)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MetricCard:
    label: str
    value: str
    raw_value: float | None = field(default=None)
    color: str = field(default="slate")
    pct: int = field(default=0)


def _format_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.2f}"


def _color(value: float | None) -> str:
    if value is None:
        return "slate"
    if value >= 0.75:
        return "emerald"
    if value >= 0.45:
        return "amber"
    return "rose"


def _pct(value: float | None) -> int:
    if value is None:
        return 0
    return min(int(round(value * 100)), 100)


def _card(label: str, value: float | None) -> MetricCard:
    return MetricCard(
        label=label,
        value=_format_score(value),
        raw_value=value,
        color=_color(value),
        pct=_pct(value),
    )


def _build_metric_cards(scores: EssayScores) -> list[MetricCard]:
    text_score = scores.text_score
    keyword_matcher = scores.keyword_matcher
    amr_scores = scores.amr_scores

    return [
        _card("Semantic", scores.semantic_score),
        _card("POS", scores.pos_score),
        _card("Keyword Coverage", keyword_matcher.keyword_coverage_score),
        _card("Vocab Cosine", keyword_matcher.vocabulary_cosine_similarity),
        _card(
            "Graph Similarity",
            text_score.graph_similarity.similarity_score if text_score.graph_similarity else None,
        ),
        _card(
            "Plagiarism Overlap",
            text_score.plagiarism_score.overlap_percentage if text_score.plagiarism_score else None,
        ),
        _card("AMR Smatch", amr_scores.smatch_fscore if amr_scores else None),
    ]


def _build_summary(scores: EssayScores) -> str:
    parts: list[str] = []

    sem = scores.semantic_score or 0.0
    if sem >= 0.85:
        parts.append("The essay captures the core meaning of the reference very closely.")
    elif sem >= 0.60:
        parts.append("The essay conveys most of the intended meaning but misses some nuances.")
    elif sem >= 0.35:
        parts.append("The essay is partially aligned with the reference — key ideas are only partly covered.")
    else:
        parts.append("The essay diverges significantly from the reference in meaning.")

    kw = scores.keyword_matcher
    if kw.keywords_from_a_count > 0:
        pct = kw.matched_keyword_count / kw.keywords_from_a_count
        if pct >= 0.85:
            parts.append(
                f"Domain vocabulary is well covered ({kw.matched_keyword_count}/{kw.keywords_from_a_count} keywords matched)."
            )
        elif pct >= 0.50:
            parts.append(
                f"Some domain terms are missing ({kw.matched_keyword_count}/{kw.keywords_from_a_count} keywords matched)."
            )
        else:
            parts.append(
                f"Many key terms are absent ({kw.matched_keyword_count}/{kw.keywords_from_a_count} keywords matched)."
            )

    pos = scores.pos_score or 0.0
    if pos == 0.0:
        parts.append("Structural pattern scoring was skipped — no proper nouns found to form NVN patterns.")
    elif pos >= 0.75:
        parts.append("Grammatical structure closely mirrors the reference.")
    else:
        parts.append("Grammatical structure differs from the reference pattern.")

    plag = scores.text_score.plagiarism_score
    if plag is not None:
        if plag.overlap_percentage >= 0.85:
            parts.append("High text overlap detected — the essay may be copied from the reference.")
        elif plag.overlap_percentage >= 0.40:
            parts.append("Moderate text overlap with the reference.")
        else:
            parts.append("The essay appears to be written in the student's own words.")

    return " ".join(parts)


@dataclass(frozen=True)
class ScoreContribution:
    label: str
    raw_value: float | None
    formatted: str
    contribution: float
    weight_pct: int


def _build_derivation(metrics: list[MetricCard]) -> list[ScoreContribution]:
    valid = [m for m in metrics if m.raw_value is not None]
    n = len(valid)
    weight = 1.0 / n if n else 0.0
    weight_pct = round(weight * 100)
    rows: list[ScoreContribution] = []
    for m in metrics:
        if m.raw_value is not None:
            rows.append(
                ScoreContribution(
                    label=m.label,
                    raw_value=m.raw_value,
                    formatted=m.value,
                    contribution=round(m.raw_value * weight, 4),
                    weight_pct=weight_pct,
                )
            )
        else:
            rows.append(
                ScoreContribution(
                    label=m.label,
                    raw_value=None,
                    formatted="N/A",
                    contribution=0.0,
                    weight_pct=0,
                )
            )
    return rows


def _overall(metrics: list[MetricCard]) -> tuple[str, str, str]:
    vals = [m.raw_value for m in metrics if m.raw_value is not None]
    if not vals:
        return "N/A", "Unavailable", "slate"
    avg = sum(vals) / len(vals)
    if avg >= 0.75:
        label, color = "Excellent", "emerald"
    elif avg >= 0.55:
        label, color = "Good", "teal"
    elif avg >= 0.35:
        label, color = "Fair", "amber"
    else:
        label, color = "Needs Work", "rose"
    return f"{avg:.2f}", label, color


def _render_score_error(request: Request, message: str) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "partials/score_error.html",
        {"message": message},
        status_code=422,
    )


@router.get("/", response_class=HTMLResponse)
def score_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "score_page.html")


@router.post("/ui/score", response_class=HTMLResponse)
def score_form(
    request: Request,
    essay: Annotated[str, Form()],
    reference: Annotated[str, Form()],
    score_service: Annotated[ScoreEssayService, Depends(get_score_service)],
) -> HTMLResponse:
    try:
        payload = ScoreRequest(essay=essay, reference=reference)
    except ValidationError:
        logger.warning("UI score request rejected: missing essay or reference text")
        return _render_score_error(request, "Both essay and reference text are required.")

    logger.info(
        "UI score request received: essay=%d chars, reference=%d chars",
        len(payload.essay),
        len(payload.reference),
    )
    scores = score_service(payload.essay, payload.reference)
    logger.info(
        "UI scoring complete: semantic=%.3f, pos=%.3f, keyword_coverage=%.3f, matched_keywords=%d/%d",
        scores.semantic_score or 0.0,
        scores.pos_score or 0.0,
        scores.keyword_matcher.keyword_coverage_score,
        scores.keyword_matcher.matched_keyword_count,
        scores.keyword_matcher.keywords_from_a_count,
    )
    metrics = _build_metric_cards(scores)
    overall_score, overall_label, overall_color = _overall(metrics)
    valid_count = sum(1 for m in metrics if m.raw_value is not None)
    derivation = _build_derivation(metrics)
    summary = _build_summary(scores)
    score_payload = json.dumps(scores.model_dump(mode="json"), indent=2)

    return templates.TemplateResponse(
        request,
        "partials/score_result.html",
        {
            "score_payload": score_payload,
            "scores": scores,
            "metrics": metrics,
            "overall_score": overall_score,
            "overall_label": overall_label,
            "overall_color": overall_color,
            "valid_metric_count": valid_count,
            "derivation": derivation,
            "summary": summary,
        },
    )
