"""Standalone example runner for text analysis."""

from __future__ import annotations

from essay_scoring.models import SinglePairAnalysisInput
from essay_scoring.text_analysis.analysis import run_full_text_analysis, run_single_pair_text_analysis
from essay_scoring.text_analysis.models import FullTextAnalysisInput


def run_text_analysis_example() -> dict[str, object]:
    """Run the standalone text-analysis examples."""

    full_result, corpus_graph = run_full_text_analysis(
        FullTextAnalysisInput(
            model_answers=[
                "Education is the passport to the future.",
                "The future belongs to those who prepare for it today.",
            ],
            student_texts=[
                "Education opens doors to the future.",
                "Cooking recipes differ from studying methods.",
            ],
        ),
    )
    single_result = run_single_pair_text_analysis(
        SinglePairAnalysisInput(
            model_answer="The quick brown fox jumps over the lazy dog.",
            student_text="A fast, dark-colored fox leaps above a sleepy canine.",
        ),
        existing_graph=corpus_graph,
    )
    print("Text analysis example completed.")
    return {"full": full_result, "single": single_result, "graph": corpus_graph}


__all__ = ["run_text_analysis_example"]
