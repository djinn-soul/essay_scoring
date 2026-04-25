"""AMR similarity calculator."""

from __future__ import annotations

import io
import logging
import threading
from contextlib import redirect_stderr, redirect_stdout
from typing import TYPE_CHECKING, Callable

import amr
import smatch
from amrlib.evaluate import smatch_enhanced

from essay_scoring.amr.constants import AMRFeatureResults, NEGATION_PLACEHOLDER, build_empty_amr_results
from essay_scoring.amr.extractors import get_graph_concepts, get_named_entities, get_negations, get_root_concept, parse_amr

if TYPE_CHECKING:
    from amrlib.models.StoG import StoG

logger = logging.getLogger(__name__)
_SMATCH_LOG_LOCK = threading.Lock()


def _compute_smatch_serial(test_entries: list[str], gold_entries: list[str]) -> tuple[float, float, float]:
    """Compute smatch in-process to avoid noisy multiprocessing worker output."""

    mum_match = mum_test = mum_gold = 0
    for pair in zip(test_entries, gold_entries):
        n1, n2, n3 = smatch_enhanced.match_pair(pair)
        mum_match += n1
        mum_test += n2
        mum_gold += n3
    return smatch_enhanced.smatch.compute_f(mum_match, mum_test, mum_gold)


def _set_smatch_logs(target: io.StringIO) -> tuple[object, object, object, object]:
    """Redirect low-level AMR/smatch stderr-style globals to an in-memory target."""

    previous = (amr.ERROR_LOG, amr.DEBUG_LOG, smatch.ERROR_LOG, smatch.DEBUG_LOG)
    amr.ERROR_LOG = target
    amr.DEBUG_LOG = target
    smatch.ERROR_LOG = target
    smatch.DEBUG_LOG = target
    return previous


def _restore_smatch_logs(previous: tuple[object, object, object, object]) -> None:
    """Restore low-level AMR/smatch log globals after a redirected computation."""

    amr.ERROR_LOG, amr.DEBUG_LOG, smatch.ERROR_LOG, smatch.DEBUG_LOG = previous


class AMRSimilarityCalculator:
    """Calculate similarity metrics from parsed AMR graphs."""

    def __init__(self, stog_model: StoG) -> None:
        if not stog_model:
            msg = "A pre-loaded AMR StoG model (stog_model) is required."
            raise ValueError(msg)
        self.stog_model = stog_model
        logger.info("AMRSimilarityCalculator initialized with provided StoG model.")

    def calculate_amr_features(self, text1: str, text2: str) -> AMRFeatureResults:
        """Parse both texts to AMR and compute the implemented graph metrics."""

        results = build_empty_amr_results()
        if not self.stog_model:
            logger.error("AMR StoG model not loaded. Cannot calculate AMR features.")
            return results

        logger.info("Parsing Text 1 for AMR...")
        amr1_penman = parse_amr(self.stog_model, text1)
        logger.info("Parsing Text 2 for AMR...")
        amr2_penman = parse_amr(self.stog_model, text2)
        if not amr1_penman or not amr2_penman:
            logger.error("AMR parsing failed for one or both texts. Some features may be unavailable.")
            return results

        self._calculate_smatch(amr1_penman, amr2_penman, results)
        self._calculate_jaccard(results, "concept_jaccard", amr1_penman, amr2_penman, get_graph_concepts, "Concept")
        self._calculate_jaccard(results, "named_entity_jaccard", amr1_penman, amr2_penman, get_named_entities, "Named entity")
        self._calculate_negation_overlap(amr1_penman, amr2_penman, results)
        self._calculate_root_similarity(amr1_penman, amr2_penman, results)
        logger.info("Finished calculating implemented AMR features.")
        return results

    def _calculate_smatch(self, amr1_penman: str, amr2_penman: str, results: AMRFeatureResults) -> None:
        """Populate Smatch precision, recall, and F-score."""

        try:
            buffer = io.StringIO()
            with _SMATCH_LOG_LOCK:
                previous_logs = _set_smatch_logs(buffer)
                try:
                    with redirect_stdout(buffer), redirect_stderr(buffer):
                        precision, recall, f_score = _compute_smatch_serial([amr1_penman], [amr2_penman])
                finally:
                    _restore_smatch_logs(previous_logs)
            results["smatch_fscore"] = f_score
            results["smatch_precision"] = precision
            results["smatch_recall"] = recall
            logger.info("Smatch calculated: F=%.4f, P=%.4f, R=%.4f", f_score, precision, recall)
        except Exception:
            logger.exception("Smatch calculation failed.")

    def _calculate_jaccard(
        self,
        results: AMRFeatureResults,
        result_key: str,
        amr1_penman: str,
        amr2_penman: str,
        extractor: Callable[[str], set[str]],
        label: str,
    ) -> None:
        """Populate a set-overlap metric using Jaccard similarity."""

        try:
            left = extractor(amr1_penman)
            right = extractor(amr2_penman)
            union = len(left.union(right))
            results[result_key] = 1.0 if union == 0 and not left and not right else (len(left.intersection(right)) / union if union else 0.0)
            logger.debug("%s overlap: Set1=%d, Set2=%d, Jaccard=%.4f", label, len(left), len(right), results[result_key] or 0.0)
        except Exception:
            logger.exception("%s similarity calculation failed.", label)

    def _calculate_negation_overlap(self, amr1_penman: str, amr2_penman: str, results: AMRFeatureResults) -> None:
        """Populate the negation agreement feature."""

        try:
            negations_left = get_negations(amr1_penman)
            negations_right = get_negations(amr2_penman)
            both_have_negation = NEGATION_PLACEHOLDER in negations_left and NEGATION_PLACEHOLDER in negations_right
            neither_has_negation = NEGATION_PLACEHOLDER not in negations_left and NEGATION_PLACEHOLDER not in negations_right
            results["negation_jaccard"] = 1.0 if both_have_negation or neither_has_negation else 0.0
            logger.debug("Negation agreement: %.4f", results["negation_jaccard"] or 0.0)
        except Exception:
            logger.exception("Negation similarity calculation failed.")

    def _calculate_root_similarity(self, amr1_penman: str, amr2_penman: str, results: AMRFeatureResults) -> None:
        """Populate the root-concept equality feature."""

        try:
            root1 = get_root_concept(amr1_penman)
            root2 = get_root_concept(amr2_penman)
            results["root_similarity"] = 1.0 if root1 is not None and root1 == root2 else 0.0
            logger.debug("Root similarity: root1=%s root2=%s score=%.4f", root1, root2, results["root_similarity"] or 0.0)
        except Exception:
            logger.exception("Root similarity calculation failed.")


__all__ = ["AMRSimilarityCalculator", "_compute_smatch_serial"]
