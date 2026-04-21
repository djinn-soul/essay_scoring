"""AMR parsing and graph feature extraction helpers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import penman

from essay_scoring.amr.constants import NEGATION_PLACEHOLDER

if TYPE_CHECKING:
    from amrlib.models.StoG import StoG

logger = logging.getLogger(__name__)


def parse_amr(stog_model: StoG | None, text: str) -> str | None:
    """Parse the first non-empty sentence in a text into PENMAN."""

    if not stog_model:
        logger.error("StoG model not available for AMR parsing.")
        return None
    if not text.strip():
        logger.warning("Input text for AMR parsing is empty or whitespace.")
        return None

    try:
        sentences = [sentence.strip() for sentence in text.split(".") if sentence.strip()]
        if not sentences:
            logger.warning("No sentences found after splitting input text.")
            return None
        graphs_penman = stog_model.parse_sents(sentences, add_metadata=False, disable_progress=True)
        if graphs_penman and graphs_penman[0]:
            return graphs_penman[0]
        logger.warning("AMR parsing did not yield a graph for the first sentence.")
    except Exception:
        logger.exception("AMR parsing failed for text '%s...'.", text[:50])
    return None


def get_graph_concepts(penman_graph_str: str) -> set[str]:
    """Extract instance labels and literal constants from an AMR graph."""

    concepts: set[str] = set()
    if not penman_graph_str:
        return concepts
    try:
        graph = penman.decode(penman_graph_str)
        variables = graph.variables()
        for _var, concept_label, _role in graph.instances():
            if concept_label:
                concepts.add(str(concept_label))
        for _source_var, _role, target in graph.edges():
            if target not in variables:
                concepts.add(str(target).strip('"'))
        for _source_var, _role, target in graph.attributes():
            if target not in variables:
                concepts.add(str(target).strip('"'))
    except penman.DecodeError:
        logger.exception("Penman decode failed while extracting concepts.")
    except Exception:
        logger.exception("Unexpected error while extracting AMR concepts.")
    return concepts


def get_named_entities(penman_graph_str: str) -> set[str]:
    """Extract named entities from `:wiki` and constant `:name` targets."""

    named_entities: set[str] = set()
    if not penman_graph_str:
        return named_entities
    try:
        graph = penman.decode(penman_graph_str)
        variables = graph.variables()
        for _source_var, role, target in graph.attributes():
            if role == ":wiki" and target != "-":
                named_entities.add(str(target).strip('"'))
            elif role == ":name" and target not in variables:
                named_entities.add(str(target).strip('"'))
        for _source_var, role, target in graph.edges():
            if role == ":wiki" and target != "-" and target not in variables:
                named_entities.add(str(target).strip('"'))
            elif role == ":name" and target not in variables:
                named_entities.add(str(target).strip('"'))
    except penman.DecodeError:
        logger.exception("Penman decode failed while extracting named entities.")
    except Exception:
        logger.exception("Unexpected error while extracting AMR named entities.")
    return named_entities


def get_negations(penman_graph_str: str) -> set[str]:
    """Represent graph negation as a placeholder concept."""

    if not penman_graph_str:
        return set()
    return {NEGATION_PLACEHOLDER} if ":polarity -" in penman_graph_str else set()


def get_root_concept(penman_graph_str: str) -> str | None:
    """Return the concept label of the graph's top variable."""

    if not penman_graph_str:
        return None
    try:
        graph = penman.decode(penman_graph_str)
        if graph.top is None:
            logger.warning("Graph has no designated top variable.")
            return None
        for variable, concept_label, _role in graph.instances():
            if variable == graph.top:
                return str(concept_label)
        logger.warning("Root concept not found for top variable '%s'.", graph.top)
    except penman.DecodeError:
        logger.exception("Penman decode failed while extracting the root concept.")
    except Exception:
        logger.exception("Unexpected error while extracting the AMR root concept.")
    return None


__all__ = [
    "get_graph_concepts",
    "get_named_entities",
    "get_negations",
    "get_root_concept",
    "parse_amr",
]
