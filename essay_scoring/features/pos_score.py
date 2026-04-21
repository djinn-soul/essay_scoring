"""Calculate POS-pattern overlap between texts."""

from __future__ import annotations

from timeit import default_timer as timer

import nltk

from essay_scoring.config import spacy_model

nlp = spacy_model
SIMILARITY_THRESHOLD = 0.3
TRIPLET_LENGTH = 3
DUPLET_LENGTH = 2


def extract_pos_combinations(text: str) -> list[list[str]]:
    """Tokenize text into sentences and extract supported POS combinations."""

    if not nlp:
        print("SpaCy model ('nlp') not available. POS combination extraction skipped.")
        return []

    lower_text = text.lower()
    try:
        sentences = nltk.sent_tokenize(lower_text)
    except Exception as exc:
        print(f"NLTK sentence tokenization error: {exc}. Falling back to splitting by periods.")
        sentences = [sentence.strip() for sentence in lower_text.split(".") if sentence.strip()]

    return pos_combinations(sentences)


def pos_combinations(sentences: list[str]) -> list[list[str]]:
    """Extract duplets and triplets from spaCy-tagged sentences."""

    combinations: list[list[str]] = []
    for sentence_text in sentences:
        doc = nlp(sentence_text)  # type: ignore[misc]
        proper_nouns: set[str] = set()
        verbs: set[str] = set()
        nouns: set[str] = set()

        for token in doc:
            if token.pos_ == "PROPN":
                proper_nouns.add(token.text)
            elif token.pos_ == "VERB":
                verbs.add(token.text)
            elif token.pos_ == "NOUN":
                nouns.add(token.text)

        if proper_nouns and verbs and not nouns:
            combinations.extend([[proper_noun, verb] for proper_noun in proper_nouns for verb in verbs])
        elif proper_nouns and nouns and not verbs:
            combinations.extend([[proper_noun, noun] for proper_noun in proper_nouns for noun in nouns])
        elif proper_nouns and verbs and nouns:
            combinations.extend(
                [[proper_noun, verb, noun] for proper_noun in proper_nouns for verb in verbs for noun in nouns],
            )

    return combinations


def match_triplet(triplet_a: tuple[str, str, str], triplet_b: tuple[str, str, str]) -> bool:
    """Compare two triplets by exact text or spaCy similarity."""

    pronoun_a, verb_a, noun_a = triplet_a
    pronoun_b, verb_b, noun_b = triplet_b
    if pronoun_a == pronoun_b and verb_a == verb_b and noun_a == noun_b:
        return True

    try:
        sim_verb = nlp(verb_a).similarity(nlp(verb_b))
        sim_noun = nlp(noun_a).similarity(nlp(noun_b))
    except Exception:
        return False

    return pronoun_a == pronoun_b and sim_verb > SIMILARITY_THRESHOLD and sim_noun > SIMILARITY_THRESHOLD


def match_duplet(elem1_a: str, elem2_a: str, elem1_b: str, elem2_b: str) -> bool:
    """Compare two duplets by exact text or spaCy similarity."""

    if elem1_a == elem1_b and elem2_a == elem2_b:
        return True

    try:
        sim_second = nlp(elem2_a).similarity(nlp(elem2_b))
    except Exception:
        return False

    return elem1_a == elem1_b and sim_second > SIMILARITY_THRESHOLD


def _match_triplet_with_logging(model_combo: list[str], cand_combo: list[str], i: int, j: int) -> bool:
    """Log triplet similarity and delegate to `match_triplet`."""

    pronoun_m, verb_m, noun_m = model_combo
    pronoun_c, verb_c, noun_c = cand_combo
    try:
        sim_verb = nlp(verb_m).similarity(nlp(verb_c)) if nlp else 0.0
        sim_noun = nlp(noun_m).similarity(nlp(noun_c)) if nlp else 0.0
    except Exception:
        sim_verb = sim_noun = 0.0
    print(f"[Triplet] Model combo {i} vs Cand combo {j} -> VerbSim={sim_verb:.3f}, NounSim={sim_noun:.3f}")
    return match_triplet((pronoun_m, verb_m, noun_m), (pronoun_c, verb_c, noun_c))


def _match_duplet_with_logging(model_combo: list[str], cand_combo: list[str], i: int, j: int) -> bool:
    """Log duplet similarity and delegate to `match_duplet`."""

    elem1_m, elem2_m = model_combo
    elem1_c, elem2_c = cand_combo
    try:
        sim_second = nlp(elem2_m).similarity(nlp(elem2_c)) if nlp else 0.0
    except Exception:
        sim_second = 0.0
    print(f"[Duplet]  Model combo {i} vs Cand combo {j} -> SecondElSim={sim_second:.3f}")
    return match_duplet(elem1_m, elem2_m, elem1_c, elem2_c)


def calculate_pos_overlap(model_list: list[list[str]], cand_list: list[list[str]]) -> float:
    """Return the fraction of model combinations matched in the candidate list."""

    if not model_list or not cand_list:
        return 0.0

    matched_model_combos = 0
    for index_model, model_combo in enumerate(model_list):
        for index_candidate, cand_combo in enumerate(cand_list):
            if (
                len(model_combo) == TRIPLET_LENGTH
                and len(cand_combo) == TRIPLET_LENGTH
                and _match_triplet_with_logging(model_combo, cand_combo, index_model, index_candidate)
            ) or (
                len(model_combo) == DUPLET_LENGTH
                and len(cand_combo) == DUPLET_LENGTH
                and _match_duplet_with_logging(model_combo, cand_combo, index_model, index_candidate)
            ):
                matched_model_combos += 1
                break
    return matched_model_combos / len(model_list)


def score_pos(model_text: str, candidate_text: str) -> float:
    """Score two texts by POS-pattern overlap."""

    start = timer()
    print("Extracting POS combinations...")
    model_combos = extract_pos_combinations(model_text)
    cand_combos = extract_pos_combinations(candidate_text)
    print("Calculating POS overlap and logging each comparison...")
    score = calculate_pos_overlap(model_combos, cand_combos)
    print(f"POS score computed in {timer() - start:.4f}s -> final score={score:.3f}")
    return score
