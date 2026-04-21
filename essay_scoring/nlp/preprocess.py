"""Text preprocessing and evaluation utilities."""

from __future__ import annotations

import math
import re
import string
from collections import Counter

try:
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.tokenize import word_tokenize
except ImportError:  # pragma: no cover
    nltk_stopwords = None
    word_tokenize = None
    print("NLTK not found. Some preprocessing functions may not work as expected.")

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def eval_based_on_length(answer: str, min_length: int = 8) -> bool:
    """Return whether the answer has more than `min_length` space-separated words."""

    if not isinstance(answer, str):
        return False
    return len(answer.split(" ")) > min_length


def remove_unbalanced_repetition(
    answer: str,
    top_words_percentage: float = 0.4,
    frequency_boundary: float = 0.3,
) -> bool:
    """Return whether the most common words stay under a repetition boundary."""

    if not isinstance(answer, str) or not answer.strip():
        return False

    split_words = answer.split(" ")
    doc_len = len(split_words)

    word_counts = Counter(split_words)
    num_top_words_to_check = math.ceil(doc_len % top_words_percentage)
    sorted_frequencies = sorted(word_counts.values(), reverse=True)
    cumulative_frequency_count = 0

    for index in range(int(num_top_words_to_check) + 1):
        if index >= len(sorted_frequencies):
            break
        cumulative_frequency_count += sorted_frequencies[index]

    actual_frequency = cumulative_frequency_count / doc_len if doc_len > 0 else 0
    return actual_frequency < frequency_boundary


def eval_based_on_repetition(answer: str, percentage_threshold: float = 0.6) -> bool:
    """Return whether no individual word exceeds the allowed repetition threshold."""

    if not answer or not isinstance(answer, str):
        return False

    keywords = [word for word in answer.strip().lower().split(" ") if word]
    if not keywords:
        return True

    total_words = len(keywords)
    for count in Counter(keywords).values():
        if count / total_words > percentage_threshold:
            return False
    return True


def remove_punctuation(text: str) -> str:
    """Remove punctuation from the input string."""

    if not isinstance(text, str):
        return ""
    return text.translate(PUNCTUATION_TABLE)


def is_answer_exact_match_to_question(answer: str, question: str) -> bool:
    """Return whether the answer differs from the question text."""

    return answer != question


def get_first_unique_word_sequence(text: str) -> str:
    """Return the initial sequence of unique words until the first repeat."""

    if not isinstance(text, str):
        return ""

    found_words: list[str] = []
    for token in text.split():
        if token in found_words:
            break
        found_words.append(token)
    return " ".join(found_words)


def check_for_repeating_sequences(answer: str) -> bool:
    """Return whether the initial unique word sequence repeats in the answer."""

    if not isinstance(answer, str):
        return False

    processed_answer = remove_punctuation(answer.lower())
    initial_unique_sequence = get_first_unique_word_sequence(processed_answer)
    if not initial_unique_sequence:
        return False

    occurrences = re.findall(re.escape(initial_unique_sequence), processed_answer)
    return len(occurrences) > 1


def remove_question_from_answer_ends(answer: str, question: str) -> str:
    """Strip a question string from the start or end of an answer if present."""

    if not isinstance(answer, str) or not isinstance(question, str):
        return answer
    return answer.strip(question) if question in answer else answer


def get_unique_words_from_string(sentence: str) -> set[str]:
    """Extract unique non-stopword tokens from a sentence."""

    if not isinstance(sentence, str):
        msg = f"Expected string input for sentence, but got: {type(sentence)}"
        raise TypeError(msg)

    if nltk_stopwords is None or word_tokenize is None:
        print("NLTK stopwords or tokenizer not available. Cannot extract unique words.")
        return set()

    processed_sentence = sentence.translate(PUNCTUATION_TABLE).lower()
    tokens = word_tokenize(processed_sentence)

    try:
        current_stopwords = set(nltk_stopwords.words("english"))
    except AttributeError:
        current_stopwords = set()
    except LookupError:
        print("NLTK 'stopwords' corpus not found. Proceeding without stopword filtering.")
        current_stopwords = set()

    return {word for word in tokens if word not in current_stopwords and word.isalnum()}


def contains_sufficient_grammatical_structure(pos_tags_dict: dict[str, str]) -> bool:
    """Return whether the POS-tag dictionary contains basic grammatical markers."""

    required_grammatical_tags = {"AUX", "DET"}
    unique_tags_in_sentence = set(pos_tags_dict.values())
    print("DEBUG: Unique POS tags in sentence:", unique_tags_in_sentence)
    return any(tag in unique_tags_in_sentence for tag in required_grammatical_tags)
