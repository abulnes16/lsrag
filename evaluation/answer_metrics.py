"""Deterministic answer-quality metrics.

Exact match and token F1 follow the SQuAD evaluation script (lowercase, drop
ASCII punctuation, drop articles, collapse whitespace), with two changes
required by this project:

* text is normalized to NFC first, and diacritics are kept;
* Spanish articles can be dropped together with the English ones.

ROUGE-L is the Lin (2004) F1 of the longest common subsequence. Tokens are
lowercase Unicode alphanumeric runs, so accents stay inside the token. That
differs from the ASCII ``[a-z0-9]`` tokenizer used by the ``rouge-score``
package, which deletes characters such as ``ñ``.

Multiple reference answers contribute the maximum score, not the mean.
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from typing import Mapping, Sequence

ENGLISH_ARTICLES = frozenset({"a", "an", "the"})
SPANISH_ARTICLES = frozenset({"el", "la", "los", "las", "un", "una", "unos", "unas"})

# A trailing LightRAG references section. The stored answers use ### most of
# the time and #### (occasionally # or ######) when the model restates the
# prompt's references heading. The block starts at the first such heading and
# runs through the end of the answer.
_REFERENCES_HEADING = re.compile(
    r"^[ \t]*#{1,6}[ \t]*references\b[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)

METRIC_KEYS = (
    "exact_match_raw",
    "exact_match_stripped",
    "token_f1_raw",
    "token_f1_stripped",
    "rouge_l_raw",
    "rouge_l_stripped",
    "words_raw",
    "words_stripped",
)


def normalize_answer(text: str, *, drop_spanish_articles: bool = False) -> str:
    """Return the SQuAD-normalized form of ``text``.

    Articles are removed only as whole tokens after punctuation stripping, so
    ``theater`` and ``ellos`` stay intact. Spanish articles are removed only
    when ``drop_spanish_articles`` is set, and then in addition to the English
    set. ``lo`` is not an article here.
    """
    normalized = unicodedata.normalize("NFC", "" if text is None else str(text))
    normalized = normalized.lower()
    normalized = "".join(ch for ch in normalized if ch not in string.punctuation)
    articles = ENGLISH_ARTICLES
    if drop_spanish_articles:
        articles = ENGLISH_ARTICLES | SPANISH_ARTICLES
    return " ".join(token for token in normalized.split() if token not in articles)


def _as_references(references: str | Sequence[str]) -> list[str]:
    if isinstance(references, str) or references is None:
        return ["" if references is None else references]
    refs = list(references)
    if not refs:
        raise ValueError("references must contain at least one answer")
    return ["" if ref is None else str(ref) for ref in refs]


def exact_match(
    prediction: str,
    references: str | Sequence[str],
    *,
    drop_spanish_articles: bool = False,
) -> float:
    """1.0 when the normalized prediction equals any normalized reference."""
    pred = normalize_answer(prediction, drop_spanish_articles=drop_spanish_articles)
    for reference in _as_references(references):
        if pred == normalize_answer(reference, drop_spanish_articles=drop_spanish_articles):
            return 1.0
    return 0.0


def _token_f1_from_tokens(prediction: list[str], reference: list[str]) -> float:
    if not prediction or not reference:
        # SQuAD: if either side is empty, the score is 1 only when both are.
        return float(prediction == reference)
    common = Counter(prediction) & Counter(reference)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction)
    recall = overlap / len(reference)
    return 2 * precision * recall / (precision + recall)


def token_f1(
    prediction: str,
    references: str | Sequence[str],
    *,
    drop_spanish_articles: bool = False,
) -> float:
    """SQuAD token-overlap F1. The maximum over references is returned."""
    pred_tokens = normalize_answer(
        prediction, drop_spanish_articles=drop_spanish_articles
    ).split()
    best = 0.0
    for reference in _as_references(references):
        ref_tokens = normalize_answer(
            reference, drop_spanish_articles=drop_spanish_articles
        ).split()
        best = max(best, _token_f1_from_tokens(pred_tokens, ref_tokens))
    return best


def rouge_tokens(text: str) -> list[str]:
    """Lowercase NFC tokens of Unicode letters and digits.

    Any other character, including hyphen and apostrophe, is a separator.
    Diacritics that belong to a letter (``é``, ``ñ``) stay in the token.
    """
    normalized = unicodedata.normalize("NFC", "" if text is None else str(text)).lower()
    tokens: list[str] = []
    buffer: list[str] = []
    for char in normalized:
        if char.isalnum():
            buffer.append(char)
        elif buffer:
            tokens.append("".join(buffer))
            buffer = []
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def _lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    """Length of the longest common subsequence. Symmetric in its inputs."""
    if not left or not right:
        return 0
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def _rouge_l_from_tokens(prediction: Sequence[str], reference: Sequence[str]) -> float:
    if not prediction or not reference:
        return 0.0
    matches = _lcs_length(prediction, reference)
    if matches == 0:
        return 0.0
    precision = matches / len(prediction)
    recall = matches / len(reference)
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(prediction: str, references: str | Sequence[str]) -> float:
    """ROUGE-L F1. The maximum over references is returned.

    An empty prediction or an empty reference scores 0, including when both
    are empty. That follows ROUGE, and it differs from SQuAD F1, which scores
    two empty strings as 1.
    """
    pred_tokens = rouge_tokens(prediction)
    best = 0.0
    for reference in _as_references(references):
        best = max(best, _rouge_l_from_tokens(pred_tokens, rouge_tokens(reference)))
    return best


def _with_unix_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def has_references_block(answer: str) -> bool:
    """True when ``answer`` contains a markdown References heading."""
    text = _with_unix_newlines("" if answer is None else str(answer))
    return _REFERENCES_HEADING.search(text) is not None


def strip_references_block(answer: str) -> str:
    """Drop a trailing markdown References section.

    The original string is returned unchanged when there is no such heading,
    including its newline style. When a heading is present, the result is the
    text before the first heading, with trailing whitespace removed.
    """
    text = "" if answer is None else str(answer)
    normalized = _with_unix_newlines(text)
    match = _REFERENCES_HEADING.search(normalized)
    if match is None:
        return text
    return normalized[: match.start()].rstrip()


def word_count(text: str) -> int:
    """Whitespace-separated word count."""
    return len(("" if text is None else str(text)).split())


def is_failed_answer(answer: str) -> bool:
    """True for an empty answer or one the runners marked with ``ERROR:``.

    Matching is on the raw answer, before the references block is removed.
    ``ERROR:`` must be the start of the text (leading whitespace aside); a
    later mention does not count. The comparison is case-sensitive because
    the runners write the prefix in uppercase.
    """
    if answer is None:
        return True
    text = str(answer)
    if text.strip() == "":
        return True
    return text.lstrip().startswith("ERROR:")


def failure_reason(answer: str) -> str | None:
    """``empty``, ``error``, or None when the answer can be scored."""
    if not is_failed_answer(answer):
        return None
    if answer is None or str(answer).strip() == "":
        return "empty"
    return "error"


def score_answer(
    answer: str,
    references: str | Sequence[str],
    *,
    drop_spanish_articles: bool = False,
) -> dict[str, float]:
    """Score one answer on the raw text and with the references block removed.

    This function does not apply the failed-run policy. Callers that aggregate
    experiment files must skip answers for which :func:`is_failed_answer` is
    true, instead of recording these scores as zero.
    """
    raw = "" if answer is None else str(answer)
    stripped = strip_references_block(raw)
    keyword = {"drop_spanish_articles": drop_spanish_articles}
    return {
        "exact_match_raw": exact_match(raw, references, **keyword),
        "exact_match_stripped": exact_match(stripped, references, **keyword),
        "token_f1_raw": token_f1(raw, references, **keyword),
        "token_f1_stripped": token_f1(stripped, references, **keyword),
        "rouge_l_raw": rouge_l_f1(raw, references),
        "rouge_l_stripped": rouge_l_f1(stripped, references),
        "words_raw": float(word_count(raw)),
        "words_stripped": float(word_count(stripped)),
    }


def empty_metrics() -> dict[str, None]:
    """Metric map for a run that must not be scored."""
    return {key: None for key in METRIC_KEYS}


def mean_metrics(metric_rows: Sequence[Mapping[str, float]]) -> dict[str, float | None]:
    """Mean of each metric. An empty group yields None, never zero."""
    means: dict[str, float | None] = {}
    for key in METRIC_KEYS:
        values = [float(row[key]) for row in metric_rows]
        means[key] = sum(values) / len(values) if values else None
    return means
