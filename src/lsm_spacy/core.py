"""
Language Style Matching (LSM) computation over dialogue transcripts,
using spaCy for morphosyntactic analysis.

Every category is defined with one Universal Dependencies rule (UPOS tag
plus morphological features), with no word lists, and the rules are the
same for every language. Adding a language only requires a spaCy model
that produces UD tags and features: add it to MODELS below.
"""

from collections import defaultdict
from typing import Optional


import spacy

# ==========================================
# MODELS (one per language, loaded lazily and cached)
# ==========================================

MODELS = {
    "es": "es_core_news_md",
    "en": "en_core_web_md",
    "de": "de_core_news_md",
    "pt": "pt_core_news_md",
    # [ADD A NEW LANGUAGE HERE], e.g. "it": "it_core_news_md",
}

_LOADED = {}


def _get_model(lang: str):
    """Loads the spaCy model for the requested language, caching it so it
    isn't reloaded on every call."""
    if lang not in MODELS:
        raise ValueError(f"No model configured for language '{lang}'.")
    if lang not in _LOADED:
        _LOADED[lang] = spacy.load(MODELS[lang])
    return _LOADED[lang]


def supported_languages() -> list[str]:
    """List of currently supported language codes."""
    return list(MODELS)


# ==========================================
# CATEGORIES
# ==========================================

CATEGORIES = [
    "ppron",    # personal pronouns
    "ipron",    # impersonal/indefinite pronouns
    "article",  # articles
    "prep",     # prepositions
    "negate",   # negations
    "adverb",   # adverbs
    "auxverb",  # auxiliary verbs
    "conj",     # conjunctions
]

# Negation dependency labels of spaCy's parsers (not part of UD): "neg" in
# English, "ng" in German. They catch negations the morphology misses
# (e.g. German "nicht").
NEGATION_DEPS = ("neg", "ng")

# Plain UPOS tag -> category.
UPOS_CATEGORIES = {
    "ADP": "prep",
    "ADV": "adverb",
    "AUX": "auxverb",
    "CCONJ": "conj",
    "SCONJ": "conj",
}


def category(t) -> Optional[str]:
    """LSM category of a spaCy token, or None. The rules, in order:

    negate   Polarity=Neg, PronType=Neg, or a negation dependency
    ppron    PRON or DET with PronType=Prs (possessives included), except
             3rd-person neuter ones (personal pronouns refer to people)
    ipron    any other PRON, and demonstrative DET (PronType=Dem)
    article  DET with PronType=Art
    prep     ADP
    adverb   ADV
    auxverb  AUX
    conj     CCONJ or SCONJ
    """
    pron_type = t.morph.get("PronType")
    if "Neg" in t.morph.get("Polarity") or "Neg" in pron_type or t.dep_ in NEGATION_DEPS:
        return "negate"
    neuter_3rd = "3" in t.morph.get("Person") and "Neut" in t.morph.get("Gender")
    if t.pos_ in ("PRON", "DET") and "Prs" in pron_type and not neuter_3rd:
        return "ppron"
    if t.pos_ == "PRON":
        return "ipron"
    if t.pos_ == "DET":
        if "Art" in pron_type:
            return "article"
        return "ipron" if "Dem" in pron_type else None
    return UPOS_CATEGORIES.get(t.pos_)


def count_categories(text: str, lang: str = "es"):
    """
    Analyzes a text and returns (count_per_category, word_count). Words
    are all tokens except punctuation and whitespace.
    """
    counts = defaultdict(int)
    total_words = 0
    for t in _get_model(lang)(text):
        if t.is_punct or t.is_space:
            continue
        total_words += 1
        c = category(t)
        if c:
            counts[c] += 1
    return counts, total_words


# ==========================================
# MAIN LSM COMPUTATION
# ==========================================

def calculate_lsm(conversation: list[str], lang: str = "es", min_words: int = 20) -> Optional[float]:
    """
    Takes a list of strings ["SPEAKER_A: text", "SPEAKER_B: text"] and
    computes the LSM metric for the specified language ('es', 'en', 'de', or 'pt').

    Returns None (not a float) when the LSM value is undefined: if there
    are fewer than 2 speakers, or if either of the two main speakers has
    fewer than min_words words.
    """
    speaker_data = defaultdict(lambda: defaultdict(int))
    speaker_word_count = defaultdict(int)

    # 1. Group all the text by speaker
    for line in conversation:
        if ":" not in line:
            continue
        speaker, text = line.split(":", 1)
        speaker = speaker.strip()

        counts, wc = count_categories(text.strip(), lang=lang)
        for cat, val in counts.items():
            speaker_data[speaker][cat] += val
        speaker_word_count[speaker] += wc

    # 2. Check that there are at least 2 speakers
    speaker_ids = list(speaker_data.keys())
    if len(speaker_ids) < 2:
        return None

    p1, p2 = speaker_ids[0], speaker_ids[1]

    # With fewer than min_words words, the percentages are too unreliable
    # (and with none, they would be 0/0).
    if (speaker_word_count[p1] < min_words or
        speaker_word_count[p2] < min_words):
        return None

    # 3. Compute percentages and LSM
    lsm_scores = []

    for c in CATEGORIES:
        pct1 = (speaker_data[p1][c] / speaker_word_count[p1]) * 100
        pct2 = (speaker_data[p2][c] / speaker_word_count[p2]) * 100

        score = 1 - (abs(pct1 - pct2) / (pct1 + pct2 + 0.0001))
        lsm_scores.append(score)

    return sum(lsm_scores) / len(lsm_scores)


if __name__ == "__main__":

    dialogue_es = [
        "A: Creo que no vamos a poder ir hoy porque está complicado.",
        "B: Sí, creo que no vamos a poder ir hoy, está bastante complicado."
    ]
    print("LSM Spanish:", calculate_lsm(dialogue_es, lang="es"))

    dialogue_en = [
        "A: I do not think we can go today because it is complicated.",
        "B: Yes I think we cannot go today it is quite complicated."
    ]
    print("LSM English:", calculate_lsm(dialogue_en, lang="en"))
