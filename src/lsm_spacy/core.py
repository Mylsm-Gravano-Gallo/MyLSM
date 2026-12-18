"""
Language Style Matching (LSM) computation over dialogue transcripts,
using Stanza for morphosyntactic analysis.

Every category is defined with one Universal Dependencies rule (UPOS tag
plus morphological features), with no word lists, and the rules are the
same for every language. Adding a language only requires a Stanza model
that produces UD tags and features: add it to MODELS below.
"""

import os
from collections import defaultdict
from typing import Optional

import stanza

# ==========================================
# MODELS (one per language, loaded lazily and cached)
# ==========================================

# Language code -> Stanza package. Models are downloaded on first use to
# ~/stanza_resources, or to the folder in the STANZA_RESOURCES_DIR
# environment variable.
MODELS = {
    "es": "default",
    "en": "default",
    "de": "default",
    "pt": "default",
    # [ADD A NEW LANGUAGE HERE], e.g. "it": "default",
}

# Tokenization, multi-word token expansion (e.g. Spanish "del" -> "de el")
# and UPOS tags with morphological features. No parsing: in UD, negation
# is marked in the features.
PROCESSORS = "tokenize,mwt,pos"

_LOADED = {}


def _get_model(lang: str):
    """Loads the Stanza pipeline for the requested language, caching it so
    it isn't reloaded on every call."""
    if lang not in MODELS:
        raise ValueError(f"No model configured for language '{lang}'.")
    if lang not in _LOADED:
        options = {}
        if os.environ.get("STANZA_RESOURCES_DIR"):
            options["dir"] = os.environ["STANZA_RESOURCES_DIR"]
        _LOADED[lang] = stanza.Pipeline(
            lang, package=MODELS[lang], processors=PROCESSORS,
            download_method=stanza.DownloadMethod.REUSE_RESOURCES,
            logging_level="WARN", **options,
        )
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

# Plain UPOS tag -> category.
UPOS_CATEGORIES = {
    "ADP": "prep",
    "ADV": "adverb",
    "AUX": "auxverb",
    "CCONJ": "conj",
    "SCONJ": "conj",
}


def features(word) -> dict:
    """Morphological features of a Stanza word, as {feature: set of values}."""
    feats = {}
    for pair in (word.feats or "").split("|"):
        if "=" in pair:
            name, values = pair.split("=", 1)
            feats[name] = set(values.split(","))
    return feats


def category(word) -> Optional[str]:
    """LSM category of a Stanza word, or None. The rules, in order:

    negate   Polarity=Neg or PronType=Neg
    ppron    PRON or DET with PronType=Prs (possessives included), except
             3rd-person neuter ones (personal pronouns refer to people)
    ipron    any other PRON, and demonstrative DET (PronType=Dem)
    article  DET with PronType=Art
    prep     ADP
    adverb   ADV
    auxverb  AUX
    conj     CCONJ or SCONJ
    """
    f = features(word)
    pron_type = f.get("PronType", set())
    if "Neg" in f.get("Polarity", set()) or "Neg" in pron_type:
        return "negate"
    neuter_3rd = "3" in f.get("Person", set()) and "Neut" in f.get("Gender", set())
    if word.upos in ("PRON", "DET") and "Prs" in pron_type and not neuter_3rd:
        return "ppron"
    if word.upos == "PRON":
        return "ipron"
    if word.upos == "DET":
        if "Art" in pron_type:
            return "article"
        return "ipron" if "Dem" in pron_type else None
    return UPOS_CATEGORIES.get(word.upos)


def _count_doc(doc):
    counts = defaultdict(int)
    total_words = 0
    for word in doc.iter_words():
        if word.upos == "PUNCT":
            continue
        total_words += 1
        c = category(word)
        if c:
            counts[c] += 1
    return counts, total_words


def count_categories_many(texts: list[str], lang: str = "es") -> list:
    """
    Like count_categories, for many texts at once (much faster). Each text
    is analyzed on its own. Returns one (count_per_category, word_count)
    per text, in order.
    """
    results = [(defaultdict(int), 0) for _ in texts]
    pending = [i for i, t in enumerate(texts) if t.strip()]
    if pending:
        docs = _get_model(lang).bulk_process([stanza.Document([], text=texts[i]) for i in pending])
        for i, doc in zip(pending, docs):
            results[i] = _count_doc(doc)
    return results


def count_categories(text: str, lang: str = "es"):
    """
    Analyzes a text and returns (count_per_category, word_count). Words
    are the UD syntactic words except punctuation: a contraction such as
    Spanish "del" (de + el) counts as two.
    """
    return count_categories_many([text], lang=lang)[0]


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

    # 1. Analyze every turn (each on its own) and group the counts by speaker
    turns = [line.split(":", 1) for line in conversation if ":" in line]
    texts = [text.strip() for _, text in turns]
    for (speaker, _), (counts, wc) in zip(turns, count_categories_many(texts, lang=lang)):
        speaker = speaker.strip()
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
