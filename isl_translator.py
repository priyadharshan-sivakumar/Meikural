"""
MeiKural Hybrid ISL-to-English Grammar & Sentence Refiner
Converts raw Indian Sign Language (ISL) gloss sequences (SOV order) into
grammatical English sentences using deterministic offline rules with
optional Gemini cloud refinement.
"""

import os
import re
from typing import List, Tuple

PRONOUNS = {"i", "you", "he", "she", "we", "they", "me", "my", "your"}
TIME_WORDS = {"today", "tomorrow", "yesterday", "now", "morning", "night"}
GREETINGS = {"hello", "hi", "please", "sorry", "thank", "thanks", "yes", "no"}
WH_WORDS = {"what", "where", "when", "who", "why", "how"}
VERBS = {
    "go": ("am going", "is going", "are going"),
    "come": ("am coming", "is coming", "are coming"),
    "drink": ("am drinking", "is drinking", "are drinking"),
    "eat": ("am eating", "is eating", "are eating"),
    "help": ("am helping", "is helping", "are helping"),
    "work": ("am working", "is working", "are working"),
    "sleep": ("am sleeping", "is sleeping", "are sleeping"),
    "read": ("am reading", "is reading", "are reading"),
}
NOUN_PHRASES = {
    "school": "to school",
    "home": "home",
    "hospital": "to the hospital",
    "office": "to the office",
}


def _conjugate_be(subject: str) -> str:
    s = subject.lower()
    if s == "i":
        return "am"
    if s in {"you", "we", "they"}:
        return "are"
    return "is"


def _conjugate_progressive(verb: str, subject: str) -> str:
    forms = VERBS.get(verb.lower())
    if not forms:
        return verb
    s = subject.lower()
    if s == "i":
        return forms[0]
    if s in {"you", "we", "they"}:
        return forms[2]
    return forms[1]


def translate_gloss_offline(glosses: List[str]) -> str:
    """
    Deterministic ISL SOV-to-SVO grammar engine (~1 ms offline execution).
    """
    tokens = [g.strip().lower() for g in glosses if g and g.strip()]
    if not tokens:
        return ""

    prefix_parts = []
    wh_word = None
    core = []

    for tok in tokens:
        if tok in GREETINGS or tok in TIME_WORDS:
            prefix_parts.append(tok.capitalize())
        elif tok in WH_WORDS and wh_word is None:
            wh_word = tok
        else:
            core.append(tok)

    # Identify subject, verb, and object from remaining SOV tokens
    subject = None
    verb = None
    obj_tokens = []

    for tok in core:
        if subject is None and (tok in PRONOUNS or tok not in VERBS):
            subject = tok
        elif verb is None and tok in VERBS:
            verb = tok
        else:
            obj_tokens.append(tok)

    obj_phrase = " ".join(NOUN_PHRASES.get(t, t) for t in obj_tokens).strip()

    # Build English clause
    if wh_word:
        if subject and verb:
            be_verb = _conjugate_be(subject)
            subj_txt = "I" if subject == "i" else subject
            clause = f"{wh_word} {be_verb} {subj_txt} {verb}ing {obj_phrase}".strip()
        elif subject:
            be_verb = _conjugate_be(subject)
            subj_txt = "I" if subject == "i" else subject
            clause = f"{wh_word} {be_verb} {subj_txt} {obj_phrase}".strip()
        else:
            clause = f"{wh_word} {obj_phrase}".strip()
        clause = clause[0].upper() + clause[1:] + "?"
    elif subject and verb:
        subj_txt = "I" if subject == "i" else subject
        verb_txt = _conjugate_progressive(verb, subject)
        clause = f"{subj_txt} {verb_txt} {obj_phrase}".strip()
        clause = clause[0].upper() + clause[1:] + "."
    elif subject and obj_phrase:
        be_verb = _conjugate_be(subject)
        subj_txt = "I" if subject == "i" else subject
        article = "a " if len(obj_tokens) == 1 and obj_tokens[0] not in PRONOUNS else ""
        clause = f"{subj_txt} {be_verb} {article}{obj_phrase}".strip()
        clause = clause[0].upper() + clause[1:] + "."
    elif verb:
        clause = f"{verb.capitalize()} {obj_phrase}".strip() + "."
    elif subject:
        clause = ("I" if subject == "i" else subject.capitalize()) + "."
    else:
        clause = ""

    if prefix_parts and clause:
        lead = ", ".join(prefix_parts)
        clause_lower = clause[0].lower() + clause[1:] if not clause.startswith("I ") else clause
        return f"{lead}, {clause_lower}"
    if prefix_parts:
        return ", ".join(prefix_parts) + "."
    return clause


def translate_gloss_hybrid(glosses: List[str], use_cloud: bool = True) -> Tuple[str, str]:
    """
    Translates ISL glosses using Gemini cloud refinement when GEMINI_API_KEY
    is available, falling back automatically to deterministic offline rules.
    """
    offline_sentence = translate_gloss_offline(glosses)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not use_cloud or not api_key or not glosses:
        return offline_sentence, "offline-rules"

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = (
            "Convert this Indian Sign Language (ISL) gloss sequence into a single "
            "natural, grammatically accurate English sentence. Preserve the exact "
            "meaning without adding unstated facts. Output only the sentence.\n"
            f"Glosses: {' '.join(glosses)}"
        )
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        refined = re.sub(r"\s+", " ", (response.text or "").strip())
        if refined:
            return refined, "gemini-cloud"
    except Exception:
        pass

    return offline_sentence, "offline-rules"


if __name__ == "__main__":
    samples = [
        ["mother", "water", "drink"],
        ["today", "you", "school", "go", "where"],
        ["hello", "father", "tea", "drink"],
        ["yes", "she", "teacher"],
        ["please", "help"],
    ]
    for s in samples:
        out, tag = translate_gloss_hybrid(s, use_cloud=False)
        print(f"Gloss: {s} -> [{tag}] {out}")
