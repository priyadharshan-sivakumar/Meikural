from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    name: str
    native_name: str
    bcp47: str


@dataclass(frozen=True)
class AdapterResult:
    text: str
    lang: str
    bcp47: str
    mode: str
    is_question: bool


SUPPORTED_LANGUAGES: dict[str, LanguageSpec] = {
    "en": LanguageSpec(code="en", name="English", native_name="English", bcp47="en-IN"),
    "ta": LanguageSpec(code="ta", name="Tamil", native_name="தமிழ்", bcp47="ta-IN"),
    "hi": LanguageSpec(code="hi", name="Hindi", native_name="हिन्दी", bcp47="hi-IN"),
}

_WH_WORDS = {"what", "where"}
_VERBS = {"drink", "eat", "go", "help", "sit"}

# Tamil lexicon covering all 28 V5 ISL classes (+ optional "i")
TAMIL_LEXICON: dict[str, str] = {
    "i": "நான்",
    "you": "நீங்கள்",
    "he": "அவன்",
    "she": "அவள்",
    "father": "அப்பா",
    "mother": "அம்மா",
    "sister": "சகோதரி",
    "friend": "நண்பர்",
    "student": "மாணவர்",
    "teacher": "ஆசிரியர்",
    "school": "பள்ளி",
    "market": "சந்தை",
    "hospital": "மருத்துவமனை",
    "food": "உணவு",
    "water": "தண்ணீர்",
    "tea": "தேநீர்",
    "today": "இன்று",
    "drink": "குடி",
    "eat": "சாப்பிடு",
    "go": "போ",
    "help": "உதவு",
    "sit": "உட்கார்",
    "hello": "வணக்கம்",
    "please": "தயவுசெய்து",
    "thank you": "நன்றி",
    "yes": "ஆம்",
    "no": "இல்லை",
    "what": "என்ன",
    "where": "எங்கே",
}

_TAMIL_SUBJECT_KEY: dict[str, str] = {
    "i": "i",
    "you": "you",
    "he": "he",
    "she": "she",
    "sister": "she",
    "father": "hon",
    "mother": "hon",
    "teacher": "hon",
    "friend": "hon",
    "student": "hon",
}

_TAMIL_VERB_FORMS: dict[str, dict[str, str]] = {
    "drink": {
        "i": "குடிக்கிறேன்",
        "you": "குடிக்கிறீர்கள்",
        "he": "குடிக்கிறான்",
        "she": "குடிக்கிறாள்",
        "hon": "குடிக்கிறார்கள்",
        "imp": "குடியுங்கள்",
    },
    "eat": {
        "i": "சாப்பிடுகிறேன்",
        "you": "சாப்பிடுகிறீர்கள்",
        "he": "சாப்பிடுகிறான்",
        "she": "சாப்பிடுகிறாள்",
        "hon": "சாப்பிடுகிறார்கள்",
        "imp": "சாப்பிடுங்கள்",
    },
    "go": {
        "i": "போகிறேன்",
        "you": "போகிறீர்கள்",
        "he": "போகிறான்",
        "she": "போகிறாள்",
        "hon": "போகிறார்கள்",
        "imp": "போங்கள்",
    },
    "help": {
        "i": "உதவுகிறேன்",
        "you": "உதவுகிறீர்கள்",
        "he": "உதவுகிறான்",
        "she": "உதவுகிறாள்",
        "hon": "உதவுகிறார்கள்",
        "imp": "உதவுங்கள்",
    },
    "sit": {
        "i": "உட்காருகிறேன்",
        "you": "உட்காருகிறீர்கள்",
        "he": "உட்காருகிறான்",
        "she": "உட்காருகிறாள்",
        "hon": "உட்காருகிறார்கள்",
        "imp": "உட்காருங்கள்",
    },
}

_TAMIL_DATIVE_PLACES: dict[str, str] = {
    "school": "பள்ளிக்கு",
    "market": "சந்தைக்கு",
    "hospital": "மருத்துவமனைக்கு",
}

# Hindi lexicon covering all 28 V5 ISL classes (+ optional "i")
HINDI_LEXICON: dict[str, str] = {
    "i": "मैं",
    "you": "आप",
    "he": "वह",
    "she": "वह",
    "father": "पिता",
    "mother": "माँ",
    "sister": "बहन",
    "friend": "दोस्त",
    "student": "छात्र",
    "teacher": "शिक्षक",
    "school": "स्कूल",
    "market": "बाज़ार",
    "hospital": "अस्पताल",
    "food": "खाना",
    "water": "पानी",
    "tea": "चाय",
    "today": "आज",
    "drink": "पी",
    "eat": "खा",
    "go": "जा",
    "help": "मदद कर",
    "sit": "बैठ",
    "hello": "नमस्ते",
    "please": "कृपया",
    "thank you": "धन्यवाद",
    "yes": "हाँ",
    "no": "नहीं",
    "what": "क्या",
    "where": "कहाँ",
}

_HINDI_SUBJECT_KEY: dict[str, str] = {
    "i": "i",
    "you": "you",
    "he": "he",
    "she": "she",
    "sister": "she",
    "friend": "he",
    "student": "he",
    "father": "hon_m",
    "teacher": "hon_m",
    "mother": "hon_f",
}

_HINDI_AUX: dict[str, str] = {
    "i": "रहा हूँ",
    "you": "रहे हैं",
    "he": "रहा है",
    "she": "रही है",
    "hon_m": "रहे हैं",
    "hon_f": "रही हैं",
}

_HINDI_IMPERATIVE: dict[str, str] = {
    "drink": "पीजिए",
    "eat": "खाइए",
    "go": "जाइए",
    "help": "मदद कीजिए",
    "sit": "बैठिए",
}


def _apply_punctuation(text: str, punctuation: str, is_question: bool) -> str:
    cleaned = text.strip().rstrip(".?!")
    if not cleaned:
        return ""
    final_punct = "?" if (is_question and punctuation == ".") else punctuation
    return f"{cleaned}{final_punct}"


def _translate_sov(tokens: list[str], lang: str) -> str:
    if lang == "ta":
        lexicon = TAMIL_LEXICON
        subj_map = _TAMIL_SUBJECT_KEY
    else:
        lexicon = HINDI_LEXICON
        subj_map = _HINDI_SUBJECT_KEY

    subject = next((t for t in tokens if t in subj_map), None)
    has_go = "go" in tokens
    out: list[str] = []

    for tok in tokens:
        if tok in _VERBS:
            if lang == "ta":
                form_key = subj_map[subject] if subject else "imp"
                out.append(_TAMIL_VERB_FORMS[tok][form_key])
            else:
                if subject:
                    out.append(f"{HINDI_LEXICON[tok]} {_HINDI_AUX[subj_map[subject]]}")
                else:
                    out.append(_HINDI_IMPERATIVE[tok])
        elif lang == "ta" and has_go and tok in _TAMIL_DATIVE_PLACES:
            out.append(_TAMIL_DATIVE_PLACES[tok])
        else:
            out.append(lexicon.get(tok, tok))

    return " ".join(out)


def translate_gloss_multilingual(
    glosses: Sequence[str],
    lang: str = "en",
    punctuation: str = ".",
) -> AdapterResult:
    """Translate ISL gloss tokens offline into English (en), Tamil (ta), or Hindi (hi)."""
    if lang not in SUPPORTED_LANGUAGES:
        supported = ", ".join(SUPPORTED_LANGUAGES)
        raise ValueError(f"Unsupported language '{lang}'. Choose one of: {supported}.")

    spec = SUPPORTED_LANGUAGES[lang]
    tokens = [str(g).strip().lower() for g in glosses if str(g).strip()]
    is_question = any(t in _WH_WORDS for t in tokens)

    if not tokens:
        return AdapterResult(text="", lang=lang, bcp47=spec.bcp47, mode="offline", is_question=False)

    if lang == "en":
        from isl_translator import translate_gloss_offline

        raw_text = translate_gloss_offline(tokens)
        text = _apply_punctuation(raw_text, punctuation=punctuation, is_question=is_question)
        return AdapterResult(
            text=text,
            lang=lang,
            bcp47=spec.bcp47,
            mode="offline-en",
            is_question=is_question,
        )

    raw_text = _translate_sov(tokens, lang=lang)
    text = _apply_punctuation(raw_text, punctuation=punctuation, is_question=is_question)
    return AdapterResult(
        text=text,
        lang=lang,
        bcp47=spec.bcp47,
        mode=f"offline-sov-{lang}",
        is_question=is_question,
    )
