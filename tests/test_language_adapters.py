import pytest

from language_adapters import (
    HINDI_LEXICON,
    SUPPORTED_LANGUAGES,
    TAMIL_LEXICON,
    translate_gloss_multilingual,
)

V4_27_CLASSES = {
    "drink", "eat", "father", "food", "friend", "go", "he", "hello", "help",
    "market", "mother", "no", "please", "school", "she", "sister", "sit",
    "student", "tea", "teacher", "thank you", "today", "water", "what",
    "where", "yes", "you",
}


V5_28_CLASSES = V4_27_CLASSES | {"hospital"}


def test_lexicons_cover_all_28_v5_classes():
    assert V5_28_CLASSES.issubset(TAMIL_LEXICON.keys())
    assert V5_28_CLASSES.issubset(HINDI_LEXICON.keys())


def test_hospital_tamil_dative_and_hindi_sov():
    ta = translate_gloss_multilingual(["mother", "hospital", "go"], lang="ta")
    assert ta.text == (
        "அம்மா "
        "மருத்துவமனைக்கு "
        "போகிறார்கள்."
    )
    hi = translate_gloss_multilingual(["he", "hospital", "go"], lang="hi")
    assert hi.text == "वह अस्पताल जा रहा है."


def test_tamil_sov_statements_and_questions():
    res = translate_gloss_multilingual(["you", "water", "drink"], lang="ta")
    assert res.text == "நீங்கள் தண்ணீர் குடிக்கிறீர்கள்."
    assert res.bcp47 == "ta-IN"

    q = translate_gloss_multilingual(["you", "where", "go"], lang="ta")
    assert q.text == "நீங்கள் எங்கே போகிறீர்கள்?"
    assert q.is_question is True

    dative = translate_gloss_multilingual(["mother", "market", "go"], lang="ta")
    assert dative.text == "அம்மா சந்தைக்கு போகிறார்கள்."


def test_hindi_sov_statements_and_imperative():
    res = translate_gloss_multilingual(["she", "tea", "drink"], lang="hi")
    assert res.text == "वह चाय पी रही है."
    assert res.bcp47 == "hi-IN"

    hon = translate_gloss_multilingual(["mother", "food", "eat"], lang="hi")
    assert hon.text == "माँ खाना खा रही हैं."

    imp = translate_gloss_multilingual(["please", "sit"], lang="hi")
    assert imp.text == "कृपया बैठिए."


def test_emotion_punctuation_and_unknown_gloss_passthrough():
    excl = translate_gloss_multilingual(["hello"], lang="ta", punctuation="!")
    assert excl.text == "வணக்கம்!"

    passthrough = translate_gloss_multilingual(["you", "book"], lang="ta")
    assert passthrough.text == "நீங்கள் book."


def test_unsupported_language_and_empty_input():
    assert set(SUPPORTED_LANGUAGES) == {"en", "ta", "hi"}
    assert translate_gloss_multilingual([], lang="ta").text == ""
    with pytest.raises(ValueError, match="Unsupported language"):
        translate_gloss_multilingual(["hello"], lang="fr")
