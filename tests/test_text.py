from cohere_transcribe_ara_cli.text import collapse_repeats, get_normalizer


def test_none_only_whitespace():
    n = get_normalizer("none")
    assert n("  مرحبا   بكم ") == "مرحبا بكم"


def test_arabic_normalizer():
    n = get_normalizer("arabic")
    assert n("إِنَّ الأَمْرَ، سَهْلٌ!") == "ان الامر سهل"
    assert n("مستشفى") == "مستشفي"          # alef maksura -> yeh
    assert n("كتـــاب") == "كتاب"            # tatweel
    assert n("عام ٢٠٢٦") == "عام 2026"       # Arabic-Indic digits
    assert n("Hello, World؟") == "hello world"
    assert n("don't") == "dont"
    assert n("مدرسة") == "مدرسة"             # ta marbuta kept in 'arabic'


def test_arabic_strict():
    n = get_normalizer("arabic-strict")
    assert n("مدرسة مسؤول") == "مدرسه مسوول"


def test_presentation_forms_nfkc():
    assert get_normalizer("arabic")("\ufefb") == "لا"


def test_collapse_repeats():
    assert collapse_repeats("لا " * 40, 3) == "لا لا لا"
    assert collapse_repeats("إيه أنا قلت لك أنا قلت لك أنا قلت لك أنا قلت لك أنا قلت لك", 2) == "إيه أنا قلت لك أنا قلت لك"
    assert collapse_repeats("أيوا أيوا أيوا نعم", 3) == "أيوا أيوا أيوا نعم"
    assert collapse_repeats("a b a b a b a b c", 0) == "a b a b a b a b c"
    assert collapse_repeats("x y x y x y x y x y z", 3) == "x y x y x y z"
