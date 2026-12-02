"""Dialect resources: marker words for each dialect and a dialect ↔ MSA health vocabulary.

Used in three places, so they agree: the query-writing protocol (`docs/query_protocol.md` prints these
tables), the automatic checks on drafted queries (a dialect query needs dialect markers), and rung 2d of the
BM25 ladder (query words expand to their MSA equivalents).

Written from general knowledge before any benchmark query existed, and frozen with the protocol: tuning it to
the benchmark's queries would overstate what rung 2d is worth. Gulf and Levantine entries are for the native
reviewers to correct (see the protocol); a change after the benchmark freeze is logged in the changelog.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from dalil.text.normalise import normalise, stem, synonym_index, to_western_digits

DIALECTS = ("msa", "egy", "glf", "lev")
DIALECT_NAMES = {
    "msa": "Modern Standard Arabic",
    "egy": "Egyptian Arabic",
    "glf": "Gulf Arabic",
    "lev": "Levantine Arabic",
}

# Words a writer of that dialect uses and an MSA writer doesn't. Some are shared (مش: Egyptian and Levantine;
# ليش: Gulf and Levantine; عشان: Egyptian and Gulf; اللي and لازم: all three), so a marker counts for each
# dialect it is listed under.
MARKERS: dict[str, tuple[str, ...]] = {
    "egy": (
        "إيه", "ايه", "عايز", "عايزة", "عاوز", "ازاي", "إزاي", "فين", "إمتى", "امتى", "ليه", "كده", "دلوقتي",
        "مش", "أوي", "اوي", "عشان", "علشان", "بتاع", "بتاعة", "حاجة", "ده", "دي", "خالص", "بقى",
        "سخونية", "ترجيع", "بيرجع", "زوري", "هرش", "عيل", "عيال", "عيان", "اللي", "لازم", "اودي",
    ),
    "glf": (
        "وش", "ايش", "شلون", "ليش", "أبي", "ابي", "أبغى", "ابغى", "ابغي", "الحين", "وايد", "زين", "كذا",
        "يعورني", "تعورني", "يعور", "مب", "مو", "ترى", "عشان", "شي", "هذي", "ياهل", "عيالي", "بزر", "عوار",
        "اللي", "لازم", "اودي", "توه",
    ),
    "lev": (
        "شو", "بدي", "بدك", "بدها", "هلق", "هلأ", "هيك", "كتير", "منيح", "منيحة", "عم", "ليش", "وين", "مش",
        "هاد", "هاي", "تبع", "لسا", "لسه", "شي", "يوجعني", "بيوجعني", "كيفو", "برغش", "زلعومي", "حكاك",
        "هلكان", "يلي", "اللي", "لازم",
    ),
}  # fmt: skip

# The markers shown to the drafting model: one spelling each, the commonest first.
PROMPT_EXAMPLES: dict[str, tuple[str, ...]] = {
    "egy": ("إيه", "عايز", "ازاي", "فين", "إمتى", "ليه", "كده", "دلوقتي", "مش", "أوي", "عشان", "بتاع"),
    "glf": ("وش", "شلون", "ليش", "أبي", "أبغى", "الحين", "وايد", "زين", "كذا", "يعورني", "مو", "ترى"),
    "lev": ("شو", "بدي", "هلق", "هيك", "كتير", "منيح", "عم", "ليش", "وين", "مش", "هاد", "تبع"),
}


@dataclass(frozen=True)
class HealthTerm:
    """One concept in MSA and in each dialect. Phrases are allowed; only single words feed BM25 rung 2d."""

    concept: str
    msa: tuple[str, ...]
    egy: tuple[str, ...]
    glf: tuple[str, ...]
    lev: tuple[str, ...]

    def forms(self) -> tuple[str, ...]:
        return (*self.msa, *self.egy, *self.glf, *self.lev)


HEALTH_TERMS: tuple[HealthTerm, ...] = (
    HealthTerm(
        "fever", ("حمى", "حمّى"), ("سخونية", "سخونة", "سخن"), ("حرارة", "حمى"), ("سخونة", "حرارة", "سخن")
    ),
    HealthTerm("diabetes", ("السكري", "داء السكري"), ("السكر",), ("السكر", "السكري"), ("السكري", "السكر")),
    HealthTerm(
        "pain / it hurts",
        ("ألم", "يؤلمني", "آلام"),
        ("وجع", "بيوجعني", "بتوجعني"),
        ("يعورني", "تعورني", "عوار"),
        ("وجع", "عم يوجعني", "بيوجعني"),
    ),
    HealthTerm(
        "stomach ache",
        ("ألم في البطن", "مغص"),
        ("مغص", "بطني بتوجعني"),
        ("بطني يعورني", "مغص"),
        ("بطني عم يوجعني", "مغص"),
    ),
    HealthTerm(
        "headache",
        ("صداع",),
        ("صداع", "راسي بتوجعني"),
        ("صداع", "راسي يعورني"),
        ("وجع راس", "راسي عم يوجعني"),
    ),
    HealthTerm("cough", ("سعال",), ("كحة", "بكح"), ("كحة", "يكح"), ("سعلة", "قحة", "عم بسعل")),
    HealthTerm("common cold", ("الزكام", "نزلة برد"), ("برد", "دور برد"), ("زكام", "برد"), ("رشح", "كريب")),
    HealthTerm(
        "vomiting",
        ("قيء", "تقيؤ", "يتقيأ"),
        ("ترجيع", "بيرجع", "برجع"),
        ("استفراغ", "يستفرغ"),
        ("استفراغ", "عم يستفرغ", "طرش"),
    ),
    HealthTerm(
        "diarrhoea", ("إسهال",), ("إسهال", "بطني ماشية"), ("إسهال", "بطنه ماشي"), ("إسهال", "معدتي مسهلة")
    ),
    HealthTerm("dizziness", ("دوار", "دوخة"), ("دوخة", "دايخ"), ("دوخة", "دايخ"), ("دوخة", "دايخ")),
    HealthTerm(
        "tiredness", ("إرهاق", "تعب"), ("تعبان", "مرهق", "هبطان"), ("تعبان", "مرهق"), ("تعبان", "هلكان")
    ),
    HealthTerm(
        "shortness of breath",
        ("ضيق التنفس", "صعوبة التنفس"),
        ("نفسي مقطوع", "مش عارف اتنفس"),
        ("ضيقة نفس", "ما اقدر اتنفس"),
        ("ضيقة نفس", "نفسي مقطوع"),
    ),
    HealthTerm(
        "sore throat",
        ("التهاب الحلق",),
        ("زوري", "التهاب في الزور"),
        ("حلقي يعورني",),
        ("حلقي عم يوجعني", "زلعومي"),
    ),
    HealthTerm("rash", ("طفح جلدي", "طفح"), ("حبوب", "طفح"), ("حبوب", "طفح"), ("حبوب", "طفح")),
    HealthTerm("itching", ("حكة",), ("هرش", "بيأكلني"), ("حكة", "يحكني"), ("حكاك", "عم يحكني")),
    HealthTerm("medicine", ("دواء", "أدوية"), ("دوا", "علاج"), ("دوا", "علاج"), ("دوا", "دوى")),
    HealthTerm("doctor", ("طبيب",), ("دكتور", "دكتورة"), ("دكتور", "طبيب"), ("حكيم", "دكتور")),
    HealthTerm("injection", ("حقنة",), ("حقنة",), ("إبرة",), ("إبرة",)),
    HealthTerm(
        "vaccine", ("لقاح", "تطعيم", "تلقيح"), ("تطعيم", "تطعيمة"), ("تطعيم", "تطعيمات"), ("تلقيح", "لقاح")
    ),
    HealthTerm(
        "child",
        ("طفل", "أطفال"),
        ("عيل", "عيال", "ابني", "بيبي"),
        ("ياهل", "عيالي", "بزر"),
        ("ولد", "ولادي", "زغير"),
    ),
    HealthTerm(
        "high blood pressure",
        ("ارتفاع ضغط الدم",),
        ("الضغط عالي",),
        ("الضغط مرتفع", "الضغط"),
        ("الضغط عالي", "الضغط"),
    ),
    HealthTerm("anaemia", ("فقر الدم",), ("أنيميا",), ("فقر دم", "أنيميا"), ("فقر دم",)),
    HealthTerm("mosquito", ("بعوض", "بعوضة"), ("ناموس", "ناموسة"), ("بعوض", "نامس"), ("برغش", "بعوض")),
    HealthTerm("bite", ("عضة", "لدغة"), ("عضة", "عضني", "قرصة"), ("عضة", "عضني"), ("عضة", "عضني", "قرصة")),
    HealthTerm(
        "low mood / depression",
        ("اكتئاب", "حزن"),
        ("مخنوق", "مكتئب", "متضايق"),
        ("ضيقة", "متضايق", "طفشان"),
        ("مضايق", "نفسيتي تعبانة", "مكتئب"),
    ),
    HealthTerm("anxiety", ("قلق",), ("قلقان", "متوتر"), ("قلقان", "متوتر"), ("قلقان", "متوتر")),
    HealthTerm(
        "back pain",
        ("ألم الظهر", "ألم أسفل الظهر"),
        ("ضهري", "ضهري بيوجعني"),
        ("ظهري يعورني",),
        ("ضهري عم يوجعني",),
    ),
    HealthTerm(
        "joint pain / osteoarthritis",
        ("ألم المفاصل", "الفصال العظمي"),
        ("خشونة", "خشونة الركبة"),
        ("المفاصل تعورني", "خشونة"),
        ("مفاصلي عم توجعني", "خشونة"),
    ),
    HealthTerm("overweight", ("السمنة", "زيادة الوزن"), ("تخن", "تخين"), ("سمنة", "سمين"), ("سمنة", "ناصح")),
    HealthTerm(
        "menstrual period",
        ("الحيض", "الدورة الشهرية"),
        ("الدورة", "البيريود"),
        ("الدورة", "العادة"),
        ("الدورة", "العادة الشهرية"),
    ),
    HealthTerm(
        "food poisoning", ("تسمم غذائي",), ("تسمم", "أكل بايظ"), ("تسمم", "أكل خربان"), ("تسمم", "أكل خربان")
    ),
    HealthTerm(
        "contagious / caught it", ("عدوى", "معد"), ("بيعدي", "اتعديت"), ("يعدي", "انعديت"), ("بيعدي", "عداني")
    ),
    HealthTerm("pregnant", ("حامل", "الحمل"), ("حامل", "حامل في"), ("حامل", "حبلى"), ("حامل", "حبلى")),
    HealthTerm(
        "seizure / fit",
        ("نوبة صرع", "تشنجات", "اختلاج"),
        ("تشنجات", "بيتشنج"),
        ("تشنج", "صرع"),
        ("تشنج", "نوبة"),
    ),
)


def _single_words(forms: Iterable[str]) -> list[str]:
    return [form for form in forms if " " not in form]


def health_synonym_groups() -> list[tuple[str, ...]]:
    """One group per concept: its single-word forms in every dialect. Phrases are left out (BM25 rung 2d
    expands word by word)."""
    return [
        tuple(_single_words(term.forms())) for term in HEALTH_TERMS if len(_single_words(term.forms())) > 1
    ]


def health_synonyms() -> dict[str, tuple[str, ...]]:
    """Normalised, stemmed word → its concept's words, for `query_terms` and rung 2d."""
    return synonym_index(health_synonym_groups())


def _fold(word: str) -> str:
    return to_western_digits(normalise(word))


_MARKER_SETS = {dialect: frozenset(_fold(w) for w in words) for dialect, words in MARKERS.items()}


def dialect_markers(text: str) -> dict[str, list[str]]:
    """For each dialect, the marker words in `text`. An MSA query should have none. Many dialect health words
    (حرارة، دكتور) are also MSA, so they don't count here; the reviewer judges a dialect's word choice."""
    words = _fold(text).split()
    return {
        dialect: [w for w in words if w in _MARKER_SETS[dialect] or stem(w) in _MARKER_SETS[dialect]]
        for dialect in ("egy", "glf", "lev")
    }
