"""Code-level validators for phone, service, prices, preferred time, and RU/KZ booking phrases."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Literal

from core.schemas import Language, LeadData
from services.knowledge_base import KnowledgeBaseData, PriceItem, WorkHours

# --- Language heuristics (used only for technical fallbacks when LLM fails) ---

_KZ_SPECIFIC_CHARS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
_KZ_KEYWORDS = (
    "сәлем",
    "салем",
    "қанша",
    "канша",
    "қайда",
    "жазыл",
    "рахмет",
    "керек",
    "ертең",
    "бүгін",
    "кешке",
    "сағат",
)


def guess_language(text: str) -> Language:
    if any(ch in _KZ_SPECIFIC_CHARS for ch in text):
        return "kz"
    lowered = text.lower()
    if any(word in lowered for word in _KZ_KEYWORDS):
        return "kz"
    return "ru"


# --- Phone validation & extraction (Kazakhstan +7 7XX / 8 7XX) ---

_PHONE_CANDIDATE_RE = re.compile(r"(?:\+?7|8)?[\s\-()]*7\d{2}[\s\-()]*\d{3}[\s\-()]*\d{2}[\s\-()]*\d{2}")


def normalize_kz_phone(raw: str | None) -> str | None:
    """Validate and normalize a Kazakhstan phone number to `+77XXXXXXXXX`."""
    if not raw:
        return None
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 10 and digits.startswith("7"):
        digits = "7" + digits
    elif len(digits) == 11 and digits.startswith("8"):
        digits = "7" + digits[1:]
    if len(digits) != 11 or not digits.startswith("77"):
        return None
    # Reject obviously fake repeated digits like +77000000000 or +77777777777
    subscriber = digits[2:]
    if len(set(subscriber)) <= 2:
        return None
    return f"+{digits}"


def extract_phone_from_text(text: str) -> str | None:
    for match in _PHONE_CANDIDATE_RE.finditer(text or ""):
        normalized = normalize_kz_phone(match.group(0))
        if normalized:
            return normalized
    return None


# --- Service matching against Knowledge Base ---

_TOKEN_RE = re.compile(r"[a-zа-яёәғқңөұүһі0-9]+", re.IGNORECASE)
_STOP_TOKENS = {
    "на",
    "в",
    "и",
    "по",
    "для",
    "от",
    "до",
    "с",
    "за",
    "авто",
    "машину",
    "машины",
    "кузов",
    "кузова",
    "салон",
    "салона",
    "және",
    "мен",
    "бен",
    "пен",
    "көлік",
}

_SERVICE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "полировк": ("полиров", "жылтырат"),
    "химчистк": ("химчист", "химиялық", "тазалау"),
    "керамик": ("керамик", "керамика"),
    "пленк": ("пленк", "плёнк", "бронепл", "антиграв"),
    "мойк": ("мойк", "жуу", "детейлинг"),
    "фар": ("фар", "фара"),
    "антидожд": ("антидожд", "антижаңбыр", "стекл", "стёкл", "әйнек"),
    "двигател": ("двигател", "мотор", "қозғалтқыш"),
    "озонир": ("озон", "запах", "иіс"),
}


def _stem_tokens(text: str) -> set[str]:
    tokens = {t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 3}
    tokens -= _STOP_TOKENS
    expanded = set(tokens)
    for canonical, variants in _SERVICE_SYNONYMS.items():
        if any(any(t.startswith(v) for v in variants) for t in tokens):
            expanded.add(canonical)
    return expanded


def match_service_in_kb(service_name: str | None, kb: KnowledgeBaseData) -> PriceItem | None:
    """Match client/LLM service name to a real item in the Knowledge Base."""
    if not service_name or not service_name.strip():
        return None
    cleaned = service_name.strip().lower()

    # 1. Exact or strong substring match
    for item in kb.prices:
        for candidate in (item.service_ru, item.service_kz):
            cand_l = candidate.strip().lower()
            if not cand_l:
                continue
            if cleaned == cand_l or cleaned in cand_l or cand_l in cleaned:
                return item

    # 2. Stem/synonym overlap match
    query_tokens = _stem_tokens(cleaned)
    if not query_tokens:
        return None

    best_item: PriceItem | None = None
    best_score = 0
    for item in kb.prices:
        item_tokens = _stem_tokens(f"{item.service_ru} {item.service_kz}")
        overlap = len(query_tokens & item_tokens)
        # Prefer specific matches (e.g. "полировка фар" over generic "полировка кузова")
        if overlap > best_score:
            best_score = overlap
            best_item = item

    return best_item if best_score >= 1 else None


_MULTI_SERVICE_PRIMARY_SPLIT_RE = re.compile(r"[,;+\n]+")
_MULTI_SERVICE_CONJ_SPLIT_RE = re.compile(r"\s+(?:и|және|мен|бен|пен)\s+", re.IGNORECASE)


def match_services_in_kb(service_text: str | None, kb: KnowledgeBaseData) -> list[PriceItem]:
    """Match one or multiple services from `service_text` against the KB, preserving order."""
    if not service_text or not service_text.strip():
        return []
    cleaned = service_text.strip()
    cleaned_l = cleaned.lower()

    # Exact match to a single canonical service (including names containing "и", e.g. "Полировка фар и оклейка...")
    for item in kb.prices:
        for cand in (item.service_ru, item.service_kz):
            if cand and cleaned_l == cand.strip().lower():
                return [item]

    chunks = [c.strip() for c in _MULTI_SERVICE_PRIMARY_SPLIT_RE.split(cleaned) if c.strip()]
    subparts: list[str] = []
    for chunk in chunks:
        chunk_l = chunk.lower()
        exact_chunk = any(
            cand and (chunk_l == cand.strip().lower() or chunk_l in cand.strip().lower())
            for item in kb.prices
            for cand in (item.service_ru, item.service_kz)
        )
        if exact_chunk:
            subparts.append(chunk)
        else:
            parts = [p.strip() for p in _MULTI_SERVICE_CONJ_SPLIT_RE.split(chunk) if p.strip()]
            subparts.extend(parts or [chunk])

    matched: list[PriceItem] = []
    seen: set[str] = set()
    for part in subparts:
        item = match_service_in_kb(part, kb)
        if item is not None and item.service_ru not in seen:
            seen.add(item.service_ru)
            matched.append(item)
    return matched


def format_services_canonical(items: list[PriceItem], lang: Language = "ru") -> str:
    if lang == "kz":
        return ", ".join((item.service_kz or item.service_ru) for item in items)
    return ", ".join(item.service_ru for item in items)


# --- Code-level cancel / reschedule escalation detector (RU & KZ) ---

_CANCEL_RE = re.compile(
    r"(?:"
    r"\bотмен(?:и|ите|ить|яю|яйте|ить\s+бы)\b"
    r"|\bотмена\s+(?:моей\s+)?(?:запис\w*|заявк\w*)"
    r"|\bотказ(?:ываюсь|аться)\s+от\s+(?:запис\w*|заявк\w*)"
    r"|\b(?:убери(?:те)?|удали(?:те)?)\s+(?:мою\s+)?(?:запис\w*|заявк\w*)"
    r"|\bне\s+(?:смогу\s+)?приед\w+|\bне\s+смогу\s+приехать\b"
    r"|\bжазылуды\s+(?:болдырма\w*|алып\s+таста\w*|өшір\w*)"
    r"|\bжазылудан\s+бас\s+тарт\w*"
    r"|\bөтінімді\s+болдырма\w*"
    r"|\bболдырмаңыз\b"
    r"|\bкеле\s+алмаймын\b"
    r")",
    re.IGNORECASE,
)

_CANCEL_FAQ_POLICY_RE = re.compile(
    r"(?:"
    r"\b(?:если|егер|в\s+случае|бесплатн\w*|платн\w*|тегін|ақылы|штраф\w*|услови\w*|правил\w*|шарт\w*|за\s+сколько)\b"
    r")",
    re.IGNORECASE,
)

_RESCHEDULE_RE = re.compile(
    r"(?:"
    r"\bперенес(?:и|ите|ти|ё|е)\w*\b"
    r"|\bперенос\s+(?:моей\s+)?(?:запис\w*|заявк\w*|встреч\w*)"
    r"|\bперезапис\w+\b"
    r"|\b(?:поменять|изменить|сдвинуть)\s+(?:время|дату)\s+(?:моей\s+)?(?:запис\w*|заявк\w*)"
    r"|\b(?:жазылуды|өтінімді)\s+(?:басқа\s+күнге|басқа\s+уақытқа)?\s*ауыстыр\w*"
    r"|\b(?:басқа\s+күнге|басқа\s+уақытқа)\s+ауыстыр\w*"
    r")",
    re.IGNORECASE,
)


def detect_cancel_or_reschedule(text: str) -> str | None:
    """Return escalation reason if client asks to cancel or reschedule a booking, else None."""
    if not text:
        return None
    if "?" in text and _CANCEL_FAQ_POLICY_RE.search(text):
        return None
    if _CANCEL_RE.search(text):
        return "Запрос клиента на отмену записи"
    if _RESCHEDULE_RE.search(text):
        return "Запрос клиента на перенос записи"
    return None


_POST_LEAD_MODIFICATION_RE = re.compile(
    r"(?:"
    r"^\s*(?:нет|неа|ой|стоп|подождите|жоқ|жоқ-жоқ|тоқтаңыз)\b"
    r"|\bне\s+[а-яёa-z0-9\-]+[^.!?]{0,40}\bа\s+"
    r"|\bтолько\s+[а-яёa-z]"
    r"|\bвместо\s+"
    r"|\bдавайте\s+лучше\b|\bлучше\s+(?:в|на|сделайте|давайте|оставьте)\b"
    r"|\b(?:поменяйте|измените|исправьте|уберите|добавьте)\b"
    r"|\bтек\s+[а-яёәғқңөұүһі]"
    r"|\bорнына\b"
    r"|\b(?:өзгертіңіз|ауыстырыңыз|алып\s+тастаңыз)\b"
    r")",
    re.IGNORECASE,
)


_POST_LEAD_POLITE_NO_RE = re.compile(
    r"^\s*(?:нет|неа|жоқ|жок)"
    r"(?:[\s,!.)…]+(?:спасибо|благодар\w*|рахмет|рақмет|всё|все|больше|вопросов|нет|ничего|не\s+нужно|не\s+надо|ок\b|хорошо|ладно|понятно|түсінікті|бәрі|керек\s+емес))*"
    r"\s*[.!)…]*\s*$",
    re.IGNORECASE,
)

_POST_LEAD_IMPERATIVE_MOD_RE = re.compile(
    r"\b(?:поменяйте|измените|исправьте|уберите|добавьте|өзгертіңіз|ауыстырыңыз|алып\s+тастаңыз)\b",
    re.IGNORECASE,
)


def detect_post_lead_modification(text: str) -> bool:
    """Return True if message looks like a correction/change to an already submitted lead."""
    if not text or not text.strip():
        return False
    stripped = text.strip()
    if _POST_LEAD_POLITE_NO_RE.match(stripped):
        return False
    if "?" in stripped and not _POST_LEAD_IMPERATIVE_MOD_RE.search(stripped):
        return False
    return bool(_POST_LEAD_MODIFICATION_RE.search(stripped))


# --- Preferred time validation (past date/time & outside KB work hours) ---

_MONTHS_MAP: dict[str, int] = {
    # Russian
    "январ": 1,
    "феврал": 2,
    "март": 3,
    "апрел": 4,
    "ма": 5,
    "июн": 6,
    "июл": 7,
    "август": 8,
    "сентябр": 9,
    "октябр": 10,
    "ноябр": 11,
    "декабр": 12,
    # Kazakh
    "қаңтар": 1,
    "кандар": 1,
    "ақпан": 2,
    "акпан": 2,
    "наурыз": 3,
    "сәуір": 4,
    "сауір": 4,
    "мамыр": 5,
    "маусым": 6,
    "шілде": 7,
    "шилде": 7,
    "тамыз": 8,
    "қыркүйек": 9,
    "кыркүйек": 9,
    "қазан": 10,
    "казан": 10,
    "қараша": 11,
    "караша": 11,
    "желтоқсан": 12,
    "желтоксан": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DMY_DATE_RE = re.compile(r"\b(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?\b")
_WORD_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+([а-яёәғқңөұүһі]{3,12})\b",
    re.IGNORECASE,
)
_HHMM_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_RU_HOUR_RE = re.compile(
    r"(?:\bв\s+|к\s+|около\s+|после\s+|с\s+)?\b([01]?\d|2[0-3])\s*(?:час\w*|ч\.?|\s+(утра|вечера|дня|ночи))\b",
    re.IGNORECASE,
)
_RU_BARE_AT_HOUR_RE = re.compile(r"\b(?:в|к|после)\s+([01]?\d|2[0-3])\b", re.IGNORECASE)
_KZ_HOUR_RE = re.compile(
    r"(?:сағат\s+([01]?\d|2[0-3])|\b([01]?\d|2[0-3])\s*[-]?\s*(?:де|да|те|та|ке|қа|ге|ға)\b)",
    re.IGNORECASE,
)
_PAST_WORDS_RE = re.compile(
    r"\b(вчера|позавчера|кеше|алдыңғы\s+күні|прошл\w+|өткен\s+апта\w*)\b",
    re.IGNORECASE,
)
_NIGHT_WORDS_RE = re.compile(
    r"\b(ночью|полночь|в\s+полночь|түнде|түн\s+ортасында)\b",
    re.IGNORECASE,
)


@dataclass
class TimeValidationResult:
    is_valid: bool
    reason: Literal["ok", "in_past", "outside_hours", "impossible_date"] = "ok"
    message_ru: str = ""
    message_kz: str = ""


_MONTH_NAMES_RU_GEN: dict[int, str] = {
    1: "января",
    2: "февраля",
    3: "марта",
    4: "апреля",
    5: "мая",
    6: "июня",
    7: "июля",
    8: "августа",
    9: "сентября",
    10: "октября",
    11: "ноября",
    12: "декабря",
}

_MONTH_NAMES_RU_PREP: dict[int, str] = {
    1: "январе",
    2: "феврале",
    3: "марте",
    4: "апреле",
    5: "мае",
    6: "июне",
    7: "июле",
    8: "августе",
    9: "сентябре",
    10: "октябре",
    11: "ноябре",
    12: "декабре",
}

_MONTH_NAMES_KZ: dict[int, str] = {
    1: "қаңтар",
    2: "ақпан",
    3: "наурыз",
    4: "сәуір",
    5: "мамыр",
    6: "маусым",
    7: "шілде",
    8: "тамыз",
    9: "қыркүйек",
    10: "қазан",
    11: "қараша",
    12: "желтоқсан",
}


def _resolve_target_year(month_val: int, today: date, explicit_year: int | None) -> int:
    if explicit_year is not None:
        return explicit_year
    return today.year + 1 if month_val < today.month else today.year


def _impossible_date_result(
    day_val: int, month_val: int, year_val: int
) -> TimeValidationResult:
    if 1 <= month_val <= 12:
        max_days = calendar.monthrange(year_val, month_val)[1]
        m_gen = _MONTH_NAMES_RU_GEN[month_val]
        m_prep = _MONTH_NAMES_RU_PREP[month_val]
        m_kz = _MONTH_NAMES_KZ[month_val]
        return TimeValidationResult(
            is_valid=False,
            reason="impossible_date",
            message_ru=(
                f"Даты {day_val} {m_gen} {year_val} года не существует "
                f"(в {m_prep} {year_val} года только {max_days} дней). "
                f"Выберите, пожалуйста, другую дату."
            ),
            message_kz=(
                f"{year_val} жылдың {day_val} {m_kz} деген күні жоқ "
                f"({year_val} жылдың {m_kz} айында {max_days} күн ғана бар). "
                f"Басқа күн таңдаңызшы."
            ),
        )
    return TimeValidationResult(
        is_valid=False,
        reason="impossible_date",
        message_ru="Указана несуществующая дата. Подскажите, пожалуйста, корректную дату.",
        message_kz="Көрсетілген күн дұрыс емес. Басқа дұрыс күнді жазыңызшы.",
    )


def check_impossible_date(text: str | None, now: datetime) -> TimeValidationResult | None:
    """Detect impossible calendar dates (e.g. '31 февраля') with the correct upcoming year."""
    if not text or not text.strip():
        return None
    today = now.date()

    # 1. Explicit ISO YYYY-MM-DD
    for m_iso in _ISO_DATE_RE.finditer(text):
        y, m, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        if not (1 <= m <= 12):
            return _impossible_date_result(d, m, y)
        if not (1 <= d <= calendar.monthrange(y, m)[1]):
            return _impossible_date_result(d, m, y)

    # 2. Numeric DD.MM(.YYYY) / DD/MM(/YYYY)
    for m_dmy in _DMY_DATE_RE.finditer(text):
        d, m = int(m_dmy.group(1)), int(m_dmy.group(2))
        year_raw = m_dmy.group(3)
        explicit_year = (
            int(year_raw) + (2000 if len(year_raw) == 2 else 0) if year_raw else None
        )
        y = _resolve_target_year(m, today, explicit_year)
        if not (1 <= m <= 12):
            return _impossible_date_result(d, m, y)
        if not (1 <= d <= calendar.monthrange(y, m)[1]):
            return _impossible_date_result(d, m, y)

    # 3. Named month ("31 февраля", "31 ақпан", optionally followed by a 4-digit year)
    for m_word in _WORD_DATE_RE.finditer(text):
        d = int(m_word.group(1))
        month_word = m_word.group(2).lower()
        for prefix, month_num in _MONTHS_MAP.items():
            if month_word.startswith(prefix):
                if prefix == "ма" and not month_word.startswith(("мая", "май", "мае")):
                    continue
                tail = text[m_word.end() : m_word.end() + 12]
                ym = re.match(r"\s*(\d{4})\b", tail)
                explicit_year = int(ym.group(1)) if ym else None
                y = _resolve_target_year(month_num, today, explicit_year)
                if not (1 <= d <= calendar.monthrange(y, month_num)[1]):
                    return _impossible_date_result(d, month_num, y)
                break

    return None


def extract_time_of_day_key(preferred_time: str | None) -> str:
    """Extract normalized clock time ('10:00') or day period ('вечером') independent of calendar date."""
    if not preferred_time or not preferred_time.strip():
        return ""
    clock = _parse_time_component(preferred_time)
    if clock is not None:
        return f"{clock[0]:02d}:{clock[1]:02d}"
    period = _extract_day_period(preferred_time)
    if period is not None:
        return period
    return " ".join(preferred_time.strip().lower().split())


_WEEKDAYS_MAP: dict[str, int] = {
    # Russian stems
    "понедельник": 0,
    "вторник": 1,
    "сред": 2,
    "четверг": 3,
    "пятниц": 4,
    "суббот": 5,
    "воскресен": 6,
    # Kazakh stems
    "дүйсенб": 0,
    "дуйсенб": 0,
    "сейсенб": 1,
    "сәрсенб": 2,
    "сарсенб": 2,
    "бейсенб": 3,
    "жұма": 4,
    "жума": 4,
    "сенб": 5,
    "жексенб": 6,
}

_DAY_PERIODS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("после обеда",), "после обеда"),
    (("түстен кейін", "тустен кейін", "тустен кейин"), "түстен кейін"),
    (("утром", "с утра"), "утром"),
    (("таңертең", "танертен", "таңғы"), "таңертең"),
    (("днём", "днем"), "днём"),
    (("күндіз", "кундиз"), "күндіз"),
    (("вечером",), "вечером"),
    (("кешке", "кешкі"), "кешке"),
)


_IN_N_DAYS_RU_RE = re.compile(r"\bчерез\s+(\d{1,2})\s*(?:дн(?:я|ей)|день)\b", re.IGNORECASE)
_IN_N_DAYS_KZ_RE = re.compile(r"\b(\d{1,2})\s*күннен\s+кейін\b", re.IGNORECASE)


def _parse_date_component(text: str, today: date) -> tuple[date | None, bool]:
    """Return `(parsed_date, explicit_past_word)`."""
    if _PAST_WORDS_RE.search(text):
        return today - timedelta(days=1), True

    lowered = text.lower()
    if any(w in lowered for w in ("послезавтра", "бүрсігүні", "бурсигуни")):
        return today + timedelta(days=2), False
    if any(w in lowered for w in ("завтра", "ертең", "ертен")):
        return today + timedelta(days=1), False
    if any(w in lowered for w in ("сегодня", "бүгін", "бугин")):
        return today, False

    m_in_ru = _IN_N_DAYS_RU_RE.search(text)
    if m_in_ru:
        return today + timedelta(days=int(m_in_ru.group(1))), False

    m_in_kz = _IN_N_DAYS_KZ_RE.search(text)
    if m_in_kz:
        return today + timedelta(days=int(m_in_kz.group(1))), False

    if "через неделю" in lowered or "бір аптадан кейін" in lowered:
        return today + timedelta(days=7), False

    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))), False
        except ValueError:
            pass

    m_dmy = _DMY_DATE_RE.search(text)
    if m_dmy:
        day_val, month_val = int(m_dmy.group(1)), int(m_dmy.group(2))
        year_raw = m_dmy.group(3)
        year_val = today.year
        if year_raw:
            year_val = int(year_raw) + (2000 if len(year_raw) == 2 else 0)
        try:
            candidate = date(year_val, month_val, day_val)
            if not year_raw and (today - candidate).days > 180:
                candidate = date(year_val + 1, month_val, day_val)
            return candidate, False
        except ValueError:
            pass

    for m_word in _WORD_DATE_RE.finditer(text):
        day_val = int(m_word.group(1))
        month_word = m_word.group(2).lower()
        for prefix, month_num in _MONTHS_MAP.items():
            if month_word.startswith(prefix):
                if prefix == "ма" and not month_word.startswith(("мая", "май", "мае")):
                    continue
                try:
                    candidate = date(today.year, month_num, day_val)
                    if (today - candidate).days > 180:
                        candidate = date(today.year + 1, month_num, day_val)
                    return candidate, False
                except ValueError:
                    break

    for stem, target_wd in _WEEKDAYS_MAP.items():
        if re.search(rf"\b{stem}", lowered):
            delta = (target_wd - today.weekday()) % 7
            if delta == 0:
                delta = 7
            return today + timedelta(days=delta), False

    return None, False


def has_explicit_date(text: str | None, now: datetime) -> bool:
    """Return True if `text` explicitly names a calendar date, weekday, or relative day."""
    if not text or not text.strip():
        return False
    parsed_date, _ = _parse_date_component(text, now.date())
    return parsed_date is not None


def _extract_day_period(text: str) -> str | None:
    lowered = text.lower()
    for variants, canonical in _DAY_PERIODS:
        if any(v in lowered for v in variants):
            return canonical
    return None


def normalize_preferred_time(raw_time: str, now: datetime) -> str:
    """Resolve relative RU/KZ dates/times using `now` (Asia/Almaty) into `DD.MM.YYYY, HH:MM`."""
    cleaned = raw_time.strip()
    if not cleaned:
        return cleaned

    parsed_date, is_past_word = _parse_date_component(cleaned, now.date())
    parsed_clock = _parse_time_component(cleaned)
    period = _extract_day_period(cleaned)

    if is_past_word:
        return cleaned

    if parsed_date is None and parsed_clock is not None:
        candidate_dt = now.replace(
            hour=parsed_clock[0], minute=parsed_clock[1], second=0, microsecond=0
        )
        if candidate_dt > now:
            parsed_date = now.date()

    if parsed_date is not None:
        date_str = parsed_date.strftime("%d.%m.%Y")
        if parsed_clock is not None:
            return f"{date_str}, {parsed_clock[0]:02d}:{parsed_clock[1]:02d}"
        if period is not None:
            return f"{date_str}, {period}"
        return date_str

    return cleaned


def _parse_time_component(text: str) -> tuple[int, int] | None:
    """Extract `(hour, minute)` if a clock time is mentioned."""
    lowered = text.lower()
    m_hhmm = _HHMM_RE.search(text)
    if m_hhmm:
        h, m = int(m_hhmm.group(1)), int(m_hhmm.group(2))
        if h <= 11 and any(w in lowered for w in ("вечер", "кешк")):
            h += 12
        return h, m

    m_ru = _RU_HOUR_RE.search(text)
    if m_ru:
        h = int(m_ru.group(1))
        period = (m_ru.group(2) or "").lower()
        if period in ("вечера", "дня") and 1 <= h <= 11:
            h += 12
        elif period == "ночи" and h == 12:
            h = 0
        elif period == "ночи" and 1 <= h <= 5:
            pass
        elif not period and h <= 11 and any(w in lowered for w in ("вечер", "кешк")):
            h += 12
        return h, 0

    m_bare = _RU_BARE_AT_HOUR_RE.search(text)
    if m_bare:
        h = int(m_bare.group(1))
        if h <= 11 and any(w in lowered for w in ("вечер", "кешк")):
            h += 12
        return h, 0

    m_kz = _KZ_HOUR_RE.search(text)
    if m_kz:
        h = int(m_kz.group(1) or m_kz.group(2))
        if h <= 11 and any(w in lowered for w in ("кешк", "вечер", "түстен кейін")):
            h += 12
        return h, 0

    return None


def validate_preferred_time(
    raw_time: str | None,
    now: datetime,
    work_hours: WorkHours | None,
) -> TimeValidationResult:
    """Validate that `preferred_time` is neither in the past nor outside KB working hours."""
    if not raw_time or not raw_time.strip():
        return TimeValidationResult(is_valid=True)

    text = raw_time.strip()
    lowered = text.lower()
    hours_label = work_hours.format_range() if work_hours else "графику работы студии"

    # 0. Impossible calendar date (e.g. "31 февраля" -> checks exact upcoming year)
    impossible = check_impossible_date(text, now)
    if impossible is not None:
        return impossible

    parsed_date, is_past_word = _parse_date_component(text, now.date())
    parsed_clock = _parse_time_component(text)

    # 1. Explicitly past date or relative past word
    if is_past_word or (parsed_date is not None and parsed_date < now.date()):
        return TimeValidationResult(
            is_valid=False,
            reason="in_past",
            message_ru=(
                f"Указанное время уже прошло. Подскажите, пожалуйста, другую удобную дату и время "
                f"(мы работаем {hours_label})."
            ),
            message_kz=(
                f"Көрсетілген уақыт өтіп кеткен. Басқа ыңғайлы күн мен уақытты жазыңызшы "
                f"(жұмыс уақытымыз: {hours_label})."
            ),
        )

    # 2. Check weekday against KB work_hours
    if parsed_date is not None and work_hours is not None:
        if parsed_date.weekday() not in work_hours.open_weekdays:
            return TimeValidationResult(
                is_valid=False,
                reason="outside_hours",
                message_ru=(
                    f"В выбранный день студия не работает. Выберите, пожалуйста, другое время "
                    f"в рамках нашего графика ({work_hours.raw_text_ru or hours_label})."
                ),
                message_kz=(
                    f"Таңдалған күні студия жұмыс істемейді. Жұмыс кестесіне сәйкес басқа уақыт таңдаңызшы "
                    f"({work_hours.raw_text_kz or hours_label})."
                ),
            )

    # 3. Check explicit night words against KB work_hours
    if _NIGHT_WORDS_RE.search(text) and work_hours is not None:
        if work_hours.close_hour <= 22:
            return TimeValidationResult(
                is_valid=False,
                reason="outside_hours",
                message_ru=(
                    f"Ночью студия не работает — наш график {hours_label}. "
                    f"Подскажите, пожалуйста, другое удобное время."
                ),
                message_kz=(
                    f"Түнде студия жұмыс істемейді — жұмыс уақытымыз {hours_label}. "
                    f"Басқа ыңғайлы уақытты жазыңызшы."
                ),
            )

    # 4. Check clock time against KB work_hours & current time (if today)
    if parsed_clock is not None:
        hour, minute = parsed_clock
        total_min = hour * 60 + minute
        if work_hours is not None:
            if total_min < work_hours.open_minutes or total_min >= work_hours.close_minutes:
                return TimeValidationResult(
                    is_valid=False,
                    reason="outside_hours",
                    message_ru=(
                        f"Это время вне нашего графика работы ({hours_label}). "
                        f"Подскажите, пожалуйста, другое удобное время."
                    ),
                    message_kz=(
                        f"Бұл уақыт жұмыс кестесінен тыс ({hours_label}). "
                        f"Басқа ыңғайлы уақытты таңдаңызшы."
                    ),
                )

        if parsed_date == now.date():
            candidate_dt = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if candidate_dt <= now:
                return TimeValidationResult(
                    is_valid=False,
                    reason="in_past",
                    message_ru=(
                        f"Сегодня время {hour:02d}:{minute:02d} уже прошло. "
                        f"Выберите, пожалуйста, более позднее время сегодня (до {hours_label.split('–')[-1]}) "
                        f"или другой день."
                    ),
                    message_kz=(
                        f"Бүгінгі {hour:02d}:{minute:02d} уақыты өтіп кетті. "
                        f"Бүгінге кейінірек уақыт немесе басқа күн таңдаңызшы (жұмыс уақыты: {hours_label})."
                    ),
                )
    elif parsed_date == now.date():
        # No exact clock time, check coarse period for today
        now_min = now.hour * 60 + now.minute
        if work_hours is not None and now_min >= work_hours.close_minutes:
            return TimeValidationResult(
                is_valid=False,
                reason="in_past",
                message_ru=(
                    f"Сегодня рабочий день уже завершён (работаем {hours_label}). "
                    f"Подскажите, пожалуйста, удобное время на завтра или другой день."
                ),
                message_kz=(
                    f"Бүгінгі жұмыс күні аяқталды (жұмыс уақыты: {hours_label}). "
                    f"Ертеңге немесе басқа күнге ыңғайлы уақыт жазыңызшы."
                ),
            )
        if any(w in lowered for w in ("утром", "таңертең", "танертен")) and now.hour >= 12:
            return TimeValidationResult(
                is_valid=False,
                reason="in_past",
                message_ru=(
                    f"Сегодняшнее утро уже прошло. Подскажите, пожалуйста, другое время "
                    f"(работаем {hours_label})."
                ),
                message_kz=(
                    f"Бүгінгі таң өтіп кетті. Басқа ыңғайлы уақытты жазыңызшы "
                    f"(жұмыс уақыты: {hours_label})."
                ),
            )
        if any(w in lowered for w in ("днём", "днем", "күндіз", "кундиз")) and now.hour >= 18:
            return TimeValidationResult(
                is_valid=False,
                reason="in_past",
                message_ru=(
                    f"Дневное время сегодня уже прошло. Подскажите, пожалуйста, другое время "
                    f"(работаем {hours_label})."
                ),
                message_kz=(
                    f"Бүгінгі күндізгі уақыт өтіп кетті. Басқа ыңғайлы уақытты жазыңызшы "
                    f"(жұмыс уақыты: {hours_label})."
                ),
            )

    return TimeValidationResult(is_valid=True)


# --- Price verification against Knowledge Base ---

_PRICE_IN_REPLY_RE = re.compile(
    r"(?:(?:от|стоит|цена|бағасы|прайс\w*)\s+)?(\d{1,3}(?:[\s\u00a0]\d{3})+|\d{4,7})\s*(?:₸|(?:тг\.?|тенге|теңге|kzt)(?![a-zа-яёәғқңөұүһі]))"
    r"|\b(\d{1,3})\s*(?:тыс\.?|мың)(?![a-zа-яёәғқңөұүһі])(?:\s*(?:₸|тг\.?|тенге|теңге|kzt))?",
    re.IGNORECASE,
)


def _valid_multi_service_sums(
    reply_text: str, kb: KnowledgeBaseData, cited_allowed: list[int]
) -> set[int]:
    """Compute legitimate total sums when a reply quotes or names multiple KB services."""
    from itertools import combinations, product

    sums: set[int] = set()
    unique_cited = sorted(set(cited_allowed))
    for r in range(2, min(len(unique_cited), 4) + 1):
        for combo in combinations(unique_cited, r):
            sums.add(sum(combo))

    matched_items = match_services_in_kb(reply_text, kb)
    if len(matched_items) >= 2:
        price_sets = [
            sorted(it.allowed_item_prices_kzt())
            for it in matched_items[:4]
            if it.allowed_item_prices_kzt()
        ]
        for r in range(2, len(price_sets) + 1):
            for subset in combinations(price_sets, r):
                for prod in product(*subset):
                    sums.add(sum(prod))
    return sums


def validate_prices_in_reply(
    reply_text: str, kb: KnowledgeBaseData
) -> tuple[bool, list[int]]:
    """Verify every KZT price mentioned in `reply_text` exists in `kb` (or is an exact multi-service sum)."""
    allowed = kb.allowed_prices_kzt()
    extracted: list[int] = []

    for match in _PRICE_IN_REPLY_RE.finditer(reply_text or ""):
        raw_full, raw_thousands = match.group(1), match.group(2)
        if raw_full:
            val = int(re.sub(r"[\s\u00a0]+", "", raw_full))
        elif raw_thousands:
            val = int(raw_thousands) * 1000
        else:
            continue

        if val >= 1000:
            extracted.append(val)

    cited_allowed = [v for v in extracted if v in allowed]
    valid_sums = _valid_multi_service_sums(reply_text or "", kb, cited_allowed)
    unauthorized = [v for v in extracted if v not in allowed and v not in valid_sums]

    return len(unauthorized) == 0, unauthorized


# --- RU & KZ "you are booked" confirmation filter ---

_FORBIDDEN_BOOKING_RU_RE = re.compile(
    r"(?:"
    r"вы\s+(?:успешно\s+)?(?:записан[ыа]?|записались)"
    r"|(?:я|мы)\s+вас\s+(?:успешно\s+|уже\s+)?(?:записал[аи]?|записываю|записываем|запишу|запишем)"
    r"|\b(?:записал[аи]?|записываю|записываем|запишу)\s+вас\b"
    r"|\b(?:я\s+)?(?:уже\s+)?(?:записал[аи]?|записываю)\b"
    r"|запись\s+(?:успешно\s+)?(?:подтвержден[ао]|оформлен[ао]|завершен[ао])"
    r"|бронь\s+(?:успешно\s+)?(?:подтвержден[ао]|оформлен[ао])"
    r"|время\s+(?:успешно\s+)?забронирован[оа]"
    r"|слот\s+забронирован"
    r"|место\s+забронирован[оа]"
    r")",
    re.IGNORECASE,
)

_FORBIDDEN_BOOKING_KZ_RE = re.compile(
    r"(?:"
    r"сіз\s+(?:сәтті\s+)?жазылдыңыз"
    r"|сиз\s+(?:сатти\s+)?жазылдыныз"
    r"|біз\s+сізді\s+жаздық"
    r"|(?:мен\s+)?(?:сізді\s+)?(?:жаздым|жазып\s+қойдым|жазып\s+жатырмын|тіркедім|тіркеп\s+қойдым|тіркеп\s+жатырмын)"
    r"|сізді\s+жазамын"
    r"|жазылу(?:ыңыз)?\s+(?:сәтті\s+)?расталды"
    r"|жазылып\s+қойдыңыз"
    r"|бронь\s+(?:сәтті\s+)?(?:расталды|жасалды)"
    r"|орын\s+брондалды"
    r"|уақыт\s+брондалды"
    r")",
    re.IGNORECASE,
)

_SAFE_CONFIRMATION_RU = (
    "Ваша заявка принята и передана менеджеру — он свяжется с вами для подтверждения времени."
)
_SAFE_CONFIRMATION_KZ = (
    "Өтініміңіз қабылданып, менеджерге жіберілді — ол сізбен хабарласып, уақытты растайды."
)


def sanitize_booking_confirmation(reply_text: str, lang: Language) -> tuple[str, bool]:
    """Replace forbidden 'you are booked' statements in RU/KZ with manager-confirmation text."""
    if not reply_text:
        return reply_text, False

    has_ru = bool(_FORBIDDEN_BOOKING_RU_RE.search(reply_text))
    has_kz = bool(_FORBIDDEN_BOOKING_KZ_RE.search(reply_text))
    if not has_ru and not has_kz:
        return reply_text, False

    cleaned = reply_text
    if has_ru:
        cleaned = _FORBIDDEN_BOOKING_RU_RE.sub(
            "ваша заявка передана менеджеру для подтверждения",
            cleaned,
        )
    if has_kz:
        cleaned = _FORBIDDEN_BOOKING_KZ_RE.sub(
            "өтініміңіз менеджерге растау үшін жіберілді",
            cleaned,
        )

    # Ensure manager confirmation is explicitly stated
    lowered = cleaned.lower()
    if lang == "kz" and "менеджер" not in lowered:
        cleaned = f"{cleaned.rstrip('.! ')} — {_SAFE_CONFIRMATION_KZ}"
    elif lang == "ru" and "менеджер" not in lowered:
        cleaned = f"{cleaned.rstrip('.! ')} — {_SAFE_CONFIRMATION_RU}"

    return cleaned, True


# --- RU & KZ premature "lead accepted / booked" filter (when lead is NOT saved yet) ---

_PREMATURE_ACCEPTANCE_RU_RE = re.compile(
    r"(?:"
    r"(?:ваша\s+)?заявк[ау](?:\s+[^.!?]{0,80})?\s+(?:успешно\s+)?(?:принят[ао]|оформлен[ао]|создан[ао]|зарегистрирован[ао]|передан[ао])"
    r"|принял[аи]?\s+(?:вашу\s+)?заявку"
    r"|передал[аи]?\s+(?:вашу\s+)?заявку\s+менеджеру"
    r"|(?:я|мы)\s+вас\s+(?:успешно\s+|уже\s+)?(?:записал[аи]?|записываю|записываем|запишу|запишем)"
    r"|\b(?:записал[аи]?|записываю|записываем|запишу)\s+вас\b"
    r"|\b(?:я\s+)?(?:уже\s+)?(?:записал[аи]?|записываю)\b"
    r"|вы\s+(?:успешно\s+)?(?:записан[ыа]?|записались)"
    r"|менеджер\s+(?:скоро|в\s+ближайшее\s+время)?\s*(?:свяжется|перезвонит)\s+с\s+вами"
    r")",
    re.IGNORECASE,
)

_PREMATURE_ACCEPTANCE_KZ_RE = re.compile(
    r"(?:"
    r"өтінім(?:іңіз)?(?:\s+[^.!?]{0,80})?\s+(?:сәтті\s+)?(?:қабылданды|тіркелді|рәсімделді|жіберілді)"
    r"|өтініш(?:іңіз)?(?:\s+[^.!?]{0,80})?\s+(?:қабылданды|тіркелді|жіберілді)"
    r"|(?:мен\s+)?(?:сізді\s+)?(?:жаздым|жазып\s+қойдым|жазып\s+жатырмын|тіркедім|тіркеп\s+қойдым|тіркеп\s+жатырмын)"
    r"|сізді\s+жазамын"
    r"|сіз\s+(?:сәтті\s+)?жазылдыңыз|сиз\s+(?:сатти\s+)?жазылдыныз|жазылып\s+қойдыңыз"
    r"|менеджер(?:іміз)?\s+(?:растау\s+үшін\s+)?(?:сізге|сізбен)\s+(?:жақын\s+арада\s+)?(?:хабарласады|байланысады)"
    r")",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def has_premature_lead_acceptance(text: str) -> bool:
    """Return True if `text` claims a lead was already accepted/submitted/booked in RU or KZ."""
    if not text:
        return False
    return bool(
        _PREMATURE_ACCEPTANCE_RU_RE.search(text)
        or _PREMATURE_ACCEPTANCE_KZ_RE.search(text)
    )


def sanitize_premature_lead_acceptance(
    reply_text: str,
    fallback_prompt: str,
) -> tuple[str, bool]:
    """Strip premature 'lead accepted / booked' sentences when a lead has NOT been persisted yet."""
    if not has_premature_lead_acceptance(reply_text):
        return reply_text, False

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(reply_text.strip()) if s.strip()]
    kept = [s for s in sentences if not has_premature_lead_acceptance(s)]
    cleaned = " ".join(kept).strip()

    # If stripping removed everything or left only a short greeting without a question/prompt,
    # append or replace with the code-generated missing-field prompt.
    has_actionable_prompt = bool(
        cleaned
        and (
            "?" in cleaned
            or any(
                kw in cleaned.lower()
                for kw in (
                    "укажите",
                    "напишите",
                    "подскажите",
                    "номер",
                    "телефон",
                    "имя",
                    "время",
                    "жазыңыз",
                    "жазып",
                    "нөмір",
                    "атыңыз",
                    "уақыт",
                )
            )
        )
    )
    if not cleaned:
        return fallback_prompt, True
    if not has_actionable_prompt:
        return f"{cleaned} {fallback_prompt}".strip(), True
    return cleaned, True


# --- RU & KZ free-slot availability promise filter ---

_FREE_SLOT_PROMISE_RU_RE = re.compile(
    r"(?:"
    r"(?:есть|имеются|имеется|доступн[ыо]|найдутся|будут)\s+(?:свободн\w+\s+)?(?:окошк\w*|окн\w*|слот\w*|мест[ао]?|время)\b"
    r"|\b(?:свободн\w+\s+)?(?:окошк\w*|слот\w*|мест[ао]?)\s+(?:есть|свободн\w*|доступн\w*)\b"
    r"|\b(?:завтра|сегодня|послезавтра|на\s+это\s+время)[^.!?]{0,40}\b(?:свободно|есть\s+(?:свободн\w+\s+)?(?:окошк\w*|окн\w*|слот\w*|мест[ао]?|время))\b"
    r")",
    re.IGNORECASE,
)

_FREE_SLOT_PROMISE_KZ_RE = re.compile(
    r"(?:"
    r"бос\s+(?:орын(?:дар)?|уақыт|слот(?:тар)?|терезе(?:лер)?)\s+бар\b"
    r"|\b(?:ертең|бүгін|бүрсігүні)[^.!?]{0,40}\bбос\s+(?:орын(?:дар)?|уақыт|слот(?:тар)?)\s+бар\b"
    r")",
    re.IGNORECASE,
)

_SAFE_SLOT_NOTE_RU = "Наличие свободного времени уточнит и подтвердит менеджер."
_SAFE_SLOT_NOTE_KZ = "Бос уақыттың бар-жоғын менеджер нақтылап, растайды."


def has_free_slot_promise(text: str) -> bool:
    """Return True if `text` affirmatively promises available booking slots in RU or KZ."""
    if not text:
        return False
    return bool(
        _FREE_SLOT_PROMISE_RU_RE.search(text)
        or _FREE_SLOT_PROMISE_KZ_RE.search(text)
    )


def sanitize_free_slot_promise(reply_text: str, lang: Language) -> tuple[str, bool]:
    """Replace any sentence promising free slots with a manager-confirmation note."""
    if not has_free_slot_promise(reply_text):
        return reply_text, False

    safe_note = _SAFE_SLOT_NOTE_KZ if lang == "kz" else _SAFE_SLOT_NOTE_RU
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(reply_text.strip()) if s.strip()]
    rebuilt: list[str] = []
    note_inserted = False

    for sentence in sentences:
        if has_free_slot_promise(sentence):
            if not note_inserted:
                rebuilt.append(safe_note)
                note_inserted = True
        else:
            rebuilt.append(sentence)

    return " ".join(rebuilt).strip() or safe_note, True


# --- Input & Draft Field Sanitization (anti-Prompt-Injection / length bounds) ---

MAX_USER_MESSAGE_CHARS = 1500
MAX_LEAD_NAME_CHARS = 80
MAX_LEAD_PHONE_CHARS = 32
MAX_LEAD_SERVICE_CHARS = 250
MAX_LEAD_TIME_CHARS = 120

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def sanitize_draft_field(raw: str | None, max_len: int) -> str | None:
    """Strip control characters/newlines, collapse whitespace, and cap field length."""
    if raw is None:
        return None
    cleaned = _CONTROL_CHARS_RE.sub(" ", raw)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    return cleaned[:max_len]


# --- Complete Lead Validation in Code ---


@dataclass
class LeadValidationResult:
    is_complete: bool
    missing_fields: list[str] = field(default_factory=list)
    invalid_fields: list[str] = field(default_factory=list)
    normalized_phone: str | None = None
    canonical_service: str | None = None
    normalized_preferred_time: str | None = None
    time_validation: TimeValidationResult = field(
        default_factory=lambda: TimeValidationResult(is_valid=True)
    )


def validate_lead_completeness(
    draft: LeadData,
    kb: KnowledgeBaseData,
    now: datetime,
) -> LeadValidationResult:
    """Code-level check of lead completeness: name, valid KZ phone, KB service, valid time."""
    missing: list[str] = []
    invalid: list[str] = []

    raw_name = (draft.name or "").strip()
    clean_name = sanitize_draft_field(raw_name, MAX_LEAD_NAME_CHARS) or ""
    if not raw_name:
        missing.append("name")
    elif (
        len(raw_name) > MAX_LEAD_NAME_CHARS
        or "\n" in raw_name
        or "\r" in raw_name
        or len(re.findall(r"[a-zа-яёәғқңөұүһі]", clean_name, re.IGNORECASE)) < 2
    ):
        invalid.append("name")

    norm_phone = normalize_kz_phone(draft.phone)
    if not draft.phone or not draft.phone.strip():
        missing.append("phone")
    elif not norm_phone:
        invalid.append("phone")

    matched_services = match_services_in_kb(draft.service, kb)
    canonical_service = (
        format_services_canonical(matched_services, "ru") if matched_services else None
    )
    if not draft.service or not draft.service.strip():
        missing.append("service")
    elif not canonical_service:
        invalid.append("service")

    raw_time = (draft.preferred_time or "").strip()
    time_check = validate_preferred_time(raw_time, now, kb.work_hours)
    norm_time: str | None = None
    if not raw_time:
        missing.append("preferred_time")
    elif len(raw_time) > MAX_LEAD_TIME_CHARS or not time_check.is_valid:
        invalid.append("preferred_time")
    else:
        norm_time = sanitize_draft_field(
            normalize_preferred_time(raw_time, now), MAX_LEAD_TIME_CHARS
        )

    is_complete = not missing and not invalid
    return LeadValidationResult(
        is_complete=is_complete,
        missing_fields=missing,
        invalid_fields=invalid,
        normalized_phone=norm_phone,
        canonical_service=canonical_service,
        normalized_preferred_time=norm_time,
        time_validation=time_check,
    )
