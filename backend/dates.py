"""
Pure multilingual date resolution and spoken formatting utilities for Saarthi.

Supports English, Hindi (Devanagari & Romanized), and Spanish single dates,
relative days, weekdays, and timezone-aware `today_for(session)` calculation.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import re
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TIMEZONE = "Asia/Kolkata"

_DEVANAGARI_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")

# Unicode-safe token boundaries (avoid Python \b pitfalls on Devanagari vowel matras)
_BOUNDARY_L = r"(?<![A-Za-z0-9_\u0900-\u097F])"
_BOUNDARY_R = r"(?![A-Za-z0-9_\u0900-\u097F])"

_MONTH_NUMBERS: Dict[str, int] = {
    # English full & 3-letter (+ sept)
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
    # Spanish
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9, "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
    # Hindi (Devanagari)
    "जनवरी": 1,
    "फ़रवरी": 2, "फरवरी": 2,
    "मार्च": 3,
    "अप्रैल": 4,
    "मई": 5,
    "जून": 6,
    "जुलाई": 7,
    "अगस्त": 8,
    "सितंबर": 9, "सितम्बर": 9,
    "अक्तूबर": 10, "अक्टूबर": 10,
    "नवंबर": 11, "नवम्बर": 11,
    "दिसंबर": 12, "दिसम्बर": 12,
    # Common Romanized Hindi
    "janvari": 1, "janwari": 1,
    "farvari": 2, "farwari": 2,
    "aprail": 4,
    "joon": 6,
    "julai": 7,
    "agast": 8,
    "sitambar": 9, "sitamber": 9,
    "aktubar": 10, "aktoobar": 10,
    "navambar": 11, "nawambar": 11,
    "disambar": 12, "disamber": 12,
}

_MONTH_REGEX_ALT = "|".join(
    sorted((re.escape(k) for k in _MONTH_NUMBERS.keys()), key=len, reverse=True)
)

_WEEKDAY_NUMBERS: Dict[str, int] = {
    # English
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
    # Spanish
    "lunes": 0, "martes": 1, "miércoles": 2, "miercoles": 2, "jueves": 3,
    "viernes": 4, "sábado": 5, "sabado": 5, "domingo": 6,
    # Hindi (Devanagari)
    "सोमवार": 0, "मंगलवार": 1, "बुधवार": 2,
    "गुरुवार": 3, "बृहस्पतिवार": 3, "वीरवार": 3,
    "शुक्रवार": 4, "शनिवार": 5, "रविवार": 6, "इतवार": 6,
    # Romanized Hindi
    "somvar": 0, "somwar": 0,
    "mangalvar": 1, "mangalwar": 1,
    "budhvar": 2, "budhwar": 2,
    "guruvar": 3, "guruwar": 3,
    "shukravar": 4, "shukrawar": 4,
    "shanivar": 5, "shaniwar": 5,
    "ravivar": 6, "raviwar": 6,
}

_WEEKDAY_REGEX_ALT = "|".join(
    sorted((re.escape(k) for k in _WEEKDAY_NUMBERS.keys()), key=len, reverse=True)
)

_SPOKEN_MONTHS: Dict[str, tuple[str, ...]] = {
    "eng": (
        "", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ),
    "hin": (
        "", "जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून",
        "जुलाई", "अगस्त", "सितंबर", "अक्तूबर", "नवंबर", "दिसंबर",
    ),
    "spa": (
        "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
        "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
    ),
}

_SPOKEN_WEEKDAYS: Dict[str, tuple[str, ...]] = {
    "eng": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "hin": ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"),
    "spa": ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"),
}

_RELATIVE_LABELS: Dict[str, Dict[int, str]] = {
    "eng": {0: "today", 1: "tomorrow"},
    "hin": {0: "आज", 1: "कल"},
    "spa": {0: "hoy", 1: "mañana"},
}


def normalize_digits(text: str) -> str:
    """Convert Devanagari digits (०-९) to ASCII digits (0-9)."""
    return (text or "").translate(_DEVANAGARI_TO_ASCII)


def validate_timezone(tz_name: Optional[str]) -> str:
    """Validate an IANA timezone name against zoneinfo, falling back to DEFAULT_TIMEZONE."""
    if not tz_name or not isinstance(tz_name, str):
        return DEFAULT_TIMEZONE
    candidate = tz_name.strip()
    if not candidate:
        return DEFAULT_TIMEZONE
    try:
        ZoneInfo(candidate)
        return candidate
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return DEFAULT_TIMEZONE


def today_for(session_or_tz: Any = None, now: Optional[datetime] = None) -> date:
    """Compute today's calendar date in the session's (or string's) IANA timezone."""
    tz_name: Optional[str] = None
    if isinstance(session_or_tz, str):
        tz_name = session_or_tz
    elif session_or_tz is not None:
        tz_name = getattr(session_or_tz, "tz", None)
        if tz_name is None and hasattr(session_or_tz, "state"):
            tz_name = getattr(session_or_tz.state, "tz", None)

    valid_tz = validate_timezone(tz_name)
    utc_now = now if now is not None else datetime.now(timezone.utc)
    if utc_now.tzinfo is None:
        utc_now = utc_now.replace(tzinfo=timezone.utc)
    return utc_now.astimezone(ZoneInfo(valid_tz)).date()


def _resolve_month_day(month_token: str, day_num: int, today: date, explicit_year: Optional[int] = None) -> Optional[str]:
    month_num = _MONTH_NUMBERS.get(month_token.lower())
    if not month_num or day_num < 1 or day_num > 31:
        return None
    if explicit_year is not None:
        try:
            return date(explicit_year, month_num, day_num).isoformat()
        except ValueError:
            return None

    start_year = today.year if (month_num, day_num) >= (today.month, today.day) else today.year + 1
    for offset in range(4):
        try:
            return date(start_year + offset, month_num, day_num).isoformat()
        except ValueError:
            continue
    return None


def resolve_date(text: str, today: date, lang: str = "eng") -> Optional[str]:
    """
    Resolve a single date expression in English, Hindi, or Spanish into an ISO
    YYYY-MM-DD string relative to `today`. Returns None if unparseable or an
    invalid calendar date.
    """
    _ = lang
    cleaned = normalize_digits(re.sub(r"\s+", " ", (text or "").strip()))
    if not cleaned:
        return None
    lower = cleaned.lower()

    # 1. ISO input passthrough (validate calendar date)
    m_iso = re.search(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)", lower)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))).isoformat()
        except ValueError:
            return None

    # 2. Month + Day or Day + Month (EN / ES / HI)
    m_md = re.search(
        rf"{_BOUNDARY_L}({_MONTH_REGEX_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?{_BOUNDARY_R}",
        lower,
    )
    if m_md:
        explicit_y = int(m_md.group(3)) if m_md.group(3) else None
        return _resolve_month_day(m_md.group(1), int(m_md.group(2)), today, explicit_y)

    m_dm = re.search(
        rf"{_BOUNDARY_L}(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:(?:of|de)\s+)?({_MONTH_REGEX_ALT})"
        rf"(?:\s+(?:de\s+)?(\d{{4}})|\s*,\s*(\d{{4}}))?{_BOUNDARY_R}",
        lower,
    )
    if m_dm:
        yr_str = m_dm.group(3) or m_dm.group(4)
        explicit_y = int(yr_str) if yr_str else None
        return _resolve_month_day(m_dm.group(2), int(m_dm.group(1)), today, explicit_y)

    # 3. Relative days (check multi-word phrases before single-word tokens)
    relative_rules: tuple[tuple[str, int], ...] = (
        (r"day\s+after\s+tomorrow|pasado\s+mañana|pasado\s+manana|परसों|परसो|parson|parso", 2),
        (r"tomorrow|mañana|manana|कल|kal", 1),
        (r"today|tonight|hoy|आज|aaj", 0),
    )
    for pattern, delta in relative_rules:
        if re.search(rf"{_BOUNDARY_L}(?:{pattern}){_BOUNDARY_R}", lower):
            return (today + timedelta(days=delta)).isoformat()

    # 4. "next <weekday>" -> occurrence in the following calendar week (Mon..Sun)
    m_next_wd = re.search(
        rf"{_BOUNDARY_L}(?:next|अगले|अगला|अगली|agle|agla|agli|(?:el\s+)?(?:próximo|proximo|siguiente))\s+"
        rf"({_WEEKDAY_REGEX_ALT}){_BOUNDARY_R}",
        lower,
    )
    if m_next_wd:
        target_wd = _WEEKDAY_NUMBERS[m_next_wd.group(1)]
        days_to_next_monday = 7 - today.weekday()
        return (today + timedelta(days=days_to_next_monday + target_wd)).isoformat()

    m_es_post_next = re.search(
        rf"{_BOUNDARY_L}(?:el\s+)?({_WEEKDAY_REGEX_ALT})\s+(?:que\s+viene|próximo|proximo|siguiente){_BOUNDARY_R}",
        lower,
    )
    if m_es_post_next:
        target_wd = _WEEKDAY_NUMBERS[m_es_post_next.group(1)]
        days_to_next_monday = 7 - today.weekday()
        return (today + timedelta(days=days_to_next_monday + target_wd)).isoformat()

    # 5. Bare weekday -> next occurrence strictly after today
    m_bare_wd = re.search(rf"{_BOUNDARY_L}({_WEEKDAY_REGEX_ALT}){_BOUNDARY_R}", lower)
    if m_bare_wd:
        target_wd = _WEEKDAY_NUMBERS[m_bare_wd.group(1)]
        delta = (target_wd - today.weekday()) % 7
        if delta == 0:
            delta = 7
        return (today + timedelta(days=delta)).isoformat()

    return None


def spoken_date(iso: str, lang: str = "eng", today: Optional[date] = None) -> str:
    """Format an ISO date for voice output in eng/hin/spa, adding weekday/relative cue within 7 days."""
    norm_lang = lang if lang in ("eng", "hin", "spa") else "eng"
    try:
        parsed = date.fromisoformat(iso)
    except (TypeError, ValueError):
        return str(iso)

    month_name = _SPOKEN_MONTHS[norm_lang][parsed.month]
    if norm_lang == "spa":
        base = f"{parsed.day} de {month_name}"
    else:
        base = f"{parsed.day} {month_name}"

    if today is not None:
        diff = (parsed - today).days
        if 0 <= diff <= 7:
            prefix = _RELATIVE_LABELS[norm_lang].get(diff)
            if prefix is None:
                prefix = _SPOKEN_WEEKDAYS[norm_lang][parsed.weekday()]
            return f"{prefix}, {base}"

    return base
