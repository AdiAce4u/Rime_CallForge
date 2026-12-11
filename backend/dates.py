"""
Pure multilingual date resolution and spoken formatting utilities for Saarthi.

Supports English, Hindi (Devanagari & Romanized), and Spanish single dates,
relative days, weekdays, and timezone-aware `today_for(session)` calculation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import re
from typing import Any, Dict, Optional, Tuple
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

    # Do not match bare weekday when followed by "after next" (deferred to hybrid extractor)
    if re.search(rf"{_BOUNDARY_L}(?:{_WEEKDAY_REGEX_ALT})\s+after\s+next{_BOUNDARY_R}", lower):
        return None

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


def spoken_date_range(start_iso: str, end_iso: str, lang: str = "eng") -> str:
    """
    Format an ISO date range for voice output without relative labels or weekdays
    (e.g. '12 to 15 December', '12 al 15 de diciembre', '12 से 15 दिसंबर').
    """
    norm_lang = lang if lang in ("eng", "hin", "spa") else "eng"
    try:
        d1 = date.fromisoformat(start_iso)
        d2 = date.fromisoformat(end_iso)
    except (TypeError, ValueError):
        return f"{start_iso} to {end_iso}"

    m1 = _SPOKEN_MONTHS[norm_lang][d1.month]
    m2 = _SPOKEN_MONTHS[norm_lang][d2.month]
    if d1.year == d2.year and d1.month == d2.month:
        if norm_lang == "hin":
            return f"{d1.day} से {d2.day} {m2}"
        if norm_lang == "spa":
            return f"{d1.day} al {d2.day} de {m2}"
        return f"{d1.day} to {d2.day} {m2}"

    if norm_lang == "hin":
        return f"{d1.day} {m1} से {d2.day} {m2}"
    if norm_lang == "spa":
        return f"{d1.day} de {m1} al {d2.day} de {m2}"
    return f"{d1.day} {m1} to {d2.day} {m2}"


@dataclass(frozen=True)
class DateRangeMatch:
    """Resolved ISO date pair and matched character span in the source text."""

    start_iso: str
    end_iso: str
    span_start: int
    span_end: int


_RANGE_BAD_AFTER_RE = re.compile(
    r"^\s*(?:people|passengers?|persons?|guests?|adults?|nights?|days?|"
    r"रातें?|रात|दिन|raat|raatein|din|यात्री|लोग|मेहमान|"
    r"noches?|días?|dias|pasajeros?|personas?|huéspedes?|"
    r"rupees?|dollars?|euros?|rs\.?|inr|usd|eur|₹|\$|€)",
    re.IGNORECASE,
)
_RANGE_BAD_BEFORE_RE = re.compile(
    r"(?:[$₹€£]|rs\.?|inr|usd|eur)\s*$",
    re.IGNORECASE,
)


def _prev_month(year: int, month: int) -> Tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def _next_month(year: int, month: int) -> Tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def _parse_range_endpoint(
    raw_atom: str,
    today: date,
    lang: str,
) -> Tuple[Optional[date], Optional[int], Optional[int], bool]:
    """
    Parse one endpoint of a date range.
    Returns (resolved_date_or_none, explicit_month_or_none, day_num_or_none, is_bare_day).
    """
    atom = re.sub(r"\s+", " ", raw_atom.strip()).lower()
    if not atom:
        return None, None, None, False

    m_iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", atom)
    if m_iso:
        try:
            d = date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            return d, d.month, d.day, False
        except ValueError:
            return None, None, None, False

    m_md = re.fullmatch(
        rf"({_MONTH_REGEX_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?",
        atom,
    )
    if m_md:
        m_num = _MONTH_NUMBERS.get(m_md.group(1))
        d_num = int(m_md.group(2))
        y_num = int(m_md.group(3)) if m_md.group(3) else None
        iso = _resolve_month_day(m_md.group(1), d_num, today, y_num)
        return (date.fromisoformat(iso) if iso else None), m_num, d_num, False

    m_dm = re.fullmatch(
        rf"(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:(?:of|de)\s+)?({_MONTH_REGEX_ALT})"
        rf"(?:\s+(?:de\s+)?(\d{{4}})|\s*,\s*(\d{{4}}))?",
        atom,
    )
    if m_dm:
        d_num = int(m_dm.group(1))
        m_num = _MONTH_NUMBERS.get(m_dm.group(2))
        yr_str = m_dm.group(3) or m_dm.group(4)
        y_num = int(yr_str) if yr_str else None
        iso = _resolve_month_day(m_dm.group(2), d_num, today, y_num)
        return (date.fromisoformat(iso) if iso else None), m_num, d_num, False

    m_bare = re.fullmatch(r"(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?", atom)
    if m_bare:
        d_num = int(m_bare.group(1))
        if 1 <= d_num <= 31:
            return None, None, d_num, True
        return None, None, None, False

    iso_rel = resolve_date(atom, today=today, lang=lang)
    if iso_rel:
        d = date.fromisoformat(iso_rel)
        return d, d.month, d.day, False
    return None, None, None, False


def resolve_date_range(
    text: str,
    today: date,
    lang: str = "eng",
    allow_monthless: bool = False,
) -> Optional[DateRangeMatch]:
    """
    Match and resolve a multilingual date range (EN / ES / HI) into ISO start/end
    dates plus character span. Returns None when no valid range pattern matches.
    """
    norm = normalize_digits(text or "")
    if not norm.strip():
        return None

    atom_iso = r"\d{4}-\d{2}-\d{2}"
    atom_md = rf"(?:{_MONTH_REGEX_ALT})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{4}})?"
    atom_dm = (
        rf"(?:the\s+)?\d{{1,2}}(?:st|nd|rd|th)?\s+(?:(?:of|de)\s+)?(?:{_MONTH_REGEX_ALT})"
        rf"(?:\s+(?:de\s+)?\d{{4}}|\s*,\s*\d{{4}})?"
    )
    atom_bare = r"(?:the\s+)?\d{1,2}(?:st|nd|rd|th)?"
    atom_rel = (
        r"day\s+after\s+tomorrow|pasado\s+mañana|pasado\s+manana|"
        r"tomorrow|mañana|manana|today|tonight|hoy|आज|कल|परसों|परसो|aaj|kal|parso"
    )
    atom_wd = (
        rf"(?:(?:next|अगले|अगला|अगली|agle|agla|agli|(?:el\s+)?(?:próximo|proximo|siguiente))\s+)?(?:{_WEEKDAY_REGEX_ALT})"
    )
    atom_pat = rf"(?:{atom_iso}|{atom_md}|{atom_dm}|{atom_rel}|{atom_wd}|{atom_bare})"

    patterns = (
        # ES: "desde el 12 hasta el 15 de diciembre", "del 12 al 15 de diciembre"
        rf"{_BOUNDARY_L}(?:desde(?:\s+el)?|del)\s+(?P<start>{atom_pat})\s+(?:al|hasta(?:\s+el)?)\s+(?P<end>{atom_pat}){_BOUNDARY_R}",
        rf"{_BOUNDARY_L}(?P<start>{atom_pat})\s+(?:al|hasta(?:\s+el)?)\s+(?P<end>{atom_pat}){_BOUNDARY_R}",
        # HI / Hinglish: "20 दिसंबर से 23 दिसंबर तक", "12 से 15 दिसंबर", "12 se 15 December"
        rf"{_BOUNDARY_L}(?P<start>{atom_pat})\s+(?:से|se)\s+(?P<end>{atom_pat})(?:\s+(?:तक|tak))?{_BOUNDARY_R}",
        # EN: "from 12th to 15th December", "12-15 Dec", "December 12 to 15", "from the 12th till the 15th of December"
        rf"{_BOUNDARY_L}(?:from\s+)?(?P<start>{atom_pat})\s+(?:to|till|until)\s+(?:the\s+)?(?P<end>{atom_pat}){_BOUNDARY_R}",
        rf"{_BOUNDARY_L}(?P<start>\d{{1,2}}(?:st|nd|rd|th)?)\s*-\s*(?P<end>{atom_dm}|{atom_bare}){_BOUNDARY_R}",
    )

    for pat in patterns:
        for m in re.finditer(pat, norm, flags=re.IGNORECASE):
            s_raw = m.group("start")
            e_raw = m.group("end")

            # Do not split an ISO date like 2026-12-15 on "-"
            if "-" in m.group(0) and re.search(r"\d{4}-\d{2}-\d{2}", norm[max(0, m.start() - 5): m.end() + 5]):
                if re.fullmatch(r"\d{1,2}", s_raw.strip()):
                    continue

            d_start, m_start, day_start, bare_start = _parse_range_endpoint(s_raw, today, lang)
            d_end, m_end, day_end, bare_end = _parse_range_endpoint(e_raw, today, lang)

            if bare_start and bare_end:
                if not allow_monthless:
                    continue
                if _RANGE_BAD_AFTER_RE.match(norm[m.end():]) or _RANGE_BAD_BEFORE_RE.search(norm[:m.start()]):
                    continue
                if day_start is None or day_end is None:
                    continue
                base_y, base_m = (today.year, today.month) if day_start >= today.day else _next_month(today.year, today.month)
                try:
                    d_start = date(base_y, base_m, day_start)
                except ValueError:
                    continue
                if day_end < day_start and day_start >= 25 and day_end <= 7:
                    end_y, end_m = _next_month(base_y, base_m)
                else:
                    end_y, end_m = base_y, base_m
                try:
                    d_end = date(end_y, end_m, day_end)
                except ValueError:
                    continue
            elif bare_start and d_end is not None and day_start is not None:
                if day_start > d_end.day:
                    prev_y, prev_m = _prev_month(d_end.year, d_end.month)
                    try:
                        d_start = date(prev_y, prev_m, day_start)
                    except ValueError:
                        continue
                else:
                    try:
                        d_start = date(d_end.year, d_end.month, day_start)
                    except ValueError:
                        continue
            elif bare_end and d_start is not None and day_end is not None:
                if _RANGE_BAD_AFTER_RE.match(norm[m.end():]):
                    continue
                try:
                    d_end = date(d_start.year, d_start.month, day_end)
                except ValueError:
                    continue
            elif d_start is not None and d_end is not None:
                if m_start and m_end and m_end < m_start and d_end < d_start and d_end.year == d_start.year:
                    try:
                        d_end = date(d_start.year + 1, d_end.month, d_end.day)
                    except ValueError:
                        pass

            if d_start is not None and d_end is not None:
                return DateRangeMatch(
                    start_iso=d_start.isoformat(),
                    end_iso=d_end.isoformat(),
                    span_start=m.start(),
                    span_end=m.end(),
                )

    return None


def resolve_ordinal_with_anchor(text: str, today: date, anchor: Optional[date] = None) -> Optional[str]:
    """Resolve an ordinal day phrase without month (e.g. 'the 16th') using an anchor month/year."""
    norm = normalize_digits(re.sub(r"\s+", " ", (text or "").strip())).lower()
    if not norm:
        return None
    m = re.search(rf"{_BOUNDARY_L}(?:the\s+|el\s+)?(\d{{1,2}})(?:st|nd|rd|th){_BOUNDARY_R}", norm)
    if not m:
        m = re.search(rf"{_BOUNDARY_L}(?:the\s+|el\s+)(\d{{1,2}}){_BOUNDARY_R}", norm)
    if not m:
        return None
    if _RANGE_BAD_AFTER_RE.match(norm[m.end():]):
        return None
    day_num = int(m.group(1))
    if day_num < 1 or day_num > 31:
        return None
    ref = anchor if anchor is not None else today
    try:
        cand = date(ref.year, ref.month, day_num)
    except ValueError:
        return None
    if anchor is None and cand < today:
        ny, nm = _next_month(today.year, today.month)
        try:
            cand = date(ny, nm, day_num)
        except ValueError:
            return None
    return cand.isoformat()
