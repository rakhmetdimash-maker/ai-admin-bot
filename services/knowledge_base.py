"""Knowledge Base service backed by Google Sheets (Prices, FAQ) or mock JSON."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import gspread
from google.oauth2.service_account import Credentials
from pydantic import BaseModel, Field

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
]

_TIME_RANGE_RE = re.compile(
    r"(\d{1,2}):(\d{2})\s*(?:[-–—]|до|-ден)\s*(\d{1,2}):(\d{2})",
    re.IGNORECASE,
)
_PRICE_NUMBER_RE = re.compile(r"\b(\d{1,3}(?:[\s\u00a0]\d{3})+|\d{4,7})\b")


class KnowledgeBaseError(RuntimeError):
    """Raised when the knowledge base cannot be loaded."""


class PriceItem(BaseModel):
    service_ru: str
    service_kz: str = ""
    price_kzt: int
    price_label: str = ""
    duration: str = ""
    notes: str = ""

    @property
    def display_price(self) -> str:
        return self.price_label or f"{self.price_kzt:,} ₸".replace(",", " ")

    def allowed_item_prices_kzt(self) -> set[int]:
        """All legitimate KZT price variants for this single service item."""
        vals: set[int] = set()
        if self.price_kzt > 0:
            vals.add(self.price_kzt)
        for text in (self.price_label, self.notes):
            for match in _PRICE_NUMBER_RE.findall(text or ""):
                digits = re.sub(r"[\s\u00a0]+", "", match)
                if digits.isdigit():
                    val = int(digits)
                    if val >= 1000:
                        vals.add(val)
        return vals


class FaqItem(BaseModel):
    topic: str = ""
    question_ru: str = ""
    answer_ru: str = ""
    question_kz: str = ""
    answer_kz: str = ""


class WorkHours(BaseModel):
    open_hour: int
    open_minute: int = 0
    close_hour: int
    close_minute: int = 0
    open_weekdays: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])
    raw_text_ru: str = ""
    raw_text_kz: str = ""

    @property
    def open_minutes(self) -> int:
        return self.open_hour * 60 + self.open_minute

    @property
    def close_minutes(self) -> int:
        return self.close_hour * 60 + self.close_minute

    def format_range(self) -> str:
        return f"{self.open_hour:02d}:{self.open_minute:02d}–{self.close_hour:02d}:{self.close_minute:02d}"


class KnowledgeBaseData(BaseModel):
    prices: list[PriceItem] = Field(default_factory=list)
    faq: list[FaqItem] = Field(default_factory=list)
    work_hours: WorkHours | None = None

    def allowed_prices_kzt(self) -> set[int]:
        """Collect all legitimate KZT amounts mentioned in the KB prices & notes."""
        allowed: set[int] = set()
        for item in self.prices:
            if item.price_kzt > 0:
                allowed.add(item.price_kzt)
            for text in (item.price_label, item.notes):
                for match in _PRICE_NUMBER_RE.findall(text or ""):
                    digits = re.sub(r"[\s\u00a0]+", "", match)
                    if digits.isdigit():
                        val = int(digits)
                        if val >= 1000:
                            allowed.add(val)
        return allowed

    def all_service_names(self) -> list[str]:
        names: list[str] = []
        for item in self.prices:
            if item.service_ru:
                names.append(item.service_ru)
            if item.service_kz:
                names.append(item.service_kz)
        return names

    def to_prompt_text(self) -> str:
        lines: list[str] = ["=== ПРАЙС-ЛИСТ (Prices) ==="]
        for idx, item in enumerate(self.prices, start=1):
            kz_part = f" / KZ: {item.service_kz}" if item.service_kz else ""
            dur_part = f" | Длительность: {item.duration}" if item.duration else ""
            note_part = f" | Примечание: {item.notes}" if item.notes else ""
            lines.append(
                f"{idx}. {item.service_ru}{kz_part} — {item.display_price}{dur_part}{note_part}"
            )

        lines.append("\n=== БАЗА ЗНАНИЙ / FAQ ===")
        for item in self.faq:
            topic_tag = f"[{item.topic}] " if item.topic else ""
            if item.question_ru or item.answer_ru:
                lines.append(f"- {topic_tag}RU: {item.question_ru} -> {item.answer_ru}")
            if item.question_kz or item.answer_kz:
                lines.append(f"  KZ: {item.question_kz} -> {item.answer_kz}")

        return "\n".join(lines)


def _parse_int_price(raw: Any) -> int:
    if isinstance(raw, (int, float)):
        return int(raw)
    digits = re.sub(r"[^\d]", "", str(raw or ""))
    return int(digits) if digits else 0


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {str(k).strip().lower(): v for k, v in row.items()}


def _pick(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        val = row.get(key.lower())
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _parse_work_hours(faq_items: list[FaqItem]) -> WorkHours | None:
    """Extract operating hours from FAQ entries (no hardcoded schedule in code)."""
    candidates = sorted(
        faq_items,
        key=lambda f: 0
        if f.topic.lower() in {"schedule", "hours", "график", "work_hours"}
        else 1,
    )
    for item in candidates:
        combined = " ".join(
            part
            for part in (item.question_ru, item.answer_ru, item.question_kz, item.answer_kz)
            if part
        )
        match = _TIME_RANGE_RE.search(combined)
        if not match:
            continue
        open_h, open_m, close_h, close_m = (int(g) for g in match.groups())
        valid_open = 0 <= open_h <= 23 and 0 <= open_m <= 59
        valid_close = (0 <= close_h <= 23 and 0 <= close_m <= 59) or (
            close_h == 24 and close_m == 0
        )
        if not (valid_open and valid_close):
            continue

        lowered = combined.lower()
        weekdays = [0, 1, 2, 3, 4, 5, 6]
        if any(tok in lowered for tok in ("пн–пт", "пн-пт", "будни", "дс–жм", "дс-жм")):
            weekdays = [0, 1, 2, 3, 4]
        elif any(tok in lowered for tok in ("пн–сб", "пн-сб", "дс–сб", "дс-сб")):
            weekdays = [0, 1, 2, 3, 4, 5]

        return WorkHours(
            open_hour=open_h,
            open_minute=open_m,
            close_hour=close_h,
            close_minute=close_m,
            open_weekdays=weekdays,
            raw_text_ru=item.answer_ru,
            raw_text_kz=item.answer_kz,
        )
    return None


class KnowledgeBaseService:
    """Loads Prices and FAQ with an in-memory TTL cache and admin reload."""

    def __init__(
        self,
        *,
        use_mock: bool = True,
        mock_kb_path: Path | str = Path("data/mock_kb.json"),
        spreadsheet_id: str = "",
        credentials_file: Path | str = Path("service_account.json"),
        cache_ttl_seconds: int = 300,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.use_mock = use_mock
        self.mock_kb_path = Path(mock_kb_path)
        self.spreadsheet_id = spreadsheet_id
        self.credentials_file = Path(credentials_file)
        self.cache_ttl_seconds = cache_ttl_seconds
        self._time_fn = time_fn or time.monotonic
        self._cache: KnowledgeBaseData | None = None
        self._cached_at: float = 0.0
        self._gspread_client: gspread.Client | None = None
        self._lock = threading.Lock()

    def get_kb(self, force_reload: bool = False) -> KnowledgeBaseData:
        with self._lock:
            now = self._time_fn()
            if (
                not force_reload
                and self._cache is not None
                and (now - self._cached_at) < self.cache_ttl_seconds
            ):
                return self._cache

            data = self._load_mock() if self.use_mock else self._load_sheets()
            self._cache = data
            self._cached_at = now
            return data

    def reload(self) -> KnowledgeBaseData:
        """Force cache invalidation and reload from source."""
        with self._lock:
            self._cache = None
            self._cached_at = 0.0
            now = self._time_fn()
            data = self._load_mock() if self.use_mock else self._load_sheets()
            self._cache = data
            self._cached_at = now
            return data

    def invalidate(self) -> None:
        with self._lock:
            self._cache = None
            self._cached_at = 0.0

    def _load_mock(self) -> KnowledgeBaseData:
        try:
            raw = json.loads(self.mock_kb_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise KnowledgeBaseError(
                f"Failed to read mock KB from {self.mock_kb_path}: {exc}"
            ) from exc
        return self._build_kb(raw.get("prices", []), raw.get("faq", []))

    def _fetch_worksheets(self, *, force_reauth: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if force_reauth or self._gspread_client is None:
            creds = Credentials.from_service_account_file(
                str(self.credentials_file), scopes=SCOPES
            )
            self._gspread_client = gspread.authorize(creds)
        sheet = self._gspread_client.open_by_key(self.spreadsheet_id)
        prices_rows = sheet.worksheet("Prices").get_all_records()
        faq_rows = sheet.worksheet("FAQ").get_all_records()
        return prices_rows, faq_rows

    def _load_sheets(self) -> KnowledgeBaseData:
        if not self.spreadsheet_id:
            raise KnowledgeBaseError("GOOGLE_SHEETS_ID is not configured.")
        if not self.credentials_file.exists():
            raise KnowledgeBaseError(
                f"Google credentials file not found: {self.credentials_file}"
            )
        try:
            try:
                prices_rows, faq_rows = self._fetch_worksheets()
            except Exception:
                prices_rows, faq_rows = self._fetch_worksheets(force_reauth=True)
        except Exception as exc:
            raise KnowledgeBaseError(
                f"Failed to load Knowledge Base from Google Sheets: {exc}"
            ) from exc

        return self._build_kb(prices_rows, faq_rows)

    def _build_kb(
        self, prices_raw: list[dict[str, Any]], faq_raw: list[dict[str, Any]]
    ) -> KnowledgeBaseData:
        prices: list[PriceItem] = []
        for row in prices_raw:
            norm = _normalize_row(row)
            service_ru = _pick(norm, "service_ru", "service", "услуга", "название")
            service_kz = _pick(norm, "service_kz", "қызмет", "услуга_kz")
            if not service_ru and not service_kz:
                continue
            price_label = _pick(norm, "price_label", "цена_текст")
            raw_price = norm.get("price_kzt") or norm.get("price") or norm.get("цена") or price_label
            price_kzt = _parse_int_price(raw_price)
            prices.append(
                PriceItem(
                    service_ru=service_ru or service_kz,
                    service_kz=service_kz,
                    price_kzt=price_kzt,
                    price_label=price_label,
                    duration=_pick(norm, "duration", "длительность", "время"),
                    notes=_pick(norm, "notes", "примечание", "комментарий"),
                )
            )

        faq: list[FaqItem] = []
        for row in faq_raw:
            norm = _normalize_row(row)
            q_ru = _pick(norm, "question_ru", "question", "вопрос")
            a_ru = _pick(norm, "answer_ru", "answer", "ответ")
            q_kz = _pick(norm, "question_kz", "сұрақ")
            a_kz = _pick(norm, "answer_kz", "жауап")
            if not any((q_ru, a_ru, q_kz, a_kz)):
                continue
            faq.append(
                FaqItem(
                    topic=_pick(norm, "topic", "тема", "category"),
                    question_ru=q_ru,
                    answer_ru=a_ru,
                    question_kz=q_kz,
                    answer_kz=a_kz,
                )
            )

        work_hours = _parse_work_hours(faq)
        return KnowledgeBaseData(prices=prices, faq=faq, work_hours=work_hours)
