"""Application configuration loaded strictly from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else BASE_DIR / path


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    admin_chat_id: int | None
    gemini_api_key: str
    gemini_model: str
    use_mock_sheets: bool
    google_sheets_id: str
    google_credentials_file: Path
    kb_cache_ttl_seconds: int
    sqlite_path: Path
    mock_kb_path: Path
    mock_leads_path: Path
    timezone_name: str
    history_limit: int
    lead_dedup_window_minutes: int

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Load settings from `.env` (if present) and process environment."""
    dotenv_path = Path(env_file) if env_file is not None else BASE_DIR / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    admin_raw = os.getenv("ADMIN_CHAT_ID", "").strip()
    admin_chat_id = int(admin_raw) if admin_raw.lstrip("-").isdigit() else None

    return Settings(
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        admin_chat_id=admin_chat_id,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite",
        use_mock_sheets=_as_bool(os.getenv("USE_MOCK_SHEETS"), default=True),
        google_sheets_id=os.getenv("GOOGLE_SHEETS_ID", "").strip(),
        google_credentials_file=_resolve_path(
            os.getenv("GOOGLE_CREDENTIALS_FILE", "service_account.json")
        ),
        kb_cache_ttl_seconds=_as_int(os.getenv("KB_CACHE_TTL_SECONDS"), 300),
        sqlite_path=_resolve_path(os.getenv("SQLITE_PATH", "data/bot.db")),
        mock_kb_path=_resolve_path(os.getenv("MOCK_KB_PATH", "data/mock_kb.json")),
        mock_leads_path=_resolve_path(
            os.getenv("MOCK_LEADS_PATH", "data/mock_leads.json")
        ),
        timezone_name=os.getenv("TIMEZONE", "Asia/Almaty").strip() or "Asia/Almaty",
        history_limit=_as_int(os.getenv("HISTORY_LIMIT"), 10),
        lead_dedup_window_minutes=_as_int(os.getenv("LEAD_DEDUP_WINDOW_MINUTES"), 60),
    )
