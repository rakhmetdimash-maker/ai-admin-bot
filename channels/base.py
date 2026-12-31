"""Abstract messaging channel contract and shared HTML admin notification formatters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from html import escape

from core.schemas import EscalationAlert, IncomingMessage, SystemErrorAlert
from services.leads_repo import LeadRecord


TELEGRAM_MAX_MESSAGE_LEN = 4096
MAX_ALERT_MESSAGE_PREVIEW = 800
MAX_ALERT_REASON_LEN = 500


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}…"


def _is_safe_profile_url(url: str | None) -> bool:
    if not url:
        return False
    return url.startswith(("https://", "tg://"))


def _format_client_contact(
    *,
    user_id: str,
    client_name: str | None = None,
    username: str | None = None,
    profile_url: str | None = None,
    phone: str | None = None,
) -> list[str]:
    lines: list[str] = [f"<b>User ID:</b> <code>{escape(_truncate(user_id, 64))}</code>"]
    if client_name:
        lines.append(f"<b>Имя:</b> {escape(_truncate(client_name, 120))}")

    clean_username = username.lstrip("@") if username else None
    safe_profile = profile_url if _is_safe_profile_url(profile_url) else None
    if clean_username:
        link = safe_profile or f"https://t.me/{clean_username}"
        lines.append(
            f'<b>Контакт:</b> @{escape(_truncate(clean_username, 64))} '
            f'(<a href="{escape(link)}">открыть профиль</a>)'
        )
    elif safe_profile:
        label = _truncate(client_name or f"клиент {user_id}", 120)
        lines.append(f'<b>Профиль:</b> <a href="{escape(safe_profile)}">{escape(label)}</a>')

    if phone:
        lines.append(f"<b>Телефон:</b> <code>{escape(_truncate(phone, 32))}</code>")
    return lines


def format_escalation_alert(alert: EscalationAlert) -> str:
    """Format an escalation alert with user_id, name, @username/profile link, and phone."""
    header = "🚨 <b>Эскалация — нужен менеджер</b>"
    contact_lines = _format_client_contact(
        user_id=alert.user_id,
        client_name=alert.client_name,
        username=alert.username,
        profile_url=alert.profile_url,
        phone=alert.phone,
    )
    body = [
        header,
        f"<b>Канал:</b> {escape(_truncate(alert.channel, 32))}",
        *contact_lines,
        f"<b>Причина:</b> {escape(_truncate(alert.reason, MAX_ALERT_REASON_LEN))}",
        f"<b>Сообщение:</b> {escape(_truncate(alert.last_message, MAX_ALERT_MESSAGE_PREVIEW))}",
        "",
        f"Бот поставлен на паузу в этом чате. Вернуть бота: <code>/resume {escape(_truncate(alert.user_id, 64))}</code>",
    ]
    return "\n".join(body)


def format_lead_card(
    lead: LeadRecord,
    *,
    incoming: IncomingMessage | None = None,
    pending_retry: bool = False,
) -> str:
    """Format a new lead notification card for the business owner."""
    header = "✅ <b>Новая заявка</b>"
    if pending_retry:
        header += "\n⚠️ <i>Временный сбой записи в таблицу — заявка в очереди на повторную отправку (/retry_leads)</i>"

    extra_contact: list[str] = []
    if incoming is not None:
        clean_username = incoming.username.lstrip("@") if incoming.username else None
        safe_profile = (
            incoming.profile_url if _is_safe_profile_url(incoming.profile_url) else None
        )
        if clean_username:
            extra_contact.append(f"<b>Telegram:</b> @{escape(_truncate(clean_username, 64))}")
        elif safe_profile:
            extra_contact.append(
                f'<b>Профиль:</b> <a href="{escape(safe_profile)}">открыть чат</a>'
            )

    lines = [
        header,
        f"<b>Дата/время:</b> {escape(_truncate(lead.created_at, 64))}",
        f"<b>Канал:</b> {escape(_truncate(lead.channel, 32))}",
        f"<b>User ID:</b> <code>{escape(_truncate(lead.user_id, 64))}</code>",
        *extra_contact,
        f"<b>Имя:</b> {escape(_truncate(lead.name, 120))}",
        f"<b>Телефон:</b> <code>{escape(_truncate(lead.phone, 32))}</code>",
        f"<b>Услуга:</b> {escape(_truncate(lead.service, 300))}",
        f"<b>Желаемое время:</b> {escape(_truncate(lead.preferred_time, 120))}",
        f"<b>Статус:</b> {escape(_truncate(lead.status, 64))}",
    ]
    return "\n".join(lines)


def format_error_alert(alert: SystemErrorAlert) -> str:
    """Format a transient technical error alert (chat stays unmuted)."""
    contact_lines = _format_client_contact(
        user_id=alert.user_id,
        client_name=alert.client_name,
        username=alert.username,
        profile_url=alert.profile_url,
    )
    lines = [
        "⚠️ <b>Временный технический сбой</b>",
        f"<b>Источник:</b> <code>{escape(_truncate(alert.error_source, 32))}</code>",
        f"<b>Канал:</b> {escape(_truncate(alert.channel, 32))}",
        *contact_lines,
        f"<b>Ошибка:</b> <code>{escape(_truncate(alert.error_detail, 400))}</code>",
        f"<b>Сообщение клиента:</b> {escape(_truncate(alert.last_message, MAX_ALERT_MESSAGE_PREVIEW))}",
        "",
        "<i>Режим молчания НЕ включён — клиенту отправлен fallback-ответ.</i>",
    ]
    return "\n".join(lines)


class BaseChannel(ABC):
    """Base contract for any messaging transport (Telegram, WhatsApp Cloud API, Green-API)."""

    channel_name: str = "base"

    @abstractmethod
    async def start(self) -> None:
        """Start listening for incoming client messages."""

    @abstractmethod
    async def send_message(self, user_id: str, text: str) -> None:
        """Send a text reply to a client."""

    @abstractmethod
    async def notify_admin(self, text: str) -> None:
        """Send a notification card or alert to the business owner/admin."""
