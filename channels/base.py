"""Abstract messaging channel contract and shared HTML admin notification formatters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from html import escape

from core.schemas import EscalationAlert, IncomingMessage, SystemErrorAlert
from services.leads_repo import LeadRecord


def _format_client_contact(
    *,
    user_id: str,
    client_name: str | None = None,
    username: str | None = None,
    profile_url: str | None = None,
    phone: str | None = None,
) -> list[str]:
    lines: list[str] = [f"<b>User ID:</b> <code>{escape(user_id)}</code>"]
    if client_name:
        lines.append(f"<b>Имя:</b> {escape(client_name)}")

    clean_username = username.lstrip("@") if username else None
    if clean_username:
        link = profile_url or f"https://t.me/{clean_username}"
        lines.append(
            f'<b>Контакт:</b> @{escape(clean_username)} (<a href="{escape(link)}">открыть профиль</a>)'
        )
    elif profile_url:
        label = client_name or f"клиент {user_id}"
        lines.append(f'<b>Профиль:</b> <a href="{escape(profile_url)}">{escape(label)}</a>')

    if phone:
        lines.append(f"<b>Телефон:</b> <code>{escape(phone)}</code>")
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
        f"<b>Канал:</b> {escape(alert.channel)}",
        *contact_lines,
        f"<b>Причина:</b> {escape(alert.reason)}",
        f"<b>Сообщение:</b> {escape(alert.last_message)}",
        "",
        f"Бот поставлен на паузу в этом чате. Вернуть бота: <code>/resume {escape(alert.user_id)}</code>",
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
        if clean_username:
            extra_contact.append(f"<b>Telegram:</b> @{escape(clean_username)}")
        elif incoming.profile_url:
            extra_contact.append(
                f'<b>Профиль:</b> <a href="{escape(incoming.profile_url)}">открыть чат</a>'
            )

    lines = [
        header,
        f"<b>Дата/время:</b> {escape(lead.created_at)}",
        f"<b>Канал:</b> {escape(lead.channel)}",
        f"<b>User ID:</b> <code>{escape(lead.user_id)}</code>",
        *extra_contact,
        f"<b>Имя:</b> {escape(lead.name)}",
        f"<b>Телефон:</b> <code>{escape(lead.phone)}</code>",
        f"<b>Услуга:</b> {escape(lead.service)}",
        f"<b>Желаемое время:</b> {escape(lead.preferred_time)}",
        f"<b>Статус:</b> {escape(lead.status)}",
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
        f"<b>Источник:</b> <code>{escape(alert.error_source)}</code>",
        f"<b>Канал:</b> {escape(alert.channel)}",
        *contact_lines,
        f"<b>Ошибка:</b> <code>{escape(alert.error_detail[:400])}</code>",
        f"<b>Сообщение клиента:</b> {escape(alert.last_message)}",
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
