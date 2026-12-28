"""Telegram channel powered by aiogram 3 (polling), admin cards/alerts, and control commands."""

from __future__ import annotations

import asyncio
import logging
from html import escape
from typing import Any, Awaitable, Callable

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from channels.base import (
    BaseChannel,
    format_error_alert,
    format_escalation_alert,
    format_lead_card,
)
from core.agent import AdminAgent
from core.schemas import IncomingMessage

logger = logging.getLogger(__name__)


class MessageDebouncer:
    """Coalesces rapid consecutive messages from the same user within `delay_seconds` into one turn."""

    def __init__(self, delay_seconds: float = 2.5) -> None:
        self.delay_seconds = delay_seconds
        self._buffers: dict[str, list[tuple[IncomingMessage, Any]]] = {}
        self._timers: dict[str, asyncio.Task[None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    @staticmethod
    def merge_batch(batch: list[tuple[IncomingMessage, Any]]) -> tuple[IncomingMessage, Any]:
        texts = [item.text.strip() for item, _ in batch if item.text and item.text.strip()]
        has_media = any(item.has_media for item, _ in batch)
        media_type = next((item.media_type for item, _ in batch if item.has_media and item.media_type), None)
        last_incoming, last_ctx = batch[-1]
        merged = IncomingMessage(
            channel=last_incoming.channel,
            user_id=last_incoming.user_id,
            text="\n".join(texts),
            user_name=last_incoming.user_name,
            username=last_incoming.username,
            profile_url=last_incoming.profile_url,
            has_media=has_media,
            media_type=media_type,
        )
        return merged, last_ctx

    async def push(
        self,
        incoming: IncomingMessage,
        context: Any,
        on_flush: Callable[[IncomingMessage, Any], Awaitable[None]],
    ) -> None:
        uid = incoming.user_id
        self._buffers.setdefault(uid, []).append((incoming, context))

        prev_task = self._timers.get(uid)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()

        async def _delayed_flush() -> None:
            try:
                await asyncio.sleep(self.delay_seconds)
            except asyncio.CancelledError:
                return

            batch = self._buffers.pop(uid, [])
            self._timers.pop(uid, None)
            if not batch:
                return

            merged, last_ctx = self.merge_batch(batch)
            lock = self._locks.setdefault(uid, asyncio.Lock())
            async with lock:
                try:
                    await on_flush(merged, last_ctx)
                except Exception:
                    logger.exception("Error while processing debounced batch for user %s", uid)

        self._timers[uid] = asyncio.create_task(_delayed_flush())

    def cancel_all(self) -> None:
        for task in self._timers.values():
            if not task.done():
                task.cancel()
        self._timers.clear()
        self._buffers.clear()


def build_incoming_from_telegram(message: Message) -> IncomingMessage | None:
    """Convert an aiogram Message into a channel-agnostic IncomingMessage."""
    if not message.from_user:
        return None

    user = message.from_user
    user_id = str(user.id)
    username = user.username
    profile_url = f"https://t.me/{username}" if username else f"tg://user?id={user_id}"

    has_media = False
    media_type: str | None = None
    text = (message.text or message.caption or "").strip()

    if message.photo:
        has_media = True
        media_type = "фото"
    elif message.video:
        has_media = True
        media_type = "видео"
    elif message.voice or message.audio:
        has_media = True
        media_type = "аудио"
    elif message.document:
        has_media = True
        media_type = "документ"

    if not text and not has_media:
        return None

    return IncomingMessage(
        channel="telegram",
        user_id=user_id,
        text=text,
        user_name=user.full_name or None,
        username=username,
        profile_url=profile_url,
        has_media=has_media,
        media_type=media_type,
    )


class TelegramChannel(BaseChannel):
    """aiogram 3 polling bot serving client demos and owner notifications."""

    channel_name = "telegram"

    def __init__(
        self,
        *,
        bot_token: str,
        admin_chat_id: int | None,
        agent: AdminAgent,
        debounce_seconds: float = 2.5,
    ) -> None:
        if not bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required to start TelegramChannel.")
        self.admin_chat_id = admin_chat_id
        self.agent = agent
        self.debouncer = MessageDebouncer(delay_seconds=debounce_seconds)
        self.bot = Bot(
            token=bot_token,
            default=DefaultBotProperties(parse_mode=ParseMode.HTML),
        )
        self.dp = Dispatcher()
        self.router = Router()
        self._register_handlers()
        self.dp.include_router(self.router)

    def _is_admin(self, message: Message) -> bool:
        if self.admin_chat_id is None:
            return False
        chat_match = message.chat.id == self.admin_chat_id
        user_match = bool(message.from_user and message.from_user.id == self.admin_chat_id)
        return chat_match or user_match

    def _register_handlers(self) -> None:
        @self.router.message(Command("start"))
        async def cmd_start(message: Message) -> None:
            if self._is_admin(message):
                await message.answer(
                    "👋 Панель администратора активна.\n"
                    "Команды:\n"
                    "• <code>/reload</code> — обновить прайс и FAQ из базы знаний\n"
                    "• <code>/resume &lt;user_id&gt;</code> — вернуть бота в чат после эскалации\n"
                    "• <code>/muted</code> — список чатов на паузе\n"
                    "• <code>/retry_leads</code> — доотправить неотправленные заявки"
                )
                return

            await message.answer(
                "Здравствуйте! Сәлеметсіз бе! 👋\n"
                "Я ИИ-администратор детейлинг-студии. Подскажу цены, график работы и помогу оформить заявку на русском или казахском."
            )

        @self.router.message(Command("reload"))
        async def cmd_reload(message: Message) -> None:
            if not self._is_admin(message):
                return
            try:
                kb = await asyncio.to_thread(self.agent.kb_service.reload)
                hours = kb.work_hours.format_range() if kb.work_hours else "не указан"
                await message.answer(
                    f"🔄 База знаний обновлена.\n"
                    f"Услуг в прайсе: <b>{len(kb.prices)}</b>\n"
                    f"Записей FAQ: <b>{len(kb.faq)}</b>\n"
                    f"График работы: <b>{escape(hours)}</b>"
                )
            except Exception as exc:
                logger.exception("Admin /reload failed")
                await message.answer(f"❌ Не удалось обновить базу знаний: <code>{escape(str(exc))}</code>")

        @self.router.message(Command(commands=["resume", "unmute"]))
        async def cmd_resume(message: Message, command: CommandObject) -> None:
            if not self._is_admin(message):
                return
            target_id = (command.args or "").strip()
            if not target_id:
                await message.answer("Укажите user_id клиента: <code>/resume 123456789</code>")
                return
            unmuted = await asyncio.to_thread(
                self.agent.memory.unmute, self.channel_name, target_id
            )
            if unmuted:
                await message.answer(
                    f"▶️ Бот снова активен в чате с пользователем <code>{escape(target_id)}</code>."
                )
            else:
                await message.answer(
                    f"ℹ️ Пользователь <code>{escape(target_id)}</code> не находился в режиме молчания."
                )

        @self.router.message(Command("muted"))
        async def cmd_muted(message: Message) -> None:
            if not self._is_admin(message):
                return
            muted_rows = await asyncio.to_thread(
                self.agent.memory.list_muted, self.channel_name
            )
            if not muted_rows:
                await message.answer("✅ Сейчас нет чатов на паузе.")
                return
            lines = ["⏸ <b>Чаты на паузе после эскалации:</b>"]
            for row in muted_rows:
                uid = row["user_id"]
                name = row.get("client_name") or "без имени"
                uname = f" (@{row['username']})" if row.get("username") else ""
                phone = f", {row['phone']}" if row.get("phone") else ""
                reason = row.get("escalation_reason") or "—"
                lines.append(
                    f"• <code>{escape(uid)}</code> — {escape(name)}{escape(uname)}{escape(phone)}\n"
                    f"  Причина: {escape(reason)}\n"
                    f"  Вернуть: <code>/resume {escape(uid)}</code>"
                )
            await message.answer("\n".join(lines))

        @self.router.message(Command("retry_leads"))
        async def cmd_retry_leads(message: Message) -> None:
            if not self._is_admin(message):
                return
            sent, failed = await asyncio.to_thread(self.agent.retry_pending_leads)
            await message.answer(
                f"🔁 Повторная отправка заявок завершена: отправлено <b>{sent}</b>, ошибок <b>{failed}</b>."
            )

        async def _process_incoming(incoming: IncomingMessage, message: Message) -> None:
            result = await asyncio.to_thread(self.agent.handle_message, incoming)

            if result.reply_text:
                await message.answer(escape(result.reply_text))

            if result.lead_created is not None:
                card = format_lead_card(
                    result.lead_created,
                    incoming=incoming,
                    pending_retry=result.lead_pending_retry,
                )
                await self.notify_admin(card)

            if result.escalation_alert is not None:
                await self.notify_admin(format_escalation_alert(result.escalation_alert))

            if result.error_alert is not None:
                await self.notify_admin(format_error_alert(result.error_alert))

        @self.router.message(F.text | F.photo | F.video | F.voice | F.audio | F.document)
        async def handle_client_message(message: Message) -> None:
            # Ignore admin commands or unrecognized slash commands from admin chat
            if message.text and message.text.startswith("/"):
                return
            incoming = build_incoming_from_telegram(message)
            if incoming is None:
                return
            await self.debouncer.push(incoming, message, _process_incoming)

    async def send_message(self, user_id: str, text: str) -> None:
        await self.bot.send_message(chat_id=int(user_id), text=escape(text))

    async def notify_admin(self, text: str) -> None:
        if self.admin_chat_id is None:
            logger.warning("ADMIN_CHAT_ID is not set; skipping admin notification.")
            return
        try:
            await self.bot.send_message(
                chat_id=self.admin_chat_id,
                text=text,
                disable_web_page_preview=True,
            )
        except Exception:
            logger.exception("Failed to send notification to ADMIN_CHAT_ID=%s", self.admin_chat_id)

    async def start(self) -> None:
        logger.info("Starting Telegram bot polling...")
        try:
            await self.dp.start_polling(self.bot)
        finally:
            self.debouncer.cancel_all()
            await self.bot.session.close()
