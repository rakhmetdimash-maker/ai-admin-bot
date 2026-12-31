"""Telegram channel powered by aiogram 3 (polling), admin cards/alerts, and control commands."""

from __future__ import annotations

import asyncio
import logging
import time
from html import escape
from typing import Any, Awaitable, Callable

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from channels.base import (
    TELEGRAM_MAX_MESSAGE_LEN,
    BaseChannel,
    format_error_alert,
    format_escalation_alert,
    format_lead_card,
)
from core.agent import AdminAgent
from core.schemas import IncomingMessage
from core.validators import MAX_USER_MESSAGE_CHARS

logger = logging.getLogger(__name__)

TELEGRAM_SAFE_CHUNK_LEN = 4000


def split_telegram_chunks(text: str, max_len: int = TELEGRAM_SAFE_CHUNK_LEN) -> list[str]:
    """Split text into chunks safely below Telegram's 4096-character limit."""
    if not text:
        return []
    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in text.split("\n"):
        while len(line) > max_len:
            if current:
                chunks.append("\n".join(current))
                current = []
                current_len = 0
            chunks.append(line[:max_len])
            line = line[max_len:]

        added_len = len(line) + (1 if current else 0)
        if current and current_len + added_len > max_len:
            chunks.append("\n".join(current))
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len += added_len

    if current:
        chunks.append("\n".join(current))
    return chunks


class MessageDebouncer:
    """Coalesces rapid consecutive messages from the same user within bounded batch/time limits."""

    def __init__(
        self,
        delay_seconds: float = 2.5,
        *,
        max_batch_size: int = 5,
        max_wait_seconds: float = 8.0,
        max_merged_chars: int = MAX_USER_MESSAGE_CHARS,
    ) -> None:
        self.delay_seconds = delay_seconds
        self.max_batch_size = max(1, max_batch_size)
        self.max_wait_seconds = max(delay_seconds, max_wait_seconds)
        self.max_merged_chars = max_merged_chars
        self._buffers: dict[str, list[tuple[IncomingMessage, Any]]] = {}
        self._first_seen: dict[str, float] = {}
        self._timers: dict[str, asyncio.Task[None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    @staticmethod
    def merge_batch(
        batch: list[tuple[IncomingMessage, Any]],
        max_merged_chars: int = MAX_USER_MESSAGE_CHARS,
    ) -> tuple[IncomingMessage, Any]:
        texts = [item.text.strip() for item, _ in batch if item.text and item.text.strip()]
        joined = "\n".join(texts)
        if max_merged_chars > 0 and len(joined) > max_merged_chars:
            joined = joined[:max_merged_chars]
        has_media = any(item.has_media for item, _ in batch)
        media_type = next((item.media_type for item, _ in batch if item.has_media and item.media_type), None)
        last_incoming, last_ctx = batch[-1]
        merged = IncomingMessage(
            channel=last_incoming.channel,
            user_id=last_incoming.user_id,
            text=joined,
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
        now_mono = time.monotonic()
        buf = self._buffers.setdefault(uid, [])
        if not buf:
            self._first_seen[uid] = now_mono
        buf.append((incoming, context))

        prev_task = self._timers.get(uid)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()

        elapsed = now_mono - self._first_seen.get(uid, now_mono)
        force_immediate = (
            len(buf) >= self.max_batch_size or elapsed >= self.max_wait_seconds
        )
        wait_delay = (
            0.0
            if force_immediate
            else min(self.delay_seconds, max(0.0, self.max_wait_seconds - elapsed))
        )

        async def _delayed_flush() -> None:
            try:
                if wait_delay > 0:
                    await asyncio.sleep(wait_delay)
            except asyncio.CancelledError:
                return

            batch = self._buffers.pop(uid, [])
            self._first_seen.pop(uid, None)
            self._timers.pop(uid, None)
            if not batch:
                return

            merged, last_ctx = self.merge_batch(batch, self.max_merged_chars)
            lock = self._locks.setdefault(uid, asyncio.Lock())
            try:
                async with lock:
                    try:
                        await on_flush(merged, last_ctx)
                    except Exception:
                        logger.exception("Error while processing debounced batch for user %s", uid)
            finally:
                if (
                    uid not in self._buffers
                    and uid not in self._timers
                    and not lock.locked()
                ):
                    self._locks.pop(uid, None)

        self._timers[uid] = asyncio.create_task(_delayed_flush())

    def cancel_all(self) -> None:
        for task in self._timers.values():
            if not task.done():
                task.cancel()
        self._timers.clear()
        self._buffers.clear()
        self._first_seen.clear()
        self._locks.clear()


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

            if message.chat.type != "private":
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
                await message.answer(
                    f"❌ Не удалось обновить базу знаний: <code>{escape(str(exc)[:300])}</code>"
                )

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
                    f"▶️ Бот снова активен в чате с пользователем <code>{escape(target_id[:64])}</code>."
                )
            else:
                await message.answer(
                    f"ℹ️ Пользователь <code>{escape(target_id[:64])}</code> не находился в режиме молчания."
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
            entries = ["⏸ <b>Чаты на паузе после эскалации:</b>"]
            for row in muted_rows:
                uid = str(row["user_id"])[:64]
                name = str(row.get("client_name") or "без имени")[:120]
                uname = f" (@{str(row['username'])[:64]})" if row.get("username") else ""
                phone = f", {str(row['phone'])[:32]}" if row.get("phone") else ""
                reason = str(row.get("escalation_reason") or "—")[:240]
                entries.append(
                    f"• <code>{escape(uid)}</code> — {escape(name)}{escape(uname)}{escape(phone)}\n"
                    f"  Причина: {escape(reason)}\n"
                    f"  Вернуть: <code>/resume {escape(uid)}</code>"
                )
            for chunk in split_telegram_chunks("\n".join(entries)):
                await message.answer(chunk)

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
                for chunk in split_telegram_chunks(escape(result.reply_text)):
                    await message.answer(chunk)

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

        @self.router.message(
            F.chat.type == "private",
            F.text | F.photo | F.video | F.voice | F.audio | F.document,
        )
        async def handle_client_message(message: Message) -> None:
            # Ignore slash commands
            if message.text and message.text.startswith("/"):
                return
            incoming = build_incoming_from_telegram(message)
            if incoming is None:
                return
            await self.debouncer.push(incoming, message, _process_incoming)

    async def send_message(self, user_id: str, text: str) -> None:
        for chunk in split_telegram_chunks(escape(text)):
            await self.bot.send_message(chat_id=int(user_id), text=chunk)

    async def notify_admin(self, text: str) -> None:
        if self.admin_chat_id is None:
            logger.warning("ADMIN_CHAT_ID is not set; skipping admin notification.")
            return
        try:
            chunks = split_telegram_chunks(text, max_len=TELEGRAM_MAX_MESSAGE_LEN)
            for chunk in chunks:
                await self.bot.send_message(
                    chat_id=self.admin_chat_id,
                    text=chunk,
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
