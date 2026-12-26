"""Application entry point wiring services -> core -> Telegram channel."""

from __future__ import annotations

import asyncio
import logging

from channels.telegram_bot import TelegramChannel
from config import load_settings
from core.agent import AdminAgent, GeminiLLMClient
from core.memory import ConversationMemory
from services.knowledge_base import KnowledgeBaseService
from services.leads_repo import LeadsRepository


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


async def run() -> None:
    setup_logging()
    logger = logging.getLogger("ai_admin_bot")
    settings = load_settings()

    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")
    if not settings.telegram_bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing in .env")

    kb_service = KnowledgeBaseService(
        use_mock=settings.use_mock_sheets,
        mock_kb_path=settings.mock_kb_path,
        spreadsheet_id=settings.google_sheets_id,
        credentials_file=settings.google_credentials_file,
        cache_ttl_seconds=settings.kb_cache_ttl_seconds,
    )
    leads_repo = LeadsRepository(
        use_mock=settings.use_mock_sheets,
        mock_leads_path=settings.mock_leads_path,
        spreadsheet_id=settings.google_sheets_id,
        credentials_file=settings.google_credentials_file,
    )
    memory = ConversationMemory(settings.sqlite_path)
    llm_client = GeminiLLMClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )
    agent = AdminAgent(
        llm_client=llm_client,
        kb_service=kb_service,
        leads_repo=leads_repo,
        memory=memory,
        timezone_name=settings.timezone_name,
        history_limit=settings.history_limit,
        dedup_window_minutes=settings.lead_dedup_window_minutes,
    )

    sent, failed = agent.retry_pending_leads()
    if sent or failed:
        logger.info("Startup pending leads retry: sent=%d failed=%d", sent, failed)

    channel = TelegramChannel(
        bot_token=settings.telegram_bot_token,
        admin_chat_id=settings.admin_chat_id,
        agent=agent,
    )
    logger.info(
        "Bot configured (model=%s, mock_sheets=%s, tz=%s)",
        settings.gemini_model,
        settings.use_mock_sheets,
        settings.timezone_name,
    )
    await channel.start()


if __name__ == "__main__":
    asyncio.run(run())
