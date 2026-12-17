"""Generate one user's digest or poll for scheduled daily digests."""
import argparse
import asyncio
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from sqlalchemy import select

from module_agent.auth.adapters.database.models import AgentUserModel
from module_agent.auth.domain.user import ResearchProfile
from module_agent.digest.adapters.recall import SharedDigestFeed
from module_agent.digest.factory import build_digest_feed, build_digest_service
from module_agent.literature.adapters.sources.http_client import literature_http_client_manager
from module_agent.shared.database.session import async_session_factory, database_engine
from module_agent.shared.llm.qwen_client import qwen_client_manager
from module_agent.shared.logging import logger


async def generate_due(feed: SharedDigestFeed, top_k: int, max_fetch: int, hour: int) -> None:
    async with async_session_factory() as session:
        accounts = (await session.execute(
            select(AgentUserModel.id, AgentUserModel.research_profile)
            .where(AgentUserModel.onboarding_completed.is_(True))
        )).all()
    for user_id, data in accounts:
        try:
            profile = ResearchProfile.model_validate(data)
            local_time = datetime.now(UTC).astimezone(ZoneInfo(profile.timezone))
            if not profile.digest_enabled or not profile.research_topics or local_time.hour < hour:
                continue
            async with async_session_factory.begin() as session:
                await build_digest_service(session, feed).generate_digest(user_id, top_k, max_fetch)
        except Exception as exc:
            logger.warning("Scheduled research digest failed ({})", type(exc).__name__)


async def run(args: argparse.Namespace) -> None:
    feed = build_digest_feed()
    try:
        if args.user_id:
            async with async_session_factory.begin() as session:
                report = await build_digest_service(session, feed).generate_digest(
                    args.user_id, args.top_k, args.max_fetch, refresh=args.refresh,
                )
            print(report.markdown_summary)
        elif args.watch:
            while True:
                try:
                    await generate_due(feed, args.top_k, args.max_fetch, args.hour)
                except Exception as exc:
                    logger.warning("Research digest polling failed ({})", type(exc).__name__)
                await asyncio.sleep(60)
        else:
            await generate_due(feed, args.top_k, args.max_fetch, args.hour)
    finally:
        await qwen_client_manager.close()
        await literature_http_client_manager.close()
        await database_engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate personalized research digests")
    parser.add_argument("user_id", nargs="?")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-fetch", type=int, default=25)
    parser.add_argument("--hour", type=int, default=8, choices=range(24), metavar="0–23")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.user_id and args.watch:
        parser.error("--watch schedules all subscribed accounts and cannot be used with a user ID")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
