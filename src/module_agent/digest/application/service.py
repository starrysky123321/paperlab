import asyncio
import re
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5
from zoneinfo import ZoneInfo

from module_agent.digest.adapters.recall import DigestSourcesUnavailable
from module_agent.digest.application.ranking import (
    TOPIC_ALIASES, aware, distinct, matches, merge_candidates, paper_keys,
    preference_signals, quality_score,
)
from module_agent.digest.domain.models import (
    DigestItem, DigestPaperCandidate, DigestRepository, PaperExplanation, PaperFeedFetcher, ResearchDigestReport,
)
from module_agent.literature.application.integrity import PaperIntegrityService
from module_agent.literature.domain.integrity import title_integrity
from module_agent.literature.domain.normalization import normalize_title, paper_feature_tags
from module_agent.literature.domain.query import LiteratureQueryPlanner
from module_agent.literature.domain.ranking import PaperRelevanceScorer
from module_agent.literature.domain.search import PaperSearchResult, SearchRequest
from module_agent.memory.application.service import MemoryService
from module_agent.memory.domain.long_term import FeedbackAction, PaperFeedbackRecord, UserResearchProfile
from module_agent.venue_catalog.application.quality import VenueQualityService


class ReasonGenerator(Protocol):
    async def explain(self, entries: list[dict]) -> dict[str, PaperExplanation]: ...


class ResearchSignals(Protocol):
    async def scores(self, papers: list[DigestPaperCandidate]) -> dict[str, float]: ...


def _response_paper(paper: DigestPaperCandidate) -> PaperSearchResult:
    return PaperSearchResult(
        source=paper.source, source_id=paper.arxiv_id, title=paper.title, doi=paper.doi,
        abstract=paper.abstract, authors=paper.authors, venue=paper.venue,
        publication_date=paper.published_at.date(), publication_type="article" if paper.formally_published else "preprint",
    )


def _abstract_excerpt(abstract: str) -> str:
    text = " ".join(abstract.split())
    sentences = re.split(r"(?<=[。！？])|(?<=[.!?])\s+", text)
    method_pattern = (
        r"\b(?:we|this (?:paper|work|study)) (?:propos\w*|introduc\w*|present\w*|develop\w*|design\w*)\b"
        r"|本文提出|我们提出|本文构建"
    )
    result_pattern = (
        r"\b(?:results? (?:show|indicat\w*|demonstrat\w*)|outperform\w*|achiev\w*)\b"
        r"|结果表明|实验显示|结果显示"
    )
    method = next((sentence for sentence in sentences if re.search(method_pattern, sentence, re.I)), sentences[0])
    other_sentences = [sentence for sentence in sentences if sentence != method]
    finding = next((sentence for sentence in other_sentences if re.search(result_pattern, sentence, re.I)), "")
    if not finding:
        finding = next((
            sentence for sentence in other_sentences
            if re.search(r"\bevaluat\w*\b|评测|对照实验", sentence, re.I)
        ), "")
    if not finding and len(sentences) > 1 and method == sentences[0]:
        finding = sentences[1]
    excerpt = " ".join(part.strip() for part in (method, finding) if part.strip())
    if len(excerpt) <= 500:
        return excerpt
    clipped = excerpt[:497]
    if " " in clipped[-35:]:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip() + "…"


def _markdown(report: ResearchDigestReport) -> str:
    lines = [f"# 科研日报 · {report.digest_date}"]
    groups = report.topics_queried if any(item.topic for item in report.items) else [""]
    for topic in groups:
        lines.extend(["", f"## {topic}" if topic else "## 论文"])
        items = [item for item in report.items if item.topic == topic]
        if not items:
            lines.append("今天没有达到推荐门槛的新论文。")
        for item in items:
            title = f"[{item.title}]({item.landing_page_url})" if item.landing_page_url else item.title
            status = item.venue or "已发表" if item.formally_published else "预印本／发表状态未核验"
            lines.extend(["", f"### {title}", f"- {status} · {item.published_at.date()}"])
            if item.paper_summary:
                label = "摘要摘录（原文）" if item.summary_source == "abstract" else "论文概括"
                lines.append(f"- **{label}** {item.paper_summary}")
            if item.why_recommended and (item.reason_source == "llm" or not item.paper_summary):
                label = "阅读建议" if item.reason_source == "llm" else "入选依据"
                lines.append(f"- **{label}** {item.why_recommended}")
            if item.authors:
                lines.append(f"- 作者 {'、'.join(item.authors)}")
            if item.pdf_url:
                lines.append(f"- [PDF]({item.pdf_url})")
            lines.extend(f"- [代码链接]({url})" for url in item.github_urls)
            if item.selected_for_repro:
                lines.append("- 已选定复现")
    return "\n".join(lines)


def _dismissed_ids(feedback: list[PaperFeedbackRecord]) -> set[str]:
    return {event.paper_source_id.casefold() for event in feedback if event.action == FeedbackAction.DISMISSED}


def _is_dismissed(keys: set[str], dismissed: set[str]) -> bool:
    return any(
        key.split(":", 1)[1].casefold() in dismissed
        for key in keys if key.startswith(("id:", "doi:"))
    )


def _visible_report(report: ResearchDigestReport, dismissed: set[str]) -> ResearchDigestReport:
    if not dismissed:
        return report
    items = [item for item in report.items if not _is_dismissed(paper_keys(item), dismissed)]
    if len(items) == len(report.items):
        return report
    visible = report.model_copy(update={"items": items})
    visible.markdown_summary = _markdown(visible)
    return visible


class ResearchDigestService:
    def __init__(
        self, memory_service: MemoryService, fetcher: PaperFeedFetcher, repository: DigestRepository,
        *, planner: LiteratureQueryPlanner | None = None, relevance: PaperRelevanceScorer | None = None,
        integrity: PaperIntegrityService | None = None, reasons: ReasonGenerator | None = None,
        research_signals: ResearchSignals | None = None, venue_quality: VenueQualityService | None = None,
    ):
        self.memory_service = memory_service
        self.fetcher = fetcher
        self.repository = repository
        self.planner = planner
        self.relevance = relevance
        self.integrity = integrity
        self.reasons = reasons
        self.research_signals = research_signals
        self.venue_quality = venue_quality

    async def generate_digest(
        self, user_id: str, top_k: int | None = None, max_fetch: int = 25, *,
        refresh: bool = False, require_code: bool | None = None, per_topic_k: int | None = None,
    ) -> ResearchDigestReport:
        profile = await self.memory_service.get_or_create_profile(user_id)
        per_topic_k = per_topic_k if per_topic_k is not None else profile.digest_per_topic_k
        top_k = top_k if top_k is not None else max(1, len(profile.research_topics)) * per_topic_k
        require_code = require_code if require_code is not None else profile.digest_require_code
        if top_k < 1 or max_fetch < 1 or not 1 <= per_topic_k <= 10:
            raise ValueError("Recommendation and search limits must be positive")
        if not profile.digest_enabled or not profile.research_topics:
            raise ValueError("请先开启日报并订阅至少一个研究方向")
        now = datetime.now(UTC)
        day = now.astimezone(ZoneInfo(profile.timezone)).date().isoformat()
        existing = await self.repository.get_for_day(user_id, day)
        if existing and not refresh:
            return _visible_report(existing, _dismissed_ids(await self.memory_service.repository.list_feedback(user_id)))
        history = await self.repository.list_by_user(user_id, limit=30)
        shown = set().union(*(
            paper_keys(item) for report in history if report.digest_date != day for item in report.items
        ))
        feedback = await self.memory_service.repository.list_feedback(user_id)
        signals = preference_signals(feedback, now) if profile.personalization_enabled else {}
        dismissed = _dismissed_ids(feedback)
        semaphore = asyncio.Semaphore(3)

        async def recall(topic: str) -> tuple[list[str], list[DigestPaperCandidate], bool]:
            async with semaphore:
                return await self._recall_topic(topic, profile, signals, now, min(100, max_fetch))

        recalled = await asyncio.gather(*(recall(topic) for topic in profile.research_topics))
        if any(failed for _, _, failed in recalled):
            raise DigestSourcesUnavailable("论文数据源暂时不可用，请稍后重试")
        papers, keys, pools = merge_candidates([result[1] for result in recalled])
        requested_venues = {normalize_title(venue) for venue in profile.preferred_venues}
        matching_venues = set(requested_venues)
        if requested_venues and self.venue_quality:
            for venue in {paper.venue for paper in papers.values() if paper.venue}:
                if await self.venue_quality.matches_requested_venues(venue, profile.preferred_venues):
                    matching_venues.add(normalize_title(venue))

        venue_boost: dict[str, float] = {}
        if self.venue_quality:
            for name in {paper.venue for paper in papers.values() if paper.venue}:
                venue = await self.venue_quality.resolve_venue(name)
                if name and venue and any(
                    entry.ranking_system.casefold() in {"ccf", "core", "icore"}
                    and entry.level.casefold() in {"a", "a*"}
                    for entry in venue.rankings
                ):
                    venue_boost[name] = 0.2

        def eligible(key: str) -> bool:
            paper = papers[key]
            title_fact = title_integrity(paper.title, paper.source)
            text = normalize_title(f"{paper.title} {paper.abstract}")
            return (
                not keys[key].intersection(shown)
                and not _is_dismissed(keys[key], dismissed)
                and not paper.withdrawn and not (title_fact and title_fact.blocked)
                and timedelta(days=-1) <= now - aware(paper.published_at) <= timedelta(days=8)
                and bool(paper.abstract.strip() and paper.authors)
                and (profile.include_preprints or paper.formally_published)
                and (not (profile.require_code or require_code) or bool(paper.github_urls))
                and (not requested_venues or normalize_title(paper.venue or "") in matching_venues)
                and not any(matches(term, text) for term in profile.excluded_keywords)
                and quality_score(paper) + venue_boost.get(paper.venue or "", 0) >= 0.4
            )

        allowed = {key for key in papers if eligible(key)}

        async def rank(index: int, topic: str) -> list[tuple[float, str, list[str]]]:
            async with semaphore:
                return await self._rank_topic(
                    topic, recalled[index][0], [papers[key] for key in sorted(pools[index] & allowed)],
                    profile, signals, now,
                )

        ranked = await asyncio.gather(*(rank(index, topic) for index, topic in enumerate(profile.research_topics)))
        shortlist = list(dict.fromkeys(key for group in ranked for _, key, _ in group))
        author_boost = await self.research_signals.scores([papers[key] for key in shortlist]) if self.research_signals and shortlist else {}
        def boost(key: str) -> float:
            return author_boost.get(key, 0) + venue_boost.get(papers[key].venue or "", 0)

        blocked = set()
        if self.integrity and shortlist:
            verified, _ = await self.integrity.check_many([_response_paper(papers[key]) for key in shortlist])
            blocked = set(shortlist) - {paper.source_id for paper in verified}
        ranked = [
            sorted((row for row in group if row[1] not in blocked),
                   key=lambda row: (-(row[0] + boost(row[1])), row[1]))
            for group in ranked
        ]
        relevant_topics: dict[str, list[str]] = {}
        for topic, group in zip(profile.research_topics, ranked, strict=True):
            for _, key, _ in group:
                relevant_topics.setdefault(key, []).append(topic)

        used: set[str] = set()
        per_topic: list[list[DigestItem]] = [[] for _ in ranked]
        # Allocate scarce topics first and fill one position per topic in each pass.
        allocation = sorted(range(len(ranked)), key=lambda index: len(ranked[index]))
        for _ in range(min(top_k, per_topic_k)):
            for index in allocation:
                if len(used) >= top_k:
                    break
                entry = next((row for row in ranked[index] if row[1] not in used), None)
                if entry is None:
                    continue
                score, key, terms = entry
                topic = profile.research_topics[index]
                per_topic[index].append(self._item(
                    papers[key], keys[key], topic, relevant_topics[key], terms, score + boost(key),
                ))
                used.add(key)
        items = [item for group in per_topic for item in group]
        await self._explain(items, papers, profile)
        latest_profile = await self.memory_service.repository.get_profile(user_id, for_update=True)
        if latest_profile != profile:
            raise ValueError("生成期间研究画像已更新，请重新生成日报")
        if not refresh and (current := await self.repository.get_for_day(user_id, day)):
            return _visible_report(current, _dismissed_ids(await self.memory_service.repository.list_feedback(user_id)))
        report = ResearchDigestReport(
            digest_id=existing.digest_id if existing else str(uuid5(NAMESPACE_URL, f"module-agent:digest:{user_id}:{day}")),
            user_id=user_id, digest_date=day, topics_queried=profile.research_topics, total_fetched=len(papers),
            items=items, markdown_summary="", created_at=existing.created_at if existing else now,
        )
        report.markdown_summary = _markdown(report)
        return await self.repository.save(report)

    async def _recall_topic(
        self, topic: str, profile: UserResearchProfile, signals: dict[str, float], now: datetime, limit: int,
    ) -> tuple[list[str], list[DigestPaperCandidate], bool]:
        aliases = distinct([topic, *TOPIC_ALIASES.get(topic.casefold(), ())])
        if self.planner:
            plan = await self.planner.plan(self._request(topic, topic, [], now))
            aliases = distinct([*aliases, *plan.search_queries])[:4]
        learned = sorted((term for term, weight in signals.items() if weight > 0.5), key=signals.__getitem__, reverse=True)
        extras = distinct([profile.current_research, *profile.keywords, *learned])[:3]
        # Reuse the direction-only fetch across users. A small second query adds personal context.
        extra_queries = [
            f"{aliases[-1]} AND {term[:100]}" for term in extras
            if not matches(term, normalize_title(topic))
        ]
        queries = [aliases, extra_queries] if extra_queries else [aliases]
        results = await asyncio.gather(*(self.fetcher.fetch_recent(group, limit) for group in queries), return_exceptions=True)
        successes = [result for result in results if not isinstance(result, BaseException)]
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, DigestSourcesUnavailable):
                raise result
        return aliases, [paper for result in successes for paper in result], not successes

    @staticmethod
    def _request(topic: str, description: str, keywords: list[str], now: datetime) -> SearchRequest:
        return SearchRequest(
            topic=topic, description=description, start_date=now.date() - timedelta(days=7),
            end_date=now.date(), keywords=keywords, max_results=15,
        )

    async def _rank_topic(
        self, topic: str, aliases: list[str], candidates: list[DigestPaperCandidate],
        profile: UserResearchProfile, signals: dict[str, float], now: datetime,
    ) -> list[tuple[float, str, list[str]]]:
        scored: dict[str, float] = {}
        if self.relevance and candidates:
            assessment = await self.relevance.score_many(
                self._request(topic, topic, aliases, now), aliases, [_response_paper(paper) for paper in candidates],
            )
            scored = {result.source_id: result.score for result in assessment.assessments}
        ranked = []
        # Topic relevance is already scored above. Repeated clicks on the subscription
        # itself would otherwise consume the entire bounded preference bonus.
        topic_terms = {normalize_title(term) for term in (topic, *TOPIC_ALIASES.get(topic.casefold(), ()))}
        specific_signals = {term: weight for term, weight in signals.items() if term not in topic_terms}
        current_tokens = set(normalize_title(profile.current_research).split())
        for paper in candidates:
            text = normalize_title(f"{paper.title} {paper.abstract}")
            terms = [alias for alias in aliases if matches(alias, text)]
            relevance = max((0.78 if terms else 0), scored.get(paper.arxiv_id, 0))
            if relevance < 0.62:
                continue
            preferences = sorted(
                (term for term in specific_signals if matches(term, text)), key=specific_signals.__getitem__, reverse=True,
            )
            affinity = min(0.8, max(-0.15, 0.12 * sum(signals[term] for term in preferences[:8])))
            current_match = len(current_tokens.intersection(text.split())) / max(1, len(current_tokens))
            age = max(0.0, (now - aware(paper.published_at)).total_seconds() / 86400)
            quality = quality_score(paper)
            score = 3 * relevance + quality + affinity + 0.3 * current_match + 0.2 * (1 - min(age / 8, 1))
            ranked.append((score, paper.arxiv_id, distinct([*terms, *preferences[:4]])))
        return sorted(ranked, key=lambda row: (-row[0], row[1]))

    @staticmethod
    def _item(
        paper: DigestPaperCandidate, keys: set[str], topic: str, related: list[str], terms: list[str], score: float,
    ) -> DigestItem:
        return DigestItem(
            arxiv_id=paper.arxiv_id, title=paper.title, authors=paper.authors,
            published_at=paper.published_at, pdf_url=paper.pdf_url, landing_page_url=paper.landing_page_url,
            github_urls=paper.github_urls, has_code=bool(paper.github_urls), relevance_score=round(score, 4),
            matched_terms=terms, feature_tags=paper_feature_tags(paper.title, paper.abstract),
            why_recommended=f"匹配订阅方向「{topic}」。",
            paper_summary=_abstract_excerpt(paper.abstract), summary_source="abstract",
            topic=topic, related_topics=[name for name in related if name != topic], source=paper.source,
            doi=paper.doi, venue=paper.venue, formally_published=paper.formally_published,
            institutions=paper.institutions, paper_keys=sorted(keys),
        )

    async def _explain(
        self, items: list[DigestItem], papers: dict[str, DigestPaperCandidate], profile: UserResearchProfile,
    ) -> None:
        if not self.reasons:
            return
        for start in range(0, len(items), 8):
            group = items[start:start + 8]
            results = await self.reasons.explain([
                {
                    "paper_id": item.arxiv_id, "title": item.title, "abstract": papers[item.arxiv_id].abstract[:3500],
                    "topic": item.topic, "matched_preferences": item.matched_terms, "venue": item.venue,
                    "current_research": profile.current_research,
                    "formally_published": item.formally_published, "has_code_link": item.has_code,
                    "career_stage": profile.occupation, "education": profile.education,
                }
                for item in group
            ])
            for item in group:
                result = results.get(item.arxiv_id)
                if result is None:
                    continue
                abstract = " ".join(papers[item.arxiv_id].abstract[:3500].split())
                excerpt = " ".join(result.evidence_excerpt.split())
                if excerpt in abstract:
                    item.paper_summary = result.summary
                    item.summary_source = "llm"
                    item.why_recommended = result.reason or ""
                    item.reason_evidence = result.evidence_excerpt
                    item.reason_source = "llm"

    async def list_reports(self, user_id: str, limit: int) -> list[ResearchDigestReport]:
        reports = await self.repository.list_by_user(user_id, limit)
        feedback = await self.memory_service.repository.list_feedback(user_id)
        dismissed = _dismissed_ids(feedback)
        return [_visible_report(report, dismissed) for report in reports]

    async def select_paper_for_reproduction(self, digest_id: str, user_id: str, arxiv_id: str) -> DigestItem:
        await self.memory_service.repository.get_profile(user_id, for_update=True)
        report = await self.repository.get(digest_id, for_update=True)
        if report is None or report.user_id != user_id:
            raise LookupError("Digest not found")
        item = next((item for item in report.items if item.arxiv_id == arxiv_id), None)
        if item is None:
            raise LookupError("Paper not found in digest")
        if not item.selected_for_repro:
            item.selected_for_repro = True
            report.markdown_summary = _markdown(report)
            await self.repository.save(report)
            await self.memory_service.record_feedback(
                user_id, item.arxiv_id, item.title, FeedbackAction.SELECTED_FOR_REPRO,
                keywords=distinct([item.topic, *item.related_topics, *item.feature_tags, *item.matched_terms]),
                event_key=f"digest-selection:{digest_id}:{uuid5(NAMESPACE_URL, arxiv_id)}",
            )
        return item
