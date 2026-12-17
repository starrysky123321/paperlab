import asyncio
from datetime import datetime, timezone

from module_agent.digest.adapters.arxiv import parse_arxiv_atom
from module_agent.digest.adapters.database.repository import InMemoryDigestRepository
from module_agent.digest.application.service import ResearchDigestService
from module_agent.digest.domain.models import DigestPaperCandidate, PaperExplanation
from module_agent.memory.adapters.database.repository import InMemoryMemoryRepository
from module_agent.memory.application.service import MemoryService
from module_agent.memory.domain.long_term import FeedbackAction


def test_parse_arxiv_atom():
    xml = '''<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"><entry>
    <id>https://arxiv.org/abs/2401.00001</id><title> A  title\n here </title>
    <summary> Abstract https://github.com/example/project. </summary><published>2024-01-01T00:00:00Z</published>
    <author><name>Author One</name></author><category term="cs.LG"/><link title="pdf" href="https://arxiv.org/pdf/2401.00001"/>
    <arxiv:comment>Code at https://github.com/example/other</arxiv:comment></entry></feed>'''
    paper = parse_arxiv_atom(xml)[0]
    assert (paper.arxiv_id, paper.title, paper.authors, paper.categories) == ('2401.00001', 'A title here', ['Author One'], ['cs.LG'])
    assert paper.github_urls == ['https://github.com/example/project', 'https://github.com/example/other']
    assert paper.pdf_url.endswith('2401.00001')
    assert paper.published_at.tzinfo is not None


def test_generate_and_select():
    async def run():
        memory = MemoryService(InMemoryMemoryRepository())
        await memory.update_profile('u', research_topics=['transformers'], excluded_keywords=['survey'])
        await memory.record_feedback('u', 'dismissed', 'Old paper', FeedbackAction.DISMISSED)
        now = datetime.now(timezone.utc)
        def candidate(id, title, code=False):
            return DigestPaperCandidate(arxiv_id=id, title=title, abstract='We evaluate transformers against prior baselines on three datasets.', authors=['A'], categories=[], published_at=now, github_urls=['https://github.com/a/b'] if code else [])
        class Fetcher:
            async def fetch_recent(self, queries, max_results=25):
                assert queries == ['transformers']
                return [candidate('plain', 'Transformers approach'), candidate('code', 'Transformers NovelMethod', True), candidate('excluded', 'Transformers survey'), candidate('dismissed', 'Transformers dismissed')]
        repo = InMemoryDigestRepository()
        service = ResearchDigestService(memory, Fetcher(), repo)
        report = await service.generate_digest('u')
        assert [item.arxiv_id for item in report.items] == ['code', 'plain']
        assert report.items[0].has_code and report.items[0].matched_terms == ['transformers']
        assert 'NovelMethod' in report.markdown_summary and report.total_fetched == 4
        selected = await service.select_paper_for_reproduction(report.digest_id, 'u', 'code')
        assert selected.selected_for_repro
        assert (await repo.get(report.digest_id)).items[0].selected_for_repro
        assert (await memory.get_or_create_profile('u')).keywords == []
        assert 'transformers novelmethod' in (await memory.repository.list_feedback('u'))[-1].keywords
        assert (await memory.repository.list_feedback('u'))[-1].action == FeedbackAction.SELECTED_FOR_REPRO
    asyncio.run(run())


def test_configurable_per_topic_quota():
    async def run():
        memory = MemoryService(InMemoryMemoryRepository())
        await memory.update_profile("u", research_topics=["transformers", "vision"], digest_per_topic_k=2)
        now = datetime.now(timezone.utc)

        class Fetcher:
            async def fetch_recent(self, queries, max_results=25):
                topic = queries[0]
                return [DigestPaperCandidate(
                    arxiv_id=f"{topic}-{i}", title=f"{topic} approach {i}",
                    abstract="We evaluate a method against baselines on three datasets.",
                    authors=["A"], categories=[], published_at=now,
                ) for i in range(5)]

        service = ResearchDigestService(memory, Fetcher(), InMemoryDigestRepository())
        report = await service.generate_digest("u")
        assert [sum(item.topic == topic for item in report.items) for topic in report.topics_queried] == [2, 2]
        await memory.update_profile("u", digest_per_topic_k=4)
        report = await service.generate_digest("u", refresh=True)
        assert [sum(item.topic == topic for item in report.items) for topic in report.topics_queried] == [4, 4]
        report = await service.generate_digest("u", top_k=3, per_topic_k=2, refresh=True)
        assert len(report.items) == 3
        assert all(sum(item.topic == topic for item in report.items) <= 2 for topic in report.topics_queried)

    asyncio.run(run())


def test_per_topic_quota_cross_source_dedup_and_grounded_reason():
    async def run():
        memory = MemoryService(InMemoryMemoryRepository())
        await memory.update_profile("u", research_topics=["transformers", "vision"], excluded_keywords=["survey"])
        now = datetime.now(timezone.utc)

        def candidate(identifier, title, abstract, **extra):
            return DigestPaperCandidate(
                arxiv_id=identifier, title=title, abstract=abstract, authors=["A Researcher"],
                categories=[], published_at=now, **extra,
            )

        shared = candidate("2612.01234", "Transformers for helpful vision", "We compare baselines for vision transformers.")
        formal = candidate(
            "openalex:W42", shared.title, shared.abstract, doi="10.1234/example",
            formally_published=True, venue="Vision Journal", source="openalex",
        )
        transformer_papers = [
            candidate(f"t{i}", f"Transformers for sequence problem {i}", "We report experiments across three public datasets against established baselines.")
            for i in range(4)
        ]
        unwanted = [
            candidate("withdrawn", "Transformers new methods", "We report experiments.", withdrawn=True),
            candidate("unrelated", "Soil experiments", "We report experiments."),
            candidate("unsupported", "Transformers unpublished essay", "An idea.",
                      source="arxiv"),
        ]

        class Fetcher:
            async def fetch_recent(self, queries, max_results=25):
                return [shared, *transformer_papers, *unwanted] if queries == ["transformers"] else [formal]

        class Reasons:
            async def explain(self, entries):
                return {
                    row["paper_id"]: PaperExplanation(
                        paper_id=row["paper_id"],
                        summary="论文比较了视觉 Transformer 的多种基线。",
                        reason="做视觉模型比较时可以参考它的基线选择。",
                        evidence_excerpt=(
                            "We compare baselines for vision transformers."
                            if row["paper_id"] == shared.arxiv_id else "Fabricated evidence text."
                        ),
                    )
                    for row in entries
                }

        repo = InMemoryDigestRepository()
        service = ResearchDigestService(memory, Fetcher(), repo, reasons=Reasons())
        report = await service.generate_digest("u", top_k=8)
        assert [item.topic for item in report.items] == ["transformers", "transformers", "transformers", "vision"]
        item = report.items[-1]
        assert item.arxiv_id == shared.arxiv_id and item.venue == "Vision Journal"
        assert item.related_topics == ["transformers"]
        assert item.reason_source == "llm" and item.reason_evidence.startswith("We compare")
        assert item.summary_source == "llm" and item.paper_summary == "论文比较了视觉 Transformer 的多种基线。"
        assert "论文概括" in report.markdown_summary and "阅读建议" in report.markdown_summary
        assert all(item.summary_source == "abstract" and item.paper_summary for item in report.items[:3])
        assert all(item.reason_source == "rules" for item in report.items[:3])
        await service.select_paper_for_reproduction(report.digest_id, "u", item.arxiv_id)
        assert (await service.generate_digest("u")).items[-1].selected_for_repro
        await memory.update_profile("u", include_preprints=False, preferred_venues=["Vision Journal"])
        refreshed = await service.generate_digest("u", refresh=True)
        assert refreshed.digest_id == report.digest_id
        assert len(refreshed.items) == 1 and refreshed.items[0].selected_for_repro

    asyncio.run(run())


def test_selection_history_changes_ranking_without_changing_subscriptions():
    async def run():
        memory = MemoryService(InMemoryMemoryRepository())
        await memory.update_profile("u", research_topics=["RAG"])
        now = datetime.now(timezone.utc)
        papers = [
            DigestPaperCandidate(
                arxiv_id=key, title=title, abstract="We evaluate RAG retrieval against baselines across three public datasets.",
                authors=["A Researcher"], categories=[], published_at=now,
            )
            for key, title in [("1", "RAG dense encoders"), ("2", "RAG graph retrieval")]
        ]

        class Fetcher:
            async def fetch_recent(self, queries, max_results=25):
                return papers

        service = ResearchDigestService(memory, Fetcher(), InMemoryDigestRepository())
        assert (await service.generate_digest("u", top_k=1)).items[0].arxiv_id == "1"
        await memory.record_feedback("u", "old", "Prior paper", FeedbackAction.SELECTED_FOR_REPRO, ["graph retrieval"])
        assert (await service.generate_digest("u", top_k=1, refresh=True)).items[0].arxiv_id == "2"
        await memory.update_profile("u", personalization_enabled=False)
        assert (await service.generate_digest("u", top_k=1, refresh=True)).items[0].arxiv_id == "1"
        assert (await memory.get_or_create_profile("u")).research_topics == ["RAG"]

    asyncio.run(run())


def test_openalex_keeps_publication_and_preprint_identity():
    from module_agent.digest.adapters.openalex import parse_openalex_candidate

    work = {
        "id": "https://openalex.org/W42",
        "doi": "https://doi.org/10.1234/fixture",
        "title": "RAG with sparse retrieval",
        "publication_date": "2026-12-05",
        "type": "article",
        "authorships": [{
            "author": {"id": "https://openalex.org/A42", "display_name": "Researcher"},
            "institutions": [{"id": "https://openalex.org/I42", "display_name": "Research Institute"}],
        }],
        "primary_location": {
            "source": {"type": "journal", "display_name": "Journal"},
            "version": "publishedVersion",
            "landing_page_url": "https://doi.org/10.1234/fixture",
        },
        "locations": [{"landing_page_url": "https://arxiv.org/abs/2612.01234v2"}],
    }
    paper = parse_openalex_candidate(work)
    assert paper is not None
    assert paper.formally_published and paper.venue == "Journal"
    assert paper.arxiv_id == "2612.01234"
    assert paper.institutions == ["Research Institute"]
    work["primary_location"]["version"] = "acceptedVersion"
    accepted = parse_openalex_candidate(work)
    assert accepted is not None and not accepted.formally_published


def test_abstract_fallback_prioritizes_method_and_reported_result():
    from module_agent.digest.application.service import _abstract_excerpt

    abstract = (
        "Retrieval is a growing research area. "
        "We propose a graph-based retriever with sparse node expansion. "
        "We evaluate on five benchmark datasets. "
        "The results show an improvement of 2.5 percentage points over the strongest baseline."
    )
    excerpt = _abstract_excerpt(abstract)
    assert excerpt.startswith("We propose a graph-based retriever")
    assert "results show an improvement of 2.5 percentage points" in excerpt
    assert "growing research area" not in excerpt


def test_saved_digest_settings_limit_and_require_code():
    async def run():
        memory = MemoryService(InMemoryMemoryRepository())
        await memory.update_profile(
            "u", research_topics=["transformers", "vision"], digest_top_k=1, digest_require_code=True,
        )
        now = datetime.now(timezone.utc)
        papers = [
            DigestPaperCandidate(
                arxiv_id=key, title=title,
                abstract="We evaluate transformers and vision against baselines on three public datasets.",
                authors=["A"], categories=[], published_at=now,
                github_urls=[f"https://github.com/example/{key}"] if code else [],
            )
            for key, title, code in [
                ("plain", "Transformers vision plain", False),
                ("code1", "Transformers vision method one", True),
                ("code2", "Transformers vision method two", True),
            ]
        ]

        class Fetcher:
            async def fetch_recent(self, queries, max_results=25):
                return papers

        service = ResearchDigestService(memory, Fetcher(), InMemoryDigestRepository())
        report = await service.generate_digest("u")
        assert len(report.items) == 2 and all(item.has_code for item in report.items)
        report = await service.generate_digest("u", top_k=1, refresh=True)
        assert len(report.items) == 1 and report.items[0].has_code
        report = await service.generate_digest("u", top_k=3, refresh=True)
        assert {item.arxiv_id for item in report.items} == {"code1", "code2"}
        report = await service.generate_digest("u", top_k=3, require_code=False, refresh=True)
        assert {item.arxiv_id for item in report.items} == {"plain", "code1", "code2"}

    asyncio.run(run())


def test_repeated_topic_feedback_keeps_specific_preferences_informative():
    async def run():
        memory = MemoryService(InMemoryMemoryRepository())
        await memory.update_profile("reader", research_topics=["RAG"])
        now = datetime.now(timezone.utc)

        class Feed:
            async def fetch_recent(self, queries, max_results=25):
                return [
                    DigestPaperCandidate(
                        arxiv_id=key, title=title, authors=["Researcher"], categories=[],
                        abstract="We evaluate RAG against baselines on three datasets.",
                        published_at=now,
                    )
                    for key, title in [("a", "RAG with lexical search"), ("b", "RAG with graph retrieval")]
                ]

        service = ResearchDigestService(memory, Feed(), InMemoryDigestRepository())
        for i in range(5):
            await memory.record_feedback(
                "reader", str(i), f"Past study {i}", FeedbackAction.LIKED, ["RAG", "graph retrieval"]
            )
        report = await service.generate_digest("reader")
        assert report.items[0].arxiv_id == "b"
        assert report.items[0].relevance_score > report.items[1].relevance_score

    asyncio.run(run())


def test_cached_digest_hides_dismissed_alias_in_items_and_markdown():
    async def run():
        memory = MemoryService(InMemoryMemoryRepository())
        await memory.update_profile("reader", research_topics=["RAG"])

        class Feed:
            async def fetch_recent(self, queries, max_results=25):
                return [DigestPaperCandidate(
                    arxiv_id="2612.00001", doi="10.1234/example", title="RAG with lexical search",
                    abstract="We evaluate RAG against baselines on three datasets.",
                    authors=["Researcher"], categories=[], published_at=datetime.now(timezone.utc),
                )]

        service = ResearchDigestService(memory, Feed(), InMemoryDigestRepository())
        original = await service.generate_digest("reader")
        title = original.items[0].title
        await memory.record_feedback("reader", "10.1234/EXAMPLE", title, FeedbackAction.DISMISSED)
        for report in [await service.generate_digest("reader"), *(await service.list_reports("reader", 1))]:
            assert report.items == []
            assert title not in report.markdown_summary
        await memory.clear_feedback("reader")
        assert (await service.generate_digest("reader")).items[0].title == title

    asyncio.run(run())


def test_preference_signal_counts_a_normalized_term_once_per_event():
    from module_agent.digest.application.ranking import preference_signals
    from module_agent.memory.domain.long_term import PaperFeedbackRecord

    now = datetime.now(timezone.utc)
    event = PaperFeedbackRecord(
        user_id="reader", paper_source_id="paper", title="Graph Retrieval",
        action=FeedbackAction.LIKED, keywords=["graph retrieval", "GRAPH RETRIEVAL"], created_at=now,
    )
    assert preference_signals([event], now) == {"graph retrieval": 1.5}
