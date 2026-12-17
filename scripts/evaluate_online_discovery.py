"""Evaluate live GitHub repository discovery on labelled holdout papers."""

import argparse
import asyncio
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Annotated

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, TypeAdapter

from module_agent.code.application.harness import BoundedRepositoryEvidenceHarness
from module_agent.code.application.repository_agent import RepositoryAgent
from module_agent.code.application.scoring import RepositoryScoringService
from module_agent.code.domain.ports import RepositorySearcher
from module_agent.code.domain.request import AuthorName, CodePaperInput, NonEmptyText
from module_agent.shared.redaction import redact_sensitive_text

HOLDOUT = Path(__file__).resolve().parents[1] / "eval" / "holdout-papers.json"


class HoldoutPaper(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: NonEmptyText
    authors: Annotated[list[AuthorName], Field(min_length=1, max_length=100)]
    doi: Annotated[str, StringConstraints(pattern=r"^10\.\d{4,9}/\S+$", max_length=300)]
    arxiv_id: Annotated[str, StringConstraints(pattern=r"^\d{4}\.\d{4,5}$")] | None = None
    landing_page_url: HttpUrl | None = None
    objective: str | None = Field(default=None, max_length=5000)
    expected_repository: Annotated[
        str,
        StringConstraints(pattern=r"^[A-Za-z0-9-]+/[A-Za-z0-9_.-]+$"),
    ] | None

    def as_search_input(self, paper_id: int) -> CodePaperInput:
        """Provide paper metadata to discovery without exposing the ground truth label."""
        landing_page_url = str(self.landing_page_url) if self.landing_page_url else None
        pdf_url = None
        if self.arxiv_id:
            landing_page_url = landing_page_url or f"https://arxiv.org/abs/{self.arxiv_id}"
            pdf_url = f"https://arxiv.org/pdf/{self.arxiv_id}"
        return CodePaperInput(
            paper_id=paper_id,
            source="arxiv" if self.arxiv_id else "holdout",
            source_id=self.arxiv_id or self.doi,
            title=self.title,
            authors=self.authors,
            doi=self.doi,
            landing_page_url=landing_page_url,
            pdf_url=pdf_url,
        )


def load_holdout(path: Path) -> list[HoldoutPaper]:
    papers = TypeAdapter(Annotated[list[HoldoutPaper], Field(min_length=1)]).validate_json(
        path.read_text(encoding="utf-8")
    )
    for paper in papers:
        if paper.arxiv_id is None and paper.landing_page_url is None:
            raise ValueError(f"{paper.title} must provide an arxiv_id or landing_page_url")
    for field in (
        [paper.title.casefold() for paper in papers],
        [paper.doi.casefold() for paper in papers],
        [paper.arxiv_id for paper in papers if paper.arxiv_id],
    ):
        if len(set(field)) != len(field):
            raise ValueError("Holdout papers must have unique titles, DOIs and arXiv IDs")
    return papers


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


async def evaluate(
    papers: list[HoldoutPaper],
    searcher: RepositorySearcher,
    scorer: RepositoryScoringService | None,
    *,
    k: int,
    threshold: float,
    search_limit: int,
    evidence_harness: BoundedRepositoryEvidenceHarness | None = None,
    github_authenticated: bool | None = None,
    agent: RepositoryAgent | None = None,
) -> dict[str, object]:
    started_at = datetime.now(UTC).isoformat()
    cases = []
    latencies = []
    hits = correct = recommendations = abstentions = errors = harness_steps_total = 0
    for paper_id, row in enumerate(papers, start=1):
        paper = row.as_search_input(paper_id)
        expected = row.expected_repository.casefold() if row.expected_repository else None
        error = None
        harness_steps = 0
        start = perf_counter()
        audit = None
        blocker = None
        if agent is not None:
            result = await agent.discover(paper, search_limit, code_requirements=row.objective)
            scored = result.scored_candidates
            audit = result.audit
            blocker = result.reproduction_blocker
            if audit and audit.decision == "incomplete":
                errors += 1
                error = ", ".join(audit.issues)
            recommended = result.trusted_candidates[0] if result.trusted_found else None
        else:
            try:
                candidates = await searcher.search(paper, limit=search_limit)
            except (httpx.HTTPError, ValueError) as exc:
                error = redact_sensitive_text(str(exc).strip() or type(exc).__name__)
                errors += 1
                candidates = []
            assert scorer is not None
            scored = scorer.score_many(paper, candidates)
            if evidence_harness is not None and error is None:
                scored, trace = await evidence_harness.run(
                    paper,
                    scored,
                    scorer,
                    threshold,
                    search_limit=search_limit,
                )
                harness_steps = len(trace)
                harness_steps_total += harness_steps
            best = scored[0] if scored else None
            recommended = best if best is not None and best.confidence >= threshold else None
        latency_ms = (perf_counter() - start) * 1000
        latencies.append(latency_ms)
        top_k = scored[:k]
        if expected is not None:
            hits += any(candidate.full_name.casefold() == expected for candidate in top_k)
        if recommended is not None:
            recommendations += 1
            correct += recommended.full_name.casefold() == expected
        elif error is None:
            abstentions += 1
        cases.append(
            {
                "title": row.title,
                "audit": audit.model_dump() if audit else None,
                "expected_repository": row.expected_repository,
                "reproduction_blocker": blocker,
                "assessed_repository": audit.assessed_repository if audit else None,
                "recommended_repository": recommended.full_name if recommended else None,
                "harness_steps": harness_steps,
                "ranked_candidates": [
                    {
                        "repository": candidate.full_name,
                        "confidence": None if agent else candidate.confidence,
                        "origin": candidate.origin.value,
                    }
                    for candidate in top_k
                ],
                "latency_ms": round(latency_ms, 2),
                "error": error,
            }
        )

    total = len(papers)
    positives = sum(paper.expected_repository is not None for paper in papers)
    return {
        "mode": "online",
        "strategy": "agent" if agent else "rules",
        "started_at": started_at,
        "github_authenticated": github_authenticated,
        "evidence_harness_enabled": evidence_harness is not None,
        "harness_steps_total": harness_steps_total,
        "k": k,
        "confidence_threshold": None if agent else threshold,
        "search_limit": search_limit,
        "paper_cases": total,
        "positive_cases": positives,
        "recall_at_k": _rate(hits, positives),
        "recall_hits": hits,
        "recommendation_precision": _rate(correct, recommendations),
        "recommendations": recommendations,
        "correct_recommendations": correct,
        "abstention_rate": _rate(abstentions, total),
        "abstentions": abstentions,
        "discovery_errors": errors,
        "p95_latency_ms": round(sorted(latencies)[math.ceil(0.95 * total) - 1], 2),
        "cases": cases,
    }


async def _evaluate_online(
    papers: list[HoldoutPaper],
    k: int,
    *,
    use_harness: bool = True,
    use_agent: bool = False,
) -> dict[str, object]:
    from module_agent.code.adapters.github import GitHubRepositorySearcher
    from module_agent.shared.config import app_settings

    async with httpx.AsyncClient(
        base_url=app_settings.github_api_url,
        timeout=app_settings.github_timeout_seconds,
        follow_redirects=True,
    ) as client:
        searcher = GitHubRepositorySearcher(
            client,
            token=app_settings.github_token,
            api_version=app_settings.github_api_version,
            pdf_max_bytes=app_settings.code_pdf_max_bytes,
            pdf_timeout_seconds=app_settings.code_pdf_timeout_seconds,
            pdf_parse_timeout_seconds=app_settings.code_pdf_parse_timeout_seconds,
            pdf_max_pages=app_settings.code_pdf_max_pages,
            pdf_parse_memory_bytes=app_settings.code_pdf_parse_memory_bytes,
            landing_page_max_bytes=app_settings.code_landing_page_max_bytes,
        )
        if use_agent:
            from module_agent.bootstrap.factories.code_agent import build_repository_agent
            from module_agent.shared.llm.qwen_client import QwenClientManager

            manager = QwenClientManager(app_settings.qwen_api_key, app_settings.qwen_base_url)
            try:
                agent = build_repository_agent(
                    searcher, manager, app_settings.qwen_model,
                    app_settings.qwen_call_timeout_seconds, app_settings,
                )
                return await evaluate(
                    papers, searcher, None, k=k,
                    threshold=app_settings.code_repository_confidence_threshold,
                    search_limit=app_settings.code_repository_search_limit,
                    agent=agent, github_authenticated=bool(app_settings.github_token.strip()),
                )
            finally:
                await manager.close()
        harness = BoundedRepositoryEvidenceHarness(searcher) if use_harness else None
        return await evaluate(
            papers,
            searcher,
            RepositoryScoringService(),
            k=k,
            threshold=app_settings.code_repository_confidence_threshold,
            search_limit=app_settings.code_repository_search_limit,
            evidence_harness=harness,
            github_authenticated=bool(app_settings.github_token.strip()),
        )


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HOLDOUT)
    parser.add_argument("--limit", type=_positive_int, help="Evaluate the first N papers online")
    parser.add_argument("--k", type=_positive_int, default=5, help="Ranking cutoff for Recall@K")
    parser.add_argument(
        "--offline-validate", action="store_true", help="Validate the full dataset without network I/O"
    )
    parser.add_argument(
        "--no-harness", action="store_true", help="Disable v2 BoundedRepositoryEvidenceHarness for baseline comparison"
    )
    parser.add_argument("--agent", action="store_true", help="Use the configured model (may incur costs). No checkout or execution.")
    args = parser.parse_args(argv)
    if args.agent and args.no_harness:
        parser.error("--no-harness applies only to rules")
    try:
        papers = load_holdout(args.dataset)
    except (OSError, ValueError) as exc:
        parser.error(f"Invalid holdout dataset: {exc}")

    if args.offline_validate:
        positives = sum(paper.expected_repository is not None for paper in papers)
        result = {
            "mode": "offline-validate",
            "paper_cases": len(papers),
            "positive_cases": positives,
            "negative_cases": len(papers) - positives,
        }
    else:
        result = asyncio.run(
            _evaluate_online(
                papers[:args.limit],
                args.k,
                use_harness=not args.no_harness,
                use_agent=args.agent,
            )
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
