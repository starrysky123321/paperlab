"""Regression tests for general repository scoring boundaries and tie-breaking."""

import pytest
from pydantic import HttpUrl

from module_agent.code.application.scoring import RepositoryScoringService
from module_agent.code.domain.repository import (
    RepositoryCandidate,
    RepositoryEvidence,
    RepositoryEvidenceType,
    RepositoryOrigin,
)
from module_agent.code.domain.request import CodePaperInput


def _paper(**updates: object) -> CodePaperInput:
    values: dict[str, object] = {
        "paper_id": 1,
        "source": "arxiv",
        "source_id": "2401.00001",
        "title": "Reliable Rank Metrics for Graph Oversmoothing",
        "authors": ["Alice Zhang", "Dan Chen", "Joonho Park"],
        "doi": "10.48550/arXiv.2401.00001",
    }
    values.update(updates)
    return CodePaperInput.model_validate(values)


def _candidate(**updates: object) -> RepositoryCandidate:
    values: dict[str, object] = {
        "full_name": "other-org/repo",
        "repository_url": "https://github.com/other-org/repo",
        "owner_login": "other-org",
        "description": "Repository description",
        "readme_text": None,
    }
    values.update(updates)
    return RepositoryCandidate.model_validate(values)


def test_title_in_description_does_not_bypass_uncorroborated_citation_cap() -> None:
    paper = _paper()
    candidate = _candidate(
        full_name="community/graph-port",
        owner_login="community",
        description=f"PyTorch implementation of {paper.title}",
        readme_text=f"Citation: {paper.title} (DOI: {paper.doi})",
    )

    scored = RepositoryScoringService().score(paper, candidate)

    assert scored.origin is RepositoryOrigin.UNKNOWN
    assert scored.confidence == pytest.approx(0.6)


def test_title_matching_requires_word_boundaries() -> None:
    paper = _paper(title="REALM", doi="10.48550/arXiv.2401.00002")
    candidate = _candidate(
        full_name="other/realmware",
        owner_login="other",
        description="Realmware distributed storage toolkit",
        readme_text="Realmware docs. Citation: 10.48550/arXiv.2401.00002",
    )

    scored = RepositoryScoringService().score(paper, candidate)

    evidence_types = {item.evidence_type for item in scored.evidence}
    assert RepositoryEvidenceType.TITLE not in evidence_types
    assert scored.confidence < 0.7


def test_doi_matching_requires_identifier_boundaries() -> None:
    paper = _paper(doi="10.48550/arXiv.2401.0012", authors=["Priya Nair"])
    longer_doi_candidate = _candidate(
        full_name="priyanair/followup-v2",
        owner_login="priyanair",
        description=f"Follow-up extending {paper.title}",
        readme_text=f"Follow-up DOI: 10.48550/arXiv.2401.001234 building on {paper.title}.",
    )
    exact_doi_candidate = _candidate(
        full_name="priyanair/original",
        owner_login="priyanair",
        description=paper.title,
        readme_text=f"{paper.title}. DOI: 10.48550/arXiv.2401.0012.",
    )

    scorer = RepositoryScoringService()
    longer_scored = scorer.score(paper, longer_doi_candidate)
    exact_scored = scorer.score(paper, exact_doi_candidate)

    assert RepositoryEvidenceType.DOI not in {
        item.evidence_type for item in longer_scored.evidence
    }
    assert longer_scored.confidence < 0.7
    assert RepositoryEvidenceType.DOI in {
        item.evidence_type for item in exact_scored.evidence
    }
    assert exact_scored.confidence == 1.0


@pytest.mark.parametrize(
    ("authors", "owner_login"),
    [
        (["Dan Chen"], "kitchenlab"),
        (["Joonho Park"], "sparkml"),
        (["Rachel Wood"], "pinewood-speech"),
        (["Marcus Long"], "alongside-ml"),
        (["OpenAI"], "awesome-openai-unofficial"),
        (["OpenAI"], "openai-fans"),
        (["Wei Zhang"], "kzhang"),
        (["Andrea Rossi"], "mrossi"),
    ],
)
def test_owner_author_matching_rejects_substrings_and_conflicting_initials(
    authors: list[str],
    owner_login: str,
) -> None:
    paper = _paper(authors=authors)
    candidate = _candidate(
        full_name=f"{owner_login}/paper-notes",
        owner_login=owner_login,
        description=f"Notes on {paper.title}",
        readme_text=f"{paper.title} ({paper.doi})",
    )

    scored = RepositoryScoringService().score(paper, candidate)

    assert RepositoryEvidenceType.AUTHOR not in {
        item.evidence_type for item in scored.evidence
    }
    assert scored.origin is RepositoryOrigin.UNKNOWN
    assert scored.confidence < 0.7


@pytest.mark.parametrize(
    ("authors", "owner_login"),
    [
        (["Alice Zhang"], "alicezhang"),
        (["Thomas N. Kipf"], "tkipf"),
        (["Jonathan Ho"], "hojonathanho"),
        (["Mateusz Smendowski"], "Smendowski"),
        (["Eric Mitchell"], "eric-mitchell"),
        (["Dan Chen"], "chen-lab"),
        (["Dan Chen"], "dchen"),
    ],
)
def test_owner_author_matching_preserves_legitimate_handles(
    authors: list[str],
    owner_login: str,
) -> None:
    paper = _paper(authors=authors)
    candidate = _candidate(
        full_name=f"{owner_login}/model",
        owner_login=owner_login,
        description=paper.title,
        readme_text=f"{paper.title} ({paper.doi})",
    )

    scored = RepositoryScoringService().score(paper, candidate)

    assert RepositoryEvidenceType.AUTHOR in {
        item.evidence_type for item in scored.evidence
    }
    assert scored.origin is RepositoryOrigin.AUTHOR
    assert scored.confidence == 1.0


@pytest.mark.parametrize(
    "readme_text",
    [
        "This repository contains a third-party implementation of {title}. DOI: {doi}",
        "Non-official PyTorch code for {title} ({doi}).",
        "All numbers are evaluated against the official implementation of {title} ({doi}).",
        "Adapted from the official code for {title} ({doi}).",
        "Benchmark forked from the official implementation of {title} ({doi}).",
    ],
)
def test_comparative_and_third_party_phrases_do_not_award_implementation_claim(
    readme_text: str,
) -> None:
    paper = _paper()
    candidate = _candidate(
        full_name="bench-org/eval",
        owner_login="bench-org",
        description=f"Evaluation for {paper.title}",
        readme_text=readme_text.format(title=paper.title, doi=paper.doi),
    )

    scored = RepositoryScoringService().score(paper, candidate)

    assert RepositoryEvidenceType.IMPLEMENTATION_CLAIM not in {
        item.evidence_type for item in scored.evidence
    }
    assert scored.origin is RepositoryOrigin.UNKNOWN
    assert scored.confidence < 0.7


def test_unofficial_disclaimer_suppresses_author_origin_and_stays_idempotent() -> None:
    paper = _paper(authors=["Thomas N. Kipf"])
    candidate = _candidate(
        full_name="tkipf/pygcn",
        owner_login="tkipf",
        description=f"Independent PyTorch port of {paper.title}",
        readme_text=f"Unofficial PyTorch implementation of {paper.title} ({paper.doi}).",
    )

    scorer = RepositoryScoringService()
    first = scorer.score(paper, candidate)
    second = scorer.score(paper, first)

    assert first.origin is RepositoryOrigin.UNKNOWN
    assert first.confidence <= 0.6
    assert second.origin is first.origin
    assert second.confidence == first.confidence
    assert second.evidence == first.evidence


def test_official_repo_mentioning_unlike_unofficial_ports_is_not_penalized() -> None:
    paper = _paper(
        abstract="Our code is available at https://github.com/alicezhang/official-model."
    )
    candidate = _candidate(
        full_name="alicezhang/official-model",
        repository_url="https://github.com/alicezhang/official-model",
        owner_login="alicezhang",
        description=paper.title,
        readme_text=(
            f"Unlike unofficial ports, this is the official implementation of {paper.title}. "
            f"DOI: {paper.doi}"
        ),
    )

    scored = RepositoryScoringService().score(paper, candidate)

    assert scored.origin is RepositoryOrigin.OFFICIAL
    assert scored.confidence == 1.0


def test_score_many_prioritizes_official_over_unknown_ties_regardless_of_order() -> None:
    paper = _paper(
        abstract="Our code is available at https://github.com/a-lab/official-rank."
    )
    official = _candidate(
        full_name="a-lab/official-rank",
        repository_url="https://github.com/a-lab/official-rank",
        owner_login="a-lab",
        description=paper.title,
        readme_text=f"{paper.title} ({paper.doi})",
    )
    clone = _candidate(
        full_name="z-mirror/official-rank-repro",
        repository_url="https://github.com/z-mirror/official-rank-repro",
        owner_login="z-mirror",
        description=f"PyTorch reproduction of {paper.title}",
        readme_text=f"This is a PyTorch implementation of {paper.title} ({paper.doi}).",
        evidence=[
            RepositoryEvidence(
                evidence_type=RepositoryEvidenceType.PAPER_URL,
                description="Mentioned",
                weight=0.95,
                source_url=HttpUrl("https://arxiv.org/abs/2401.00001"),
            )
        ],
    )

    scorer = RepositoryScoringService()
    forward = scorer.score_many(paper, [clone, official])
    backward = scorer.score_many(paper, [official, clone])

    assert [c.full_name for c in forward] == [
        "a-lab/official-rank",
        "z-mirror/official-rank-repro",
    ]
    assert [c.full_name for c in backward] == [c.full_name for c in forward]
    assert forward[0].origin is RepositoryOrigin.OFFICIAL
    assert forward[1].origin is RepositoryOrigin.UNKNOWN
